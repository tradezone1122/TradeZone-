#!/usr/bin/env python3
"""VOID MASSIVE PARALLEL COMPUTING ENGINE — scheduler + simulator for ONE Kimi K3.1 Pro decode token (ARCH).

Workload: every operation of the decode token from the EXACT checkpoint shapes (93 layers: 69 KDA + 24 MLA/DSA; layer
0 dense MLP, 92 MoE layers with 16 routed experts + shared expert; LM head), with the REAL routes of the reference run
(results/kimi_k31/gen_paris_q8pack.router.npz) for expert placement.  Weights as VOID stores them for a stationary
design: dense Q4 (VOID pack), experts MXFP4 as stored.

Scheduler (what each unit runs and when):
  * a layer is a chain of STAGES (dependency levels); inside a stage all operations are independent;
  * every operation is cut into GRANULES of g rows (one QMV pass; default 16) or per head; granules are placed by LPT
    (largest first onto the least-loaded unit) — or, for weight-stationary residency, by a fixed row-shard so that a
    unit always owns the same rows of the same matrix (no weight ever moves);
  * placement is head-aligned where the next stage needs whole heads (KDA q/k/v/g rows of head h stay together, so
    the recurrence of head h runs where its inputs already are: no all-gather);
  * between stages: the outputs the next stage needs are all-gathered (or multicast) over the interconnect, then a
    barrier; the cost model is per topology (below);
  * expert strategies: "shard" (every expert row-sharded over all units: balanced, more traffic) or "ep" (whole expert
    on its unit, real routes: imbalance).
Unit model: time of a granule = max(weight bytes / local memory bandwidth, flops / unit compute) — decode at T = 1 is
memory-bound.  Interconnect: link bandwidth and per-hop latency as parameters, default 128-bit flits (FW of
rtl/vz_mesh_vc.sv / rtl/vz_multi_engine2.sv) at an ASSUMED 1 GHz = 16 GB/s per link and direction, 4 cycles per hop.
Topologies: 2-D mesh (multicast), 2-D mesh without multicast (unicast copies), ring (rtl/vz_noc_ring.sv),
hierarchical (16-unit crossbar clusters on a mesh of clusters with 4x links).
Logical vs physical: N logical workers on P physical units run time-multiplexed (N/P per unit) with a per-task switch
cost; workers on one physical unit share its memory and need no NoC transfer.
Residency scenarios: "stationary" (all weights resident in the units' local memory — capacity per unit reported, never
assumed) and "laptop" (units share the 24 GB host: non-resident bytes come from the external SSD at a bandwidth
PARAMETER; nothing measured on a laptop).
Every number is ARCH (software simulation of a parameterised machine). Nothing is a hardware measurement.
"""
import argparse, heapq, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = "results/kimi_k31/"
D, HK, DK = 7168, 96, 128                 # hidden, KDA heads, KDA head dim
MLA_H, DN, DR, DV, R, QL = 96, 128, 64, 128, 512, 1536
IH, ID, ITOP = 32, 128, 2048
E, TOPK, LAT, INTER, SH = 896, 16, 3584, 3072, 6144
DENSE_I, VOCAB, LAYERS = 33792, 163840, 93
FULL = {x - 1 for x in [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93]}


def q4b(M, Kd):                            # VOID Q4 pack: 4-bit codes + fp16 scale and min per 64 weights
    return M * Kd // 2 + M * (Kd // 64) * 4


def mxb(M, Kd):                            # MXFP4 as stored: 4-bit codes + one 8-bit scale per 32 weights
    return M * Kd // 2 + M * (Kd // 32)


class Op:
    """one operation: rows x K matrix (weights) or `heads` per-head tasks; out_bytes leave the stage"""
    def __init__(self, name, M=0, Kd=0, fmt="q4", heads=0, head_bytes=0, head_flops=0, out=None, group=None,
                 split=1, merge_bytes=0):
        self.name, self.M, self.Kd, self.heads = name, M, Kd, heads
        # directive (f) load balance: a per-head task may be split `split` ways (KDA: the 128 value rows of the
        # recurrent state update independently — exact; MLA: KV chunks merged by a softmax-merge of merge_bytes each)
        self.split, self.merge_bytes = split, merge_bytes
        self.wbytes = (q4b(M, Kd) if fmt == "q4" else mxb(M, Kd)) if M else heads * head_bytes
        self.flops = 2 * M * Kd if M else heads * head_flops
        self.out = (M * 2 if out is None else out)          # bf16 activations out
        self.group = group                                    # expert id (EP placement) or None


def layer_stages(l, ctx):
    """dependency-ordered stages of decode layer l: list of (stage name, [ops], bytes all-gathered after, aligned)"""
    S = []
    if l in FULL:
        S.append(("mla.in", [Op("q_a", QL, D), Op("kv_a", R + DR, D), Op("idx.wk", ID, D), Op("idx.w", IH, D),
                             Op("g", HK * DK, D)], (QL + R + DR + ID + IH) * 2, False))
        S.append(("mla.q_b+idx.q", [Op("q_b", MLA_H * (DN + DR), QL), Op("idx.wq_b", IH * ID, QL)],
                  (IH * ID) * 2, False))
        c = min(ctx, 10 ** 9)
        S.append(("dsa.index", [Op("dsa.scores", heads=c, head_bytes=ID * 2, head_flops=2 * IH * ID, out=4)],
                  min(c, ITOP) * 4, False))         # index-key cache read, scores, top-2048 merge
        sel = min(ctx, ITOP)
        S.append(("mla.sparse_attn", [Op("attn", heads=MLA_H, head_bytes=sel * (R + DR) * 2 // MLA_H,
                                          head_flops=2 * sel * (R + DR + R) + 2 * (DN * R + R * DV), out=DV * 2,
                                          split=max(1, sel // 128), merge_bytes=(R + 2) * 4)],
                  MLA_H * DV * 2, False))
        S.append(("attn.o", [Op("o_proj", D, HK * DK)], D * 2, False))
    else:
        S.append(("kda.in", [Op(z, HK * DK, D) for z in ("q", "k", "v", "g")] + [Op("f_a", DK, D), Op("b", HK, D)],
                  (DK + HK) * 2, True))       # head-aligned: q/k/v/g of head h stay on h's units; f_a / b gathered
        S.append(("kda.f_b+conv", [Op("f_b", HK * DK, DK)], 0, True))
        S.append(("kda.recurrence", [Op("delta", heads=HK, head_bytes=2 * DK * DK * 4, head_flops=8 * DK * DK,
                                        out=DK * 2, split=DK)], HK * DK * 2, False))   # state read + write per head
        S.append(("attn.o", [Op("o_proj", D, HK * DK)], D * 2, False))
    if l == 0:
        S.append(("mlp.gate_up", [Op("gate", DENSE_I, D), Op("up", DENSE_I, D)], DENSE_I * 2, False))
        S.append(("mlp.down", [Op("down", D, DENSE_I)], D * 2, False))
        return S
    S.append(("moe.front", [Op("router", E, D), Op("latent_down", LAT, D), Op("sh.gate", SH, D), Op("sh.up", SH, D)],
              (E + LAT + 2 * SH) * 2, False))
    S.append(("moe.route", [Op("topk", heads=1, head_bytes=0, head_flops=E * 8, out=TOPK * 8)], TOPK * 8, False))
    S.append(("moe.experts.w1w3", [Op(f"e{j}.w{z}", INTER, LAT, "mx", group=j) for j in range(TOPK) for z in (1, 3)]
              + [Op("sh.down", D, SH)], TOPK * INTER * 2, False))
    S.append(("moe.experts.w2", [Op(f"e{j}.w2", LAT, INTER, "mx", group=j) for j in range(TOPK)], 0, False))
    S.append(("moe.out", [Op("latent_up", D, LAT)], D * 2, False))   # combine is local (rows co-sharded)
    return S


TOPO = {
    # name: (diameter(N), ingress links per node, link GB/s factor, multicast)
    "mesh": (lambda n: 2 * (math.ceil(math.sqrt(n)) - 1), 4, 1.0, True),
    "mesh_unicast": (lambda n: 2 * (math.ceil(math.sqrt(n)) - 1), 4, 1.0, False),
    "ring": (lambda n: n // 2, 2, 1.0, True),
    "hier": (lambda n: 2 + 2 * (math.ceil(math.sqrt(max(1, n / 16))) - 1), 4, 4.0, True),
    # directive (f): full crossbar — one hop between any two units, one port per unit (N^2 crosspoints: only small N
    # is buildable; reported, not hidden)
    "crossbar": (lambda n: 1, 1, 1.0, True),
}


def diameter(topo, n, p):
    """hops; the hierarchical cluster size is a parameter (p['cluster'], default 16 = the original design)"""
    if topo == "hier":
        c = p.get("cluster", 16)
        return 2 + 2 * (math.ceil(math.sqrt(max(1, n / c))) - 1)
    return TOPO[topo][0](n)


def comm_time(topo, n, nbytes, p):
    """all-gather / multicast of nbytes so that every unit holds them, + barrier"""
    if n == 1 or nbytes == 0:
        return 0.0, 0.0, 0
    _, deg, f, mc = TOPO[topo]
    d = diameter(topo, n, p)
    lat = d * p["hop_ns"] * 1e-9
    bw = p["link_GBps"] * 1e9 * f
    if mc:
        t = nbytes / (deg * bw) + lat                       # every node must receive nbytes through <= deg links
        moved = nbytes * n                                  # one copy delivered per node (multicast tree)
    else:
        t = nbytes * (n - 1) / (deg * bw) + lat            # unicast copies leave each source: egress-bound
        moved = nbytes * n * max(1, d / 2)
    return t, lat, moved


def barrier(topo, n, p):
    """global barrier: a reduce + release across the network diameter (default), or, with p['barrier'] == 'tree', a
    dedicated log2(N)-level AND-reduce / release tree (one hop per level)"""
    if n == 1:
        return 0.0
    if p.get("barrier") == "tree":
        return 2 * math.ceil(math.log2(n)) * p["hop_ns"] * 1e-9
    return 2 * diameter(topo, n, p) * p["hop_ns"] * 1e-9


def place(ops, n, p, routes_layer, strategy):
    """granules -> units; returns per-unit busy seconds and (max, mean)"""
    bl, F = p["local_GBps"] * 1e9, p["unit_GFLOPs"] * 1e9
    g = p["granule_rows"]
    load = np.zeros(n)
    auto = g == "auto"
    items = []
    for o in ops:
        if o.group is not None and strategy == "ep":
            e = routes_layer[o.group] if routes_layer is not None else o.group
            t = max(o.wbytes / bl, o.flops / F)
            if n <= E:
                load[e % n] += t                            # whole expert on its unit (real route -> imbalance)
            else:
                per = n // E                                 # several units per expert: split rows among them
                base = (e % E) * per
                for u in range(per):
                    load[base + u] += t / per
            continue
        if o.M:
            gg = max(1, min(16, o.M // n)) if auto else g      # auto: finer granules when rows < 16 x units
            ng = max(1, o.M // gg)
            for i in range(ng):
                rows = o.M // ng + (1 if i < o.M % ng else 0)
                items.append(max(o.wbytes * rows / o.M / bl, o.flops * rows / o.M / F))
        else:
            sh = p.get("split_heads")                  # False | "kda" (exact, no merge) | "all" (+ MLA KV chunks)
            sp = o.split if (sh == "all" or (sh == "kda" and not o.merge_bytes)) else 1
            for _ in range(o.heads * sp):
                items.append(max(o.wbytes / o.heads / sp / bl, o.flops / o.heads / sp / F))
    items.sort(reverse=True)
    if items:
        h = [(load[u], u) for u in range(n)]
        heapq.heapify(h)
        for t in items:
            lv, u = heapq.heappop(h)
            load[u] = lv + t
            heapq.heappush(h, (load[u], u))
    return load


def token(n, p, topo, strategy, routes, ctx, physical=None):
    """one decode token; returns timing breakdown"""
    P = physical or n                                   # physical units carrying the n logical workers
    vpp = math.ceil(n / P)
    comp = comm = sync = idle = lat_part = 0.0
    moved = 0
    work = 0.0
    stages = 0
    imb = []
    cache = {}
    for l in range(LAYERS):
        kind = ("mla" if l in FULL else "kda") + ("0" if l == 0 else "")
        for si, (sname, ops, gather, aligned) in enumerate(layer_stages(l, ctx)):
            ep_dep = strategy == "ep" and sname.startswith("moe.experts")
            key = (kind, si)
            if ep_dep or key not in cache:
                rl = routes.get(l) if ep_dep else None
                load = place(ops, n, p, rl, strategy)
                if P < n:                                   # time-multiplex logical workers on physical units
                    phys = np.zeros(P)
                    for u in range(n):
                        phys[u % P] += load[u]
                    tasks = sum(1 for _ in ops)
                    phys += vpp * p["switch_us"] * 1e-6 * min(1, tasks)
                    load = phys
                if p.get("split_heads") == "all":                # partial softmax states merged across KV chunks
                    # (modelled pessimistically as an all-gather to every unit; the real merge is a reduction)
                    gather += sum(o.heads * (o.split - 1) * o.merge_bytes for o in ops if o.merge_bytes)
                ct, lt, mv = comm_time(topo, P, gather, p)       # aligned stages declare only what they gather
                # sync 'global' (default): a barrier after every stage; 'dataflow': only stages that gather data
                # need one — aligned stages with nothing to gather depend on locally produced rows only
                bt = barrier(topo, P, p) if (p.get("sync", "global") == "global" or gather > 0) else 0.0
                cache[key] = (float(load.max()), float(load.mean()), float(load.sum()), ct, lt, mv, bt)
            mx, mean, tot, ct, lt, mv, bt = cache[key]
            comp += mx
            idle += mx - mean
            work += tot
            comm += ct
            lat_part += lt
            sync += bt
            moved += mv
            stages += 1
            imb.append(mx / mean if mean > 0 else 1.0)
    # LM head (rows of the vocabulary sharded) + final gather of the argmax (tiny)
    lm = Op("lm_head", VOCAB, D)
    load = place([lm], P, p, None, "shard")
    comp += float(load.max())
    work += float(load.sum())
    idle += float(load.max() - load.mean())
    total = comp + comm + sync
    return dict(units=n, physical=P, topo=topo, strategy=strategy, latency_s=total, compute_s=comp, comm_s=comm,
                sync_s=sync, idle_s=idle, work_s=work, stages=stages, noc_bytes=moved,
                load_imbalance=comp / (work / P), latency_part_s=lat_part)   # work-weighted: busiest / mean


def resident_bytes(ctx):
    dense = 0
    for l in range(LAYERS):
        for _, ops, _, _ in layer_stages(l, ctx):
            for o in ops:
                if o.M and o.group is None:
                    dense += o.wbytes
    dense += q4b(VOCAB, D)
    experts = (LAYERS - 1) * E * (2 * mxb(INTER, LAT) + mxb(LAT, INTER))
    kda_state = (LAYERS - len(FULL)) * HK * DK * DK * 4
    kv = len(FULL) * ctx * (R + DR + ID) * 2
    return dict(dense=dense, experts=experts, kda_state=kda_state, kv_cache=kv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="16,64,256,512,1600")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--local-GBps", type=float, default=50.0)
    ap.add_argument("--unit-GFLOPs", type=float, default=512.0)
    ap.add_argument("--link-GBps", type=float, default=16.0)
    ap.add_argument("--hop-ns", type=float, default=4.0)
    ap.add_argument("--unit-mem-GB", type=float, default=4.0)
    ap.add_argument("--ssd-GBps", default="2,7")
    ap.add_argument("--granule", default="16", help="rows per granule: 16 (QMV lane pass) or auto")
    ap.add_argument("--out", default=K + "parallel_sim.json")
    a = ap.parse_args()
    p = dict(local_GBps=a.local_GBps, unit_GFLOPs=a.unit_GFLOPs, link_GBps=a.link_GBps, hop_ns=a.hop_ns,
             granule_rows=a.granule if a.granule == "auto" else int(a.granule), switch_us=0.2)
    rz = np.load(K + "gen_paris_q8pack.router.npz")
    routes = {}                                          # (layer, position) rows; the LAST position = a decode token
    for (l, pos), ids in zip(rz["keys"].tolist(), rz["ids"].tolist()):
        if l not in routes or pos > routes[l][0]:
            routes[l] = (pos, [int(x) for x in ids[:TOPK]])
    routes = {l: v[1] for l, v in routes.items()}
    units = [int(x) for x in a.units.split(",")]
    rb = resident_bytes(a.ctx)
    total_res = sum(rb.values())
    rows = []
    one = token(1, p, "mesh", "shard", routes, a.ctx)
    for topo in TOPO:
        for strat in ("shard", "ep"):
            for n in units:
                r = token(n, p, topo, strat, routes, a.ctx)
                r["speedup_vs_1_unit"] = one["latency_s"] / r["latency_s"]
                r["parallel_efficiency"] = r["speedup_vs_1_unit"] / n
                s = r["speedup_vs_1_unit"]
                r["karp_flatt_serial_fraction"] = (1 / s - 1 / n) / (1 - 1 / n)
                r["comm_share"] = r["comm_s"] / r["latency_s"]
                r["sync_share"] = r["sync_s"] / r["latency_s"]
                r["idle_share"] = r["idle_s"] / r["latency_s"]
                r["resident_GB_per_unit"] = total_res / n / 1e9
                r["fits_unit_memory"] = total_res / n <= a.unit_mem_GB * 1e9
                r["aggregate_local_GBps"] = n * a.local_GBps
                rows.append(r)
    virt = []
    for P in (16, 64, 256):
        r = token(1600, p, "mesh", "shard", routes, a.ctx, physical=P)
        virt.append(dict(logical=1600, physical=P, latency_s=r["latency_s"],
                         vs_physical_only=token(P, p, "mesh", "shard", routes, a.ctx)["latency_s"]))
    # laptop: all units share the 24 GB host; non-resident weights stream from the SSD (bandwidth PARAMETER)
    stream_q4 = 42.35e9                                  # Q4 dense + experts streamed per token after 14 GiB residency
    laptop = []
    for bw in [float(x) for x in a.ssd_GBps.split(",")]:
        for n in units:
            r = token(n, p, "mesh", "shard", routes, a.ctx)
            io = stream_q4 / (bw * 1e9)
            laptop.append(dict(units=n, ssd_GBps=bw, io_s=io, units_s=r["latency_s"], latency_s=max(io, r["latency_s"]),
                               bound="storage" if io > r["latency_s"] else "units"))
    sens = []
    for topo in ("mesh", "hier"):
        for hop in (2.0, 4.0, 8.0):
            for link in (16.0, 64.0):
                for loc in (50.0, 100.0, 400.0):
                    q = dict(p, hop_ns=hop, link_GBps=link, local_GBps=loc)
                    o1 = token(1, q, topo, "shard", routes, a.ctx)["latency_s"]
                    for n in (256, 1600):
                        r = token(n, q, topo, "shard", routes, a.ctx)
                        sens.append(dict(topo=topo, hop_ns=hop, link_GBps=link, local_GBps=loc, units=n,
                                         latency_s=r["latency_s"], speedup=o1 / r["latency_s"],
                                         efficiency=o1 / r["latency_s"] / n,
                                         comm_share=r["comm_s"] / r["latency_s"],
                                         sync_share=r["sync_s"] / r["latency_s"]))
    # directive (f): interconnect comparison incl. crossbar, hierarchical cluster size, sync mode, barrier tree
    ic = []
    for n in units:
        for topo, cl in [("mesh", None), ("ring", None), ("crossbar", None)] + [("hier", c) for c in (4, 8, 16, 32, 64)]:
            for sync, bar, sh in (("global", "mesh", False), ("dataflow", "mesh", False), ("dataflow", "tree", False),
                                  ("dataflow", "tree", "kda"), ("dataflow", "tree", "all")):
                q = dict(p, sync=sync, barrier=bar, split_heads=sh, **({"cluster": cl} if cl else {}))
                r = token(n, q, topo, "shard", routes, a.ctx)
                ic.append(dict(units=n, topo=topo, cluster=cl, sync=sync, barrier=bar, split_heads=sh,
                               latency_s=r["latency_s"],
                               speedup=one["latency_s"] / r["latency_s"],
                               efficiency=one["latency_s"] / r["latency_s"] / n,
                               comm_share=r["comm_s"] / r["latency_s"], sync_share=r["sync_s"] / r["latency_s"],
                               idle_share=r["idle_s"] / r["latency_s"], hops=diameter(topo, n, q),
                               crossbar_crosspoints=(n * n if topo == "crossbar" else
                                                     (cl * cl * math.ceil(n / cl) if topo == "hier" else None))))
    res = dict(label="ARCH software simulation (exact Kimi shapes, real routes, parameterised machine; ASSUMED 1 GHz "
                     "for 128-bit links); no hardware measurement", params=dict(vars(a), **p),
               resident_bytes_GB={k: round(v / 1e9, 2) for k, v in rb.items()}, one_unit=one, rows=rows,
               virtual=virt, laptop=laptop, sensitivity=sens, interconnect=ic)
    json.dump(res, open(a.out, "w"), indent=1)
    print("resident GB", res["resident_bytes_GB"], "1 unit %.1f ms" % (one["latency_s"] * 1e3))
    for r in rows:
        if r["strategy"] == "shard" or r["topo"] == "mesh":
            print("%-12s %-5s N=%4d  %.3f ms  S=%.0f  eff=%.2f  comm=%.0f%% sync=%.0f%% idle=%.0f%% imb=%.2f  "
                  "NoC=%.1f MB  mem/unit=%.2f GB" % (
                      r["topo"], r["strategy"], r["units"], r["latency_s"] * 1e3, r["speedup_vs_1_unit"],
                      r["parallel_efficiency"], 100 * r["comm_share"], 100 * r["sync_share"], 100 * r["idle_share"],
                      r["load_imbalance"], r["noc_bytes"] / 1e6, r["resident_GB_per_unit"]))
    for v in virt:
        print("virtual", v)
    for x in laptop:
        print("laptop", x)


if __name__ == "__main__":
    main()
