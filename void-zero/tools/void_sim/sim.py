#!/usr/bin/env python3
"""VOID ZERO — execution-driven, cycle-aware simulator of the proposed VOID compute architecture (phase 11).

ALL OUTPUTS OF THIS FILE ARE SIMULATED — never measured hardware.

How it works (two halves, kept separate on purpose):
  functional : the real VZX program runs in the VOID runtime (src/vz_rt.c) with the CPU reference kernels, so every
               output value is real and is compared bit-for-bit with the existing engine;
  timing     : the runtime records one trace record per executed instruction (operands, rows, weight tensor and bytes,
               expert, context length). This module replays that trace on an architecture model and computes cycles.

Architecture model (docs/PHASE11_ARCHITECTURE_SPEC.md):
  tiles          : each = a weight bank (capacity, read bandwidth) + a QMV array (lanes x INT4xINT8 MAC/cycle,
                   separate F32 rate) + a vector unit (FP32 ops/cycle) + an activation buffer
  weight placement: weight-stationary. Dense matrices are row-split over all tiles; each expert is row-split over a
                   group of tiles (group = tiles / top_k so 8 active experts keep every group busy); what does not fit
                   in the banks is streamed by DMA from external memory (shared DMA engine)
  attention units: own the KV cache (KV bandwidth, MAC rate)
  NoC            : activation broadcast (int8 + scales) to the tiles holding a matrix, gather of results, dispatch
                   packets and expert outputs to the reduction unit; hops ~ sqrt(tiles)
  reduction unit : ordered weighted sum of expert outputs (deterministic order, as the reference)
  scheduling     : list scheduling in program order; an instruction starts when its input registers are ready and its
                   resources (all tiles / one tile group / attention units / DMA) are free; dispatch regions of
                   different experts run concurrently on their groups; one completion token per dispatch
  per instruction: issue cycles + input broadcast + max(compute, bank read, DMA wait) + output gather
"""
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass

OPS = ["END", "EMB", "NORM", "QMV", "MAP", "CLIP", "ROPE", "KVW", "ATT", "ROUTE", "DSP", "BIAS", "PF"]
VEC_COST = {"NORM": 4, "MAP": 3, "ROPE": 6, "CLIP": 1, "BIAS": 1, "EMB": 2, "ROUTE": 10}   # FP32 ops per element


@dataclass
class Arch:
    name: str
    clock_ghz: float
    tiles: int
    lanes_per_tile: int
    macs_per_lane: float            # INT4xINT8 MAC per lane per cycle
    f32_macs_per_tile: float        # FP32 MAC per tile per cycle (F32 weights, e.g. the router)
    bank_bytes_per_cycle: float     # weight read bandwidth per tile
    bank_capacity_mb: float         # per tile
    vec_ops_per_cycle: float        # FP32 ops per tile per cycle
    att_units: int
    att_macs_per_cycle: float       # per attention unit
    kv_bytes_per_cycle: float       # per attention unit
    noc_bytes_per_cycle: float      # per link
    noc_hop_cycles: int
    dma_bytes_per_cycle: float      # external memory -> banks (whole chip)
    issue_cycles: int               # per instruction
    sync_cycles: int                # per dispatch completion token
    kernel_efficiency: float = 1.0  # fraction of peak compute/bank rate reached (1.0 = ideal hardware)
    top_k: int = 8
    expert_groups: int = 0          # 0: tiles // top_k (one group per active expert); 1: every expert striped over all tiles
    notes: str = ""

    def cycles_to_s(self, c):
        return c / (self.clock_ghz * 1e9)


# --------------------------------------------------------------------------------------- architecture presets
PRESETS = {
    # calibration: the 4-core CPU of this machine expressed in the same model (rates from measurements in
    # results/phase8_1 and results/phase9: 48 GB/s DRAM, Q4 GEMV ~25 G MAC/s per core at best, T=1 efficiency ~0.3)
    "cpu4_calibration": Arch("cpu4_calibration", 2.1, 4, 1, 12.0, 19.0, 5.7, 3750, 16, 4, 8, 5.7, 64, 50, 5.7,
                             4000, 20000, kernel_efficiency=0.3,
                             notes="this VM's CPU as 4 'tiles' sharing DRAM; used to check the model against measured times"),
    # an FPGA-class VOID implementation: 32 tiles = 32 HBM pseudo-channels (~460 GB/s total, UNVERIFIED board figure),
    # 300 MHz fabric, 64 lanes x 2 INT8-equivalent MAC/cycle per tile
    "fpga_hbm_32t": Arch("fpga_hbm_32t", 0.3, 32, 64, 2.0, 16.0, 48.0, 512, 32, 4, 128, 64.0, 32, 4, 40.0,
                         20, 200, kernel_efficiency=0.7,
                         notes="hypothetical FPGA design point; HBM figures UNVERIFIED (docs/PHASE12)"),
    # a memory-centric VOID chip: 128 tiles with near-bank compute (32 B/cycle each at 1 GHz = 4 TB/s internal)
    "void_pim_128t": Arch("void_pim_128t", 1.0, 128, 64, 2.0, 32.0, 32.0, 64, 64, 8, 256, 128.0, 64, 2, 64.0,
                          10, 100, kernel_efficiency=0.8,
                          notes="design point of docs/15: compute next to every bank; capacity 8 GB on chip"),
}


class Sim:
    def __init__(self, arch: Arch):
        self.a = arch
        self.groups = arch.expert_groups or max(1, arch.tiles // arch.top_k)   # number of expert groups
        self.group_tiles = max(1, arch.tiles // self.groups)
        self.resident = {}                                       # weight key -> bool
        self.capacity = arch.bank_capacity_mb * 2**20 * arch.tiles
        self.used = 0.0

    # ------------------------------------------------------------------ placement
    def place(self, key, nbytes):
        if key not in self.resident:
            ok = self.used + nbytes <= self.capacity
            if ok:
                self.used += nbytes
            self.resident[key] = ok
        return self.resident[key]

    def group_of(self, layer, expert):
        return (layer * 131 + expert) % self.groups

    # ------------------------------------------------------------------ cost of one matrix instruction on n tiles
    def matmul_cycles(self, r, n_tiles, key):
        a = self.a
        macs = float(r["rows"]) * r["w_M"] * max(1, r["w_K"])
        rate = (a.f32_macs_per_tile if r["w_dtype"] == 0 else a.lanes_per_tile * a.macs_per_lane) * a.kernel_efficiency
        compute = macs / n_tiles / rate
        resident = self.place(key, r["w_bytes"])
        bank = r["w_bytes"] / n_tiles / (a.bank_bytes_per_cycle * a.kernel_efficiency)
        dma = 0.0 if resident else r["w_bytes"] / a.dma_bytes_per_cycle
        hops = math.sqrt(n_tiles)
        noc_in = (r["rows"] * r["in_cols"] * (1 + 4 / 64)) / a.noc_bytes_per_cycle + hops * a.noc_hop_cycles
        noc_out = (r["rows"] * r["out_cols"] * 4) / (a.noc_bytes_per_cycle * max(1.0, hops)) + hops * a.noc_hop_cycles
        parts = dict(compute=compute, bank=bank, dma=dma, noc=noc_in + noc_out, issue=a.issue_cycles)
        body = max(compute, bank)
        return parts, macs, resident, body

    # ------------------------------------------------------------------ run a trace
    def run(self, trace, kvd_hint=None):
        a = self.a
        reg_ready = defaultdict(float)
        free = dict(groups=[0.0] * self.groups, att=0.0, dma=0.0)
        stats = dict(cycles=0.0, macs=0.0, weight_bytes_bank=0.0, weight_bytes_dma=0.0, noc_bytes=0.0, kv_bytes=0.0,
                     vec_ops=0.0, busy_tile_cycles=0.0, by_op=defaultdict(float), limiter=defaultdict(float),
                     instructions=0, dispatches=0, expert_invocations=0)
        kvd = dict(kvd_hint or {})
        pending_region = []                                       # region records of the next DSP
        t_end = 0.0

        def all_tiles_free():
            return max(free["groups"])

        def occupy_all(t):
            for g in range(self.groups):
                free["groups"][g] = t

        for r in trace:
            op = OPS[r["op"]] if r["op"] < len(OPS) else "?"
            if r["flags"] & 1:                                   # inside a dispatch region: scheduled by its DSP
                pending_region.append(r)
                continue
            if op in ("END", "PF"):
                continue
            stats["instructions"] += 1
            o = [x for x in r["o"]]
            reads = [x for x in o[1:] if x != 0xFFFF]
            if op in ("CLIP", "ROPE", "BIAS"):
                reads = [o[0]]
            if op == "KVW":
                reads = [x for x in o[1:3] if x != 0xFFFF]
            ready = max([reg_ready[x] for x in reads] or [0.0])
            if op == "QMV":
                key = ("w", r["pc"], r["w_M"], r["w_K"], r["w_bytes"])
                parts, macs, resident, body = self.matmul_cycles(r, a.tiles, key)
                start = max(ready, all_tiles_free())
                if not resident:
                    dstart = max(free["dma"], start - parts["dma"])   # DMA may run ahead (prefetch from the schedule)
                    free["dma"] = dstart + parts["dma"]
                    start = max(start, free["dma"])
                dur = parts["issue"] + parts["noc"] + body
                end = start + dur
                occupy_all(end)
                stats["macs"] += macs
                stats["weight_bytes_bank" if resident else "weight_bytes_dma"] += r["w_bytes"]
                stats["noc_bytes"] += r["rows"] * (r["in_cols"] * (1 + 4 / 64) + r["out_cols"] * 4)
                stats["busy_tile_cycles"] += body * a.tiles
                lim = max(("compute", parts["compute"]), ("bank", parts["bank"]), ("noc", parts["noc"]), key=lambda kv: kv[1])[0]
                if not resident and parts["dma"] > body:
                    lim = "dma"
                stats["limiter"][lim] += dur
            elif op == "DSP":
                stats["dispatches"] += 1
                d = r["in_cols"]
                pkt = r["n_assign"] * d * (1 + 4 / 64)
                start0 = max(ready, all_tiles_free())
                dispatch = a.issue_cycles + pkt / a.noc_bytes_per_cycle + math.sqrt(a.tiles) * a.noc_hop_cycles
                stats["noc_bytes"] += pkt
                by_exp = defaultdict(list)
                for q in pending_region:
                    by_exp[(q["layer"], q["expert"])].append(q)
                ends, red_bytes = [], 0.0
                for (layer, e), recs in by_exp.items():
                    g = self.group_of(layer, e)
                    t = max(start0 + dispatch, free["groups"][g])
                    rows = 0
                    for q in recs:
                        qop = OPS[q["op"]]
                        if qop == "QMV":
                            key = ("e", layer, e, q["pc"])
                            parts, macs, resident, body = self.matmul_cycles(q, self.group_tiles, key)
                            if not resident:
                                dstart = max(free["dma"], t - parts["dma"])
                                free["dma"] = dstart + parts["dma"]
                                t = max(t, free["dma"])
                            t += parts["issue"] + body + parts["noc"] * 0.25     # inside a group: short NoC paths
                            stats["macs"] += macs
                            stats["weight_bytes_bank" if resident else "weight_bytes_dma"] += q["w_bytes"]
                            stats["busy_tile_cycles"] += body * self.group_tiles
                            stats["limiter"]["compute" if parts["compute"] >= parts["bank"] else "bank"] += body
                            rows = q["rows"]
                        else:                                     # SwiGLU element-wise inside the group
                            n = q["rows"] * q["out_cols"]
                            c = n * VEC_COST.get(qop, 3) / (a.vec_ops_per_cycle * self.group_tiles)
                            t += c
                            stats["vec_ops"] += n * VEC_COST.get(qop, 3)
                    free["groups"][g] = t
                    ends.append(t)
                    red_bytes += rows * r["out_cols"] * 4
                    stats["expert_invocations"] += 1
                red = red_bytes / a.noc_bytes_per_cycle + r["n_assign"] * r["out_cols"] * 2 / (a.vec_ops_per_cycle * a.tiles)
                stats["noc_bytes"] += red_bytes
                end = max(ends or [start0 + dispatch]) + red + a.sync_cycles
                occupy_all(end)
                stats["limiter"]["dispatch+reduce+sync"] += dispatch + red + a.sync_cycles
                pending_region = []
                dur = end - start0
                start = start0
            elif op in ("ATT", "KVW"):
                ctx = r["ctx"]
                if op == "KVW":
                    kvd[r["pc"]] = r["in_cols"]
                    kv_dim = r["in_cols"]
                    by = r["rows"] * kv_dim * 2 * 4
                    dur = a.issue_cycles + by / (a.att_units * a.kv_bytes_per_cycle)
                    stats["kv_bytes"] += by
                    stats["limiter"]["kv"] += dur
                else:
                    kv_dim = kvd.get("last", r["in_cols"])
                    by = 2.0 * ctx * kv_dim * 4
                    macs = 2.0 * r["rows"] * ctx * r["in_cols"]
                    c = macs / (a.att_units * a.att_macs_per_cycle)
                    k = by / (a.att_units * a.kv_bytes_per_cycle)
                    dur = a.issue_cycles + max(c, k)
                    stats["kv_bytes"] += by
                    stats["macs"] += macs
                    stats["limiter"]["attention-compute" if c > k else "kv-bandwidth"] += dur
                if op == "KVW":
                    kvd["last"] = kv_dim
                start = max(ready, free["att"])
                end = start + dur
                free["att"] = end
            else:                                                 # vector instructions over all tiles
                n = r["rows"] * max(r["out_cols"], r["in_cols"])
                ops_ = n * VEC_COST.get(op, 2)
                extra = 0.0
                if op == "EMB" and r["w_bytes"] > 0:
                    extra = r["w_bytes"] / a.dma_bytes_per_cycle         # embedding rows fetched
                    stats["weight_bytes_dma"] += r["w_bytes"]
                dur = a.issue_cycles + ops_ / (a.vec_ops_per_cycle * a.tiles) + extra
                start = max(ready, all_tiles_free())
                end = start + dur
                occupy_all(end)
                stats["vec_ops"] += ops_
                stats["limiter"]["vector+issue"] += dur
            if o[0] != 0xFFFF and op != "KVW":
                reg_ready[o[0]] = end
            stats["by_op"][op] += end - start
            t_end = max(t_end, end)
        stats["cycles"] = t_end
        tot_tile = t_end * a.tiles
        stats["idle_tile_cycles"] = tot_tile - stats["busy_tile_cycles"]
        peak_macs = a.tiles * a.lanes_per_tile * a.macs_per_lane * t_end
        stats["mac_utilization"] = stats["macs"] / peak_macs if peak_macs else 0.0
        stats["seconds"] = a.cycles_to_s(t_end)
        bank_bw = a.tiles * a.bank_bytes_per_cycle * a.clock_ghz * 1e9
        stats["bank_bw_utilization"] = (stats["weight_bytes_bank"] / stats["seconds"]) / bank_bw if t_end else 0.0
        stats["required_weight_GBps"] = (stats["weight_bytes_bank"] + stats["weight_bytes_dma"]) / stats["seconds"] / 1e9 if t_end else 0
        stats["by_op"] = dict(stats["by_op"])
        stats["limiter"] = dict(stats["limiter"])
        stats["resident_weight_MB"] = self.used / 2**20
        stats["weights_not_resident"] = sum(1 for v in self.resident.values() if not v)
        return stats


def summarize(arch, stats, tokens):
    s = dict(stats)
    s["arch"] = asdict(arch)
    s["label"] = "SIMULATED (architecture model replaying a real execution trace) — not measured hardware"
    s["tokens"] = tokens
    s["simulated_ms_per_token"] = stats["seconds"] / max(1, tokens) * 1e3
    s["simulated_tokens_per_s"] = tokens / stats["seconds"] if stats["seconds"] else None
    return s


if __name__ == "__main__":
    print(json.dumps({k: asdict(v) for k, v in PRESETS.items()}, indent=1))
