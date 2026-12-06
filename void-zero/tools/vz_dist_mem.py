#!/usr/bin/env python3
"""VOID DISTRIBUTED MEMORY (directive 2026-12-05 f) — where every byte of the model lives on an N-unit machine.

A placement map for weight-stationary execution: every matrix is split into the SAME row shards the executor uses
(`vz_parallel_exec.shards`, granule 16 rows), shard j owned by exactly one unit; small tensors (vectors, norms,
biases) are replicated to every unit (their replicated bytes are reported, nothing else is duplicated).  Tiers, in
order, each with its own bandwidth (a PARAMETER, never equal unless measured):
    unit   — unit-local memory (HBM / SRAM-class on a VOID engine; ARCH),
    host   — host RAM (the residency planner's budget on the laptop),
    ssd    — external SSD, read on demand (never treated as RAM / HBM),
Hottest tensors go first: dense / attention / shared / router are used by every token (heat 1); a routed expert's heat
is its observed selection frequency on real routes (results/kimi_k31/gen_paris_q8pack.router.npz) — so when units are too small the
coldest experts spill to host RAM, then to the SSD.

`where(name)` answers which unit(s) hold which rows; `token_movement(experts)` gives the bytes one decode token reads
from each tier and the ARCH time for given bandwidths.  Labels: ARCH (a model of a machine that does not exist); the
sizes are the exact tensor sizes of the pinned checkpoint (safetensors headers).
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_parallel_exec as PX  # noqa: E402

EXP = re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.")


def heat_from_router(npz_path, exclude_pos=()):
    """{(layer, expert): selections per token} from a reference run's router dump (positions in exclude_pos left out,
    so the token being measured is not used to place its own experts)"""
    z = np.load(npz_path)
    keep = [i for i, (_, p) in enumerate(z["keys"]) if int(p) not in set(exclude_pos)]
    keys, ids = z["keys"][keep], z["ids"][keep]
    toks = len({int(p) for _, p in keys}) or 1
    h = {}
    for (l, _), row in zip(keys, ids):
        for e in row:
            h[(int(l), int(e))] = h.get((int(l), int(e)), 0) + 1
    return {k: v / toks for k, v in h.items()}


class Placement:
    def __init__(self, tensors, n_units, unit_bytes, host_bytes, heat=None, gran=16, replicate_max=0):
        """tensors: {name: (shape tuple, nbytes)}; heat: {(layer, expert): freq} (default 1/E-uniform unknown -> 0.5)"""
        self.N, self.unit_bytes, self.host_bytes, self.gran = int(n_units), int(unit_bytes), int(host_bytes), gran
        self.loc = {}
        self.unit_used = np.zeros(max(self.N, 1), np.int64)
        self.host_used = 0
        self.replicated_bytes = 0
        heat = heat or {}

        def h(n):
            m = EXP.search(n)
            return heat.get((int(m.group(1)), int(m.group(2))), 0.0) if m else 1.0
        small = [n for n, (sh, nb) in tensors.items() if len(sh) < 2 or sh[0] <= 1 or nb <= replicate_max]
        for n in small:                                          # replicated, always resident on every unit
            nb = tensors[n][1]
            if self.N and self.unit_used.max() + nb <= self.unit_bytes:
                self.unit_used += nb
                self.replicated_bytes += nb * self.N
                self.loc[n] = dict(tier="unit", replicated=True, bytes=nb)
            elif self.host_used + nb <= self.host_bytes:
                self.host_used += nb
                self.loc[n] = dict(tier="host", bytes=nb)
            else:
                self.loc[n] = dict(tier="ssd", bytes=nb)
        big = sorted((n for n in tensors if n not in self.loc), key=lambda n: (-h(n), n))
        unit_full = self.N == 0
        self.plans = {}                                          # rows M -> (shard plan, rows per unit)
        for n in big:
            sh, nb = tensors[n]
            M = sh[0]
            rb = nb / M                                          # bytes per row (packed formats keep whole rows)
            if not unit_full:
                if M not in self.plans:
                    pl = PX.shards(M, self.N, gran)
                    self.plans[M] = (pl, np.array([sum(b - a for a, b in rr) for rr in pl], np.int64))
                rows = self.plans[M][1]
                add = np.rint(rows * rb).astype(np.int64)
                if (self.unit_used + add).max() <= self.unit_bytes:
                    self.unit_used += add
                    self.loc[n] = dict(tier="unit", bytes=nb, heat=h(n), rows=M)
                    continue
                unit_full = True                                  # hottest-first: everything colder spills too
            if self.host_used + nb <= self.host_bytes:
                self.host_used += nb
                self.loc[n] = dict(tier="host", bytes=nb, heat=h(n))
            else:
                self.loc[n] = dict(tier="ssd", bytes=nb, heat=h(n))
        self.heat = h

    def shards(self, name):
        """[(unit, row_from, row_to)] of a unit-tier matrix"""
        pl = self.plans[self.loc[name]["rows"]][0]
        return [(j, a, b) for j, rr in enumerate(pl) for a, b in rr]

    def where(self, name):
        d = dict(self.loc[name])
        if d["tier"] == "unit" and not d.get("replicated"):
            d["shards"] = self.shards(name)
        return d

    def check(self, tensors):
        """invariants: every tensor placed once; every row of a unit-tier matrix owned by exactly one unit; capacity"""
        assert set(self.loc) == set(tensors)
        for M, (pl, _) in self.plans.items():                   # one check per distinct shard plan
            seen = np.zeros(M, np.int32)
            for rr in pl:
                for a, b in rr:
                    seen[a:b] += 1
            assert (seen == 1).all(), M
        for n, d in self.loc.items():
            if d["tier"] == "unit" and not d.get("replicated"):
                assert d["rows"] == tensors[n][0][0], n
        assert self.unit_used.max() <= self.unit_bytes or self.N == 0
        assert self.host_used <= self.host_bytes
        return True

    def summary(self):
        by = {"unit": 0, "host": 0, "ssd": 0}
        for d in self.loc.values():
            by[d["tier"]] += d["bytes"]
        return dict(units=self.N, unit_GB=round(self.unit_bytes / 1e9, 3), host_GB=round(self.host_bytes / 1e9, 3),
                    bytes_GB={k: round(v / 1e9, 3) for k, v in by.items()},
                    per_unit_max_GB=round(float(self.unit_used.max()) / 1e9, 4),
                    per_unit_mean_GB=round(float(self.unit_used.mean()) / 1e9, 4),
                    unit_imbalance=round(float(self.unit_used.max() / max(1, self.unit_used.mean())), 4),
                    replicated_GB=round(self.replicated_bytes / 1e9, 4), duplicated_matrix_bytes=0)

    def token_movement(self, used, bw):
        """used: names read by one token; bw: {'unit','host','ssd'} GB/s.  Unit-tier bytes are read in parallel by
        their owners (time = max over units); host / ssd bytes cross the host link / the SSD once (ARCH)."""
        per_unit = np.zeros(max(self.N, 1))
        host = ssd = 0
        for n in used:
            d = self.loc[n]
            if d["tier"] == "unit":
                if d.get("replicated"):
                    per_unit += d["bytes"]
                else:
                    per_unit += self.plans[d["rows"]][1] * (d["bytes"] / d["rows"])
            elif d["tier"] == "host":
                host += d["bytes"]
            else:
                ssd += d["bytes"]
        t = dict(unit_s=float(per_unit.max()) / (bw["unit"] * 1e9), host_s=host / (bw["host"] * 1e9),
                 ssd_s=ssd / (bw["ssd"] * 1e9))
        return dict(unit_bytes=float(per_unit.sum()), host_bytes=host, ssd_bytes=ssd, **{k: round(v, 5) for k, v in t.items()},
                    bound=max(t, key=t.get), time_s=round(max(t.values()), 5))


def kimi_tensors(hub):
    """{name: (shape, nbytes)} of the language-model weights in the pinned checkpoint (exact header sizes)"""
    return {n: (tuple(t["shape"]), int(t["n"])) for n, t in hub.T.items() if n.startswith("language_model.")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", default="results/kimi_k31/gen_paris_q8pack.router.npz")
    ap.add_argument("--out", default="results/kimi_k31/dist_mem.json")
    a = ap.parse_args()
    import vz_kimi_hub as HUB
    hub = HUB.KimiHub()
    T = kimi_tensors(hub)
    z = np.load(a.router)
    first = int(min(int(p) for _, p in z["keys"]))
    dec = sorted({int(p) for _, p in z["keys"]})[-1]                   # one decode position of the reference run
    heat = heat_from_router(a.router, exclude_pos=[dec])               # out-of-sample for the measured token
    used_exp = {(int(l), int(e)) for (l, p), row in zip(z["keys"], z["ids"]) if int(p) == dec for e in row}
    used = [n for n in T if not EXP.search(n) or
            (int(EXP.search(n).group(1)), int(EXP.search(n).group(2))) in used_exp]
    used = [n for n in used if not n.endswith("embed_tokens.weight")]
    rows = []
    bws = [dict(unit=100, host=50, ssd=7), dict(unit=100, host=50, ssd=2)]
    for N, ug, hg in ((0, 0, 14), (16, 16, 14), (64, 16, 14), (256, 8, 14), (512, 4, 14), (1600, 1, 14),
                      (1600, 0.5, 14), (64, 4, 14), (16, 1, 14)):
        p = Placement(T, N, int(ug * 1e9), int(hg * 2 ** 30), heat=heat)
        p.check(T)
        r = dict(summary=p.summary(), movement=[dict(bw=b, **p.token_movement(used, b)) for b in bws])
        rows.append(r)
        s = r["summary"]
        print(N, ug, s["bytes_GB"], s["per_unit_max_GB"], [m["time_s"] for m in r["movement"]], flush=True)
    json.dump(dict(label="ARCH: placement of the exact Kimi K3.1 Pro tensors (pinned checkpoint headers) on N units "
                         "+ host RAM + SSD; heat from the real routes of every position EXCEPT the measured decode "
                         "token (out-of-sample); bandwidths are PARAMETERS; time = data-movement time only (no "
                         "compute, no interconnect: see parallel_sim.json for those)",
                   tensors=len(T), total_GB=round(sum(v[1] for v in T.values()) / 1e9, 2),
                   decode_token_tensors=len(used), decode_position=dec, first_position=first, rows=rows),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
