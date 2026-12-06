#!/usr/bin/env python3
"""VOID RUNTIME (directive 2026-12-05 f) — one object that runs Kimi K3.1 Pro with every VOID engine connected in the
execution path, and monitors it.  It composes the existing engines (no second copy of any):

  memory      KimiHub (coalesced / demand-first I/O) or MemoHub (byte-capped RAM memo), residency planner (resident_gb),
              VOID Distributed Memory placement map (tools/vz_dist_mem.py) for N-unit machines (ARCH),
  weights     KimiPacked Q8 / Q4 pack, PackStore on the SSD, per-role precision map (VOID Adaptive Precision),
  prediction  S25 prefetch admission (router-ranked expert prefetch with cancellation) + dense next-layer prefetch,
  compute     ParallelExperts: N logical workers on P physical workers, static or dynamic (rebalancing) mapping,
  resume      execution checkpoint after every phase (KimiReal.save_state / load_state); on an error the step is
              retried once from the last committed checkpoint,
  monitor     per phase: wall, bytes read and read bandwidth, expert / dense wait, prefetch issued / hits / cancelled /
              wasted (+ wasted bytes, precision, recall), logical-worker communication bytes and idle (sync) share,
              peak RSS, errors, resumes.

Precision rule: a role is put in Q4 only if it is listed in `adopt` AND passes the strict gate on the measured
`precision_check.json` (prefill error <= 3x Q8 and route agreement >= Q8 - 0.01); nothing is adopted by default (the
whole-model token check is still pending).  Labels: CPU (measured in this container) for every run-time number.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vz_kimi_precision_check import ROLES as ROLE_RX  # noqa: E402  (one role table, measured there)


class PrecisionPolicy:
    """per-role Q4 / Q8 decision from the measured sensitivity file (VOID Adaptive Precision)"""

    def __init__(self, check_path=None, adopt=()):
        self.adopt, self.passed, self.rows = list(adopt), [], {}
        if check_path and os.path.exists(check_path):
            prec = json.load(open(check_path))
            q8 = prec["rows"][0]
            for r in prec["rows"]:
                if r["config"].startswith("q4:"):
                    ok = (r["rel_err_per_phase"][0] <= 3 * q8["rel_err_per_phase"][0]
                          and r["route_agreement"] >= q8["route_agreement"] - 0.01)
                    self.rows[r["config"][3:]] = ok
                    if ok:
                        self.passed.append(r["config"][3:])
        bad = [r for r in self.adopt if r not in self.passed]
        if bad:
            raise ValueError("refusing Q4 for roles that did not pass the measured gate: %s" % bad)

    def fmt_map(self):
        return {ROLE_RX[r]: "q4" for r in self.adopt if r in ROLE_RX}


def pf_summary(trace, eb=None):
    """prediction quality of the S25 expert prefetch over a trace slice"""
    tr = [x for x in trace if isinstance(x, dict) and "experts" in x]
    iss = sum(x.get("pf_issued", 0) for x in tr)
    hit = sum(x.get("pf_hits", 0) for x in tr)
    used = sum(x["experts"] for x in tr if "pf_issued" in x)
    wasted = sum(x.get("pf_wasted", 0) for x in tr)
    return dict(issued=iss, hits=hit, cancelled=sum(x.get("pf_cancelled", 0) for x in tr), wasted=wasted,
                precision=round(hit / iss, 4) if iss else None, recall=round(hit / used, 4) if used else None,
                wasted_bytes=None if eb is None else int(wasted * eb))


class VoidRuntime:
    def __init__(self, fmt="q8", keep=8, resident_gb=0.0, precision=None, adopt=(), admission=None, hub=None,
                 memo_gb=None, parallel=None, async_experts=True, expert_chunk=4, max_seq=64, checkpoint=None,
                 model_factory=None):
        self.cfg = dict(fmt=fmt, keep=keep, resident_gb=resident_gb, adopt=list(adopt), admission=admission, hub=hub,
                        memo_gb=memo_gb, parallel=parallel, async_experts=async_experts, expert_chunk=expert_chunk)
        self.policy = PrecisionPolicy(precision, adopt)
        self.checkpoint = checkpoint
        self.phases, self.errors, self.resumes = [], [], 0
        self.model = (model_factory or self._build)(max_seq)

    def _build(self, max_seq):
        import vz_kimi_pack as KP
        kw = dict(async_experts=self.cfg["async_experts"], expert_chunk=self.cfg["expert_chunk"])
        if self.cfg["memo_gb"] is not None:
            from vz_kimi_precision_check import MemoHub
            kw["hub"] = MemoHub(cap_gb=self.cfg["memo_gb"], **(self.cfg["hub"] or {}))
        elif self.cfg["hub"]:
            import vz_kimi_hub as HUB
            kw["hub"] = HUB.KimiHub(**self.cfg["hub"])
        if self.cfg["admission"] is not None:
            from vz_prefetch_admission import PrefetchAdmission
            kw["admission"] = PrefetchAdmission(**self.cfg["admission"])
        m = KP.KimiPacked(fmt=self.cfg["fmt"], keep=self.cfg["keep"], resident_gb=self.cfg["resident_gb"],
                          fmt_map=self.policy.fmt_map() or None, max_seq=max_seq, **kw)
        if self.cfg["parallel"]:
            import vz_parallel_exec as PX
            m.par = PX.ParallelExperts(**self.cfg["parallel"])
        return m

    # ------------------------------------------------------------------ execution with monitoring and resume
    def _forward(self, toks, layers):
        m = self.model
        return m.forward(toks) if not layers else m.forward(toks, stop_after=layers)

    def step(self, name, toks, layers=0):
        m = self.model
        n0, h0 = len(m.trace), m.hub.stats()
        ps0 = len(m.par.stats) if getattr(m, "par", None) is not None else 0
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t = time.perf_counter()
        try:
            out = self._forward(toks, layers)
        except Exception as e:                                     # record, restore the last checkpoint, retry once
            self.errors.append(dict(phase=name, error="%s: %s" % (type(e).__name__, e)))
            if not (self.checkpoint and os.path.exists(self.checkpoint + ".json")):
                raise
            m.load_state(self.checkpoint)
            self.resumes += 1
            n0 = len(m.trace)
            out = self._forward(toks, layers)
        wall = time.perf_counter() - t
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        h1 = m.hub.stats()
        tr = [x for x in m.trace[n0:] if isinstance(x, dict)]
        ex = [x for x in tr if "experts" in x]
        cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        eb = (getattr(m, "ew", {}) or {}).get("eb")
        rec = dict(phase=name, tokens=len(toks), wall_s=round(wall, 3), cpu_util=round(cpu / max(wall, 1e-9) /
                                                                                       os.cpu_count(), 3),
                   bytes_read=h1["bytes"] - h0["bytes"], read_MBps=round((h1["bytes"] - h0["bytes"]) / max(wall, 1e-9)
                                                                         / 1e6, 1),
                   expert_wait_s=round(sum(x.get("expert_fetch_s", 0) for x in ex), 3),
                   dense_wait_s=round(sum(x.get("wait_s", 0) for x in tr), 3),
                   expert_compute_s=round(sum(x.get("expert_compute_s", 0) or 0 for x in ex), 3),
                   experts=sum(x["experts"] for x in ex), prefetch=pf_summary(tr, eb), peak_rss_mb=_rss_mb())
        par = getattr(m, "par", None)
        if par is not None and len(par.stats) > ps0:
            s = par.stats[ps0:]
            wall_p = sum(x["wall_A"] + x["wall_B"] for x in s)
            busy = sum(x["busy_logical"] for x in s)
            rec["parallel"] = dict(logical=par.n, physical=par.P, sched=par.sched, comm_MB=round(
                sum(x["noc_bytes"] for x in s) / 1e6, 3), wall_s=round(wall_p, 4),
                idle_share=round(1 - busy / max(1e-12, wall_p * par.P), 3))
        arr = np.ascontiguousarray(out, np.float32)
        rec["out_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
        self.phases.append(rec)
        if self.checkpoint:
            m.save_state(self.checkpoint, meta=dict(phase=name, phases=len(self.phases)))
        return out, rec

    def run(self, prompt_ids, decode_ids, layers=0):
        """prefill + teacher-forced decode of decode_ids (identical work in every configuration)"""
        outs = [self.step("prefill", list(prompt_ids), layers)[0]]
        for i, t in enumerate(decode_ids):
            outs.append(self.step("decode%d" % (i + 1), [int(t)], layers)[0])
        return outs

    def report(self):
        dec = [p for p in self.phases if p["phase"].startswith("decode")]
        pre = [p for p in self.phases if p["phase"] == "prefill"]
        tpot = float(np.mean([p["wall_s"] for p in dec])) if dec else None
        return dict(config=self.cfg, precision=dict(passed=self.policy.passed, adopted=self.policy.adopt),
                    prefill_s=pre[0]["wall_s"] if pre else None, tpot_s=None if tpot is None else round(tpot, 3),
                    decode_tokens_per_s=None if not tpot else round(1 / tpot, 5),
                    peak_rss_mb=max(p["peak_rss_mb"] for p in self.phases) if self.phases else None,
                    errors=self.errors, resumes=self.resumes, phases=self.phases)


def _rss_mb():
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmHWM"):
                return round(int(ln.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4, help="0 = whole model (slice numbers are labelled 'slice')")
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--configs", default="base,runtime")
    ap.add_argument("--memo-gb", type=float, default=4.0)
    ap.add_argument("--out", default="results/kimi_k31/runtime_check.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"][:a.decode]
    import tempfile
    ck = os.path.join(tempfile.mkdtemp(), "ck")
    CONF = {
        "base": dict(),                                                         # executor as S15 "s19"
        "runtime": dict(admission=dict(p_min=0.3), hub=dict(coalesce=True, priority=True),
                        parallel=dict(n_logical=64, n_physical=4, sched="dynamic"), checkpoint=ck,
                        precision="results/kimi_k31/precision_check.json"),
    }
    rows, ref_out = [], None
    for name in a.configs.split(","):
        rt = VoidRuntime(memo_gb=a.memo_gb, max_seq=len(ids) + a.decode + 8, **CONF[name])
        outs = rt.run(ids, gen, a.layers)
        r = rt.report()
        r["name"] = name
        if ref_out is None:
            ref_out = outs
        r["identical_to_first_config"] = all(np.array_equal(x, y) for x, y in zip(outs, ref_out))
        rows.append(r)
        print(name, r["prefill_s"], r["tpot_s"], r["identical_to_first_config"], flush=True)
        del rt
    json.dump(dict(label="CPU (this 4-core container, weights over the network, memo cap %s GB); first %s layers"
                         % (a.memo_gb, a.layers or "all"), rows=rows), open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
