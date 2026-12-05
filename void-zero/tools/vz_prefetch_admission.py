#!/usr/bin/env python3
"""VOID MEMORY — cost-aware prefetch admission, evaluated on REAL Kimi K3.1 routes (ARCH trace model).

Question: given a ranked list of predicted experts for layer l+1 (issued while layer l computes), how many should be
fetched early?  Fetching more raises the hit count but every wrong expert costs link time (and SSD reads).

Model (per token, per MoE layer; time in units of one expert transfer, 17,547,264 B / link bandwidth):
  * the compute window of layer l lasts RHO units (RHO = experts that fit on the link while layer l computes);
  * prefetches are issued in rank order at window start, one link, one expert at a time;
  * when layer l+1 is routed (window end), the demand misses are fetched; queue discipline:
      fifo   : demand waits behind every issued prefetch (no cancellation),
      cancel : prefetches not yet started are cancelled; the one in flight finishes (VOID I/O queue with priority);
  * stall(l+1) = time from window end until all 16 routed experts are present.
Policies:
  none        : no prefetch;
  fixed_W     : always the top-W predictions (W = 16, 32);
  window      : top-RHO (whatever fits in the window);
  cost_aware  : rank r admitted iff it fits in the window AND its causal hit-rate estimate p_r >= P_MIN
                (beyond the window a prefetch costs one unit for sure and saves at most one unit, so it is never
                admitted; inside the window it is free in time, P_MIN trades wasted bytes against hits).
p_r is estimated online from EARLIER tokens only (hits / issues per rank, prior 0.3, 4 pseudo-counts).
Predictor: similarity-weighted trace frequency (nearest_freq of tools/vz_kimi_trace_predict.py; measured recall 31 %
at 16).  One prompt, 8 positions x 92 MoE layers: small data; the result says which rule to build, not final numbers.
Design rule source: MoE-Infinity's overlap budget (Apache-2.0) — idea only, re-implemented.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vz_kimi_trace_predict import load, EXPERT_BYTES  # noqa: E402


class PrefetchAdmission:
    """Cost-aware prefetch admission unit (VOID MEMORY).  Use: ranked = predictor output (best first);
    issue = adm.admit(ranked, window_s, link_Bps); later adm.observe(ranked, routed_set).
    Admits rank r iff it fits in the compute window's link budget (floor(window_s * link_Bps / expert_bytes)) AND its
    causal hit-rate estimate is >= p_min.  Never admits beyond the window (a late prefetch delays demand fetches)."""

    def __init__(self, expert_bytes=EXPERT_BYTES, p_min=0.3, prior=0.3, pseudo=4.0, max_rank=64):
        self.eb, self.p_min, self.prior, self.k = expert_bytes, p_min, prior, pseudo
        self.hit = np.zeros(max_rank)
        self.iss = np.zeros(max_rank)

    def budget(self, window_s, link_Bps):
        return max(0, int(np.floor(window_s * link_Bps / self.eb + 1e-9)))

    def estimate(self, n):
        n = min(n, len(self.hit))
        return (self.hit[:n] + self.k * self.prior) / (self.iss[:n] + self.k)

    def admit_n(self, ranked, slots):
        est = self.estimate(len(ranked))
        return [e for r, e in enumerate(ranked[:min(slots, len(est))]) if est[r] >= self.p_min]

    def admit(self, ranked, window_s, link_Bps):
        return self.admit_n(ranked, self.budget(window_s, link_Bps))

    def observe(self, ranked, routed):
        for r, e in enumerate(ranked[:len(self.hit)]):
            self.iss[r] += 1
            self.hit[r] += e in routed


def ranking(A, p, li):
    """Similarity-weighted trace frequency ranking of layer li+1 experts for token p (causal: tokens < p)."""
    nxt = li + 1
    cur = A[p, :li + 1].reshape(-1)
    sims = np.array([float(cur @ A[q, :li + 1].reshape(-1)
                           / (np.linalg.norm(cur) * np.linalg.norm(A[q, :li + 1].reshape(-1)) + 1e-12))
                     for q in range(p)])
    row = (sims[:, None] * A[:p, nxt]).sum(0) + 1e-6 * A[:p, nxt].sum(0)
    return [int(e) for e in np.argsort(-row, kind="stable") if row[e] > 0]


def stall(issued, truth, rho, disc):
    """Time after window end until all routed experts are present (units of one expert transfer)."""
    n = len(issued)
    hits = sum(1 for e in issued if e in truth)
    miss = len(truth) - hits
    if disc == "fifo":
        backlog = max(0.0, n - rho)                    # prefetches still queued / in flight at window end
        # hits that are still in the backlog also arrive late; demand starts after the whole backlog
        return backlog + miss
    # cancel: only prefetches started before window end survive; the in-flight one finishes
    started = min(n, int(np.ceil(rho))) if n > rho else n
    done = min(n, int(np.floor(rho)))
    inflight_rem = (np.ceil(rho) - rho) if started > done else 0.0
    kept = issued[:started]
    hits_kept = sum(1 for e in kept if e in truth)
    return inflight_rem + (len(truth) - hits_kept)


def run(A, S, layers, pos, rho, disc, policy, arg):
    st = wasted = hits_tot = issued_tot = 0.0
    n = 0
    adm = PrefetchAdmission(p_min=arg if policy == "cost_aware" else 0.0)
    for p in range(1, len(pos)):
        for li in range(len(layers) - 1):
            truth = S[(p, li + 1)]
            rk = ranking(A, p, li)
            if policy == "none":
                iss = []
            elif policy == "fixed":
                iss = rk[:arg]
            elif policy == "window":
                iss = rk[:int(np.floor(rho))]
            else:  # cost_aware: the unit itself (window budget in expert units = rho)
                iss = adm.admit_n(rk, int(np.floor(rho)))
            adm.observe(rk, truth)                         # causal per-rank hit estimate update
            if disc == "cancel" and len(iss) > rho:
                kept = iss[:int(np.ceil(rho))]
            else:
                kept = iss
            h = sum(1 for e in kept if e in truth)
            st += stall(iss, truth, rho, disc)
            wasted += len(kept) - h
            hits_tot += h
            issued_tot += len(kept)
            n += 1
    return dict(stall_units_per_layer=round(st / n, 3), hits_per_layer=round(hits_tot / n, 3),
                fetched_early_per_layer=round(issued_tot / n, 3),
                wasted_MB_per_layer=round(wasted / n * EXPERT_BYTES / 1e6, 1),
                precision=round(hits_tot / issued_tot, 4) if issued_tot else None, layers_evaluated=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="results/kimi_k31/gen_paris_q8pack.router.npz")
    ap.add_argument("--out", default="results/kimi_k31/prefetch_admission.json")
    a = ap.parse_args()
    A, S, layers, pos = load(a.routes)
    res = dict(label="ARCH trace model on REAL Kimi K3.1 routes (one prompt, 8 positions x 92 MoE layers); causal "
                     "predictor; time in units of one 17.5 MB expert transfer", routes=a.routes, cases=[])
    for disc in ("fifo", "cancel"):
        for rho in (2.0, 4.0, 8.0, 16.0):
            for pol, arg in (("none", 0), ("fixed", 16), ("fixed", 32), ("window", 0), ("cost_aware", 0.2),
                             ("cost_aware", 0.3), ("cost_aware", 0.4)):
                r = run(A, S, layers, pos, rho, disc, pol, arg)
                name = pol if pol in ("none", "window") else f"{pol}_{arg}"
                res["cases"].append(dict(queue=disc, rho=rho, policy=name, **r))
                print(disc, rho, name, r)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
