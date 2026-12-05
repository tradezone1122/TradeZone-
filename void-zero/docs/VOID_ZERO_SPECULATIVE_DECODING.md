# VOID SPECULATIVE DECODING — for Kimi K3.1 Pro

Status: bytes model DONE (ARCH, real routes); drafter, verifier, scheduler NOT DONE. No speed claim.

## 1. Why it matters for VOID (ARCH from real routes)

Verifying w tokens reads the **union** of their experts once. Measured union per MoE layer: 16.0 / 27.4 / 38.1 /
47.8 / 59.1 / 69.0 experts for w = 1..6. Bytes per accepted token: 51.1 GB at acceptance length (AL) 2 (1.64× fewer
than 83.9 GB), 33.4 GB at AL 4.6 (2.5×); with residency 30.1 GB. At AL ≈ 1 it is a loss (0.5–0.8×). Acceptance alone
is therefore NOT a speed proof: the final number must include draft cost, verify cost, memory and expert bytes.

## 2. Design (ideas from Specter / MoE-Infinity / DSpark, re-derived; see the analysis doc)

1. Drafter: (a) the published DSpark preview drafter for Kimi (5 dense layers, 7 tokens / forward; its config read as
   data, weights loaded with VOID's own loader — no remote code), or (b) a self-draft that reuses Kimi's resident
   dense weights and runs experts from the RAM-resident subset only.
2. Draft-route prefetch: the experts the draft tokens route to (per layer) are the verify prefetch list — admitted by
   the cost-aware controller (memory doc §3).
3. Verifier: one Kimi pass over w tokens (prefill-style T = w); roll back on rejection: MLA cache crop; KDA recurrent
   state needs a snapshot per draft position or a re-run from the last accepted position (434 MB per snapshot).
4. Adaptive draft length: choose w by measured time per accepted token (not by acceptance); stop drafting when
   predicted union bytes exceed the expected saved bytes (byte-cost-aware stop rule).

## 3. Next steps

1. Prefill (T > 1) kernel path is a prerequisite: verify is a T = w forward (S16 partial).
2. Measure the drafter's acceptance on the reference prompts on CPU; then bytes and time per accepted token.
3. Unit tests: rollback equals non-speculative output token-for-token (greedy).
