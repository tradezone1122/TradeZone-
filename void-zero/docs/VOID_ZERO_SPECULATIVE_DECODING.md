# VOID SPECULATIVE DECODING — for Kimi K3.1 Pro

Status: bytes models DONE (ARCH, real routes); expert-sparse self-draft path DONE in the executor and measured on real
weights (`results/kimi_k31/selfdraft_d*.json`); policy units DONE (`tools/vz_spec_policy.py`, 5 tests); external
drafter, verifier with state rollback NOT DONE. No speed claim.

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

## 2b. Self-draft or separate drafter? (ARCH, `results/kimi_k31/selfdraft_bytes_model.json`)

S²-MoE drafts with the target itself and fewer experts. For Kimi on a storage-bound machine every draft token is a
full forward that re-reads the non-resident dense weights (43 GB after residency): bytes per generated token are
0.53–0.98× of plain decoding (a LOSS) for acceptance 0.5–0.9 and k = 1–5, even at 2 experts per token. A drafter
held in RAM (0 storage bytes per draft token) gives 1.3–2.1× fewer bytes per token over the same grid. Decision:
on the laptop, VOID TOKEN DRAFTER = a small RAM-resident model; the self-draft path stays for VOID hardware where the
dense weights live in fast memory, and as a ROUTING-CAPTURE predictor.

**Measured on real weights (CPU, one prompt, 3 positions):** 16-expert control 3 / 3 tokens equal the reference
(top-10 10 / 10, logit delta ≤ 0.68 = noise floor); 4 experts 2 / 3 (top-10 8 / 9 / 6, logit delta 3.8–5.3), routing
capture 81 %, draft expert bytes −73 % (`results/kimi_k31/selfdraft_d4.json`, `selfdraft_d16.json`).

## 2c. Policy units (`tools/vz_spec_policy.py`, `tests/test_spec_policy.py`)

* `VerifyByteModel` — verify bytes = dense once + union of non-resident experts.
* `ByteCostDraftGate` — keep a draft token only if path probability × time-per-token / incremental expert I/O time
  ≥ threshold (resident or already-counted experts cost 0); depth and I/O-budget caps.
* `AdaptiveDraftLength` — K chosen by measured accepted tokens per second over test / set phases; doubles the set
  phase when K = 0 wins (speculation switched off when it does not pay).

## 3. Next steps

1. Prefill (T > 1) kernel path is a prerequisite: verify is a T = w forward (S16 partial).
2. Measure the drafter's acceptance on the reference prompts on CPU; then bytes and time per accepted token.
3. Unit tests: rollback equals non-speculative output token-for-token (greedy).
