# VOID ZERO — Kimi K3.1 Pro benchmark (before / after, same protocol)

Protocol: `docs/VOID_ZERO_GPU_COMPARISON.md` §2. All rows below: CPU, this 4-core container, real weights streamed over
the network, first 4 layers (0 = KDA + dense MLP, 1–2 = KDA + MoE, 3 = MLA/DSA + MoE), reference prompt
(`results/kimi_k31/gen_paris.json`), greedy, teacher-forced decode. Not laptop numbers; not GPU-comparable.

| step | change | quality | decode wall (4 layers) | decode expert wait | evidence |
|---|---|---|---|---|---|
| B1 | dense Q8G64 + outlier split | same tokens; max abs logit delta 0.243 | — | — | `gen_paris_q8pack.json` |
| B3 | zero-copy MXFP4 | bit-identical | −9.5 s / token (whole model, ARCH from profile) | — | `profile_ops.json` |
| R1 | residency (1.5 GiB on 4 layers) | bit-identical | 45.4 → 26.4 s (2 decode tokens) | — | `resident_check.json` |
| S19 | non-blocking expert fetch | bit-identical | 36.5 → 34.5 s (mean of 2) | 12.9 → 10.5 s | `async_expert_check.json` |
| S19b | arrival-order compute | bit-identical (unit + real) | no measurable gain over S19 (network noise larger) | — | `async_expert_check_s19b.json` |
| S26 | I/O scheduler: coalesced sequential reads + demand-first priority (S15 harness, 2 rounds, one process per config and round) | bit-identical | TPOT 42.73 → 38.46 s (−10.0 %); prefill −16.7 % | 22.86 → 4.45 s | `results/bench/kimi_bench_io_ab.json` |
| S25 | + cost-aware admission (own-router predictor) on top of S26 | bit-identical | TPOT 38.33 s (−10.3 % vs S19; no gain over S26 beyond noise); bytes +0.15 % | 4.77 s | same |

S15 harness I/O A/B: peak RAM 6.5 → 9.4 GB with the I/O scheduler (larger coalesced reads in flight) — a cost to watch
on the 24 GB laptop. Full table: `results/bench/kimi_bench_io_ab.md`.

Missing for the full benchmark (S15): TTFT / tok/s on the whole model with all levers on, RAM / CPU / SSD
bandwidth columns, perplexity text, laptop run, GPU row measured under the same protocol.
