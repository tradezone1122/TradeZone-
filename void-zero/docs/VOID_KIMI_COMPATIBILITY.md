# VOID ↔ Kimi K3.1 Pro Compatibility (summary for the VOID AI track)

Full detail stays in `docs/REPORT_KIMI_COMPATIBILITY.md`, `docs/VOID_ZERO_KIMI_K3_1_EXECUTION_REPORT.md`,
`docs/KIMI_SPEED_BOTTLENECKS.md` and `docs/VOID_ZERO_RUNTIME_ARCHITECTURE.md`. This page only states the status.

| Item | Status | Label |
|---|---|---|
| Model architecture (KDA linear attention, MLA, sigmoid routing, shared experts, attention residuals) | IMPLEMENTED in the VOID CPU executor on real weights | CPU |
| Weight loading (streamed from the checkpoint, untrusted files, remote tokenizer code never run) | TESTED | CPU |
| Tensor formats: BF16, MXFP4 pack, VOID low-bit pack | TESTED | CPU |
| MoE routing and expert distribution over engines | TESTED on real routes (HDL layer ops, multi-engine dispatch) | HDL-SIM |
| Memory residency (24 GB budget planner) | TESTED, exact bytes | CPU / ARCH |
| Inference correctness, single token | matches the reference | CPU |
| **Multi-token execution correctness** | **NOT exact yet**: 2nd token, layer-1 MoE output differs by 1.9e-3, flips 2 experts in layer 3; cause open | CPU |
| Whole model in HDL | infeasible here (≈ 10^10 cycles per token) | — |
| Speed | decoding took 14–16 min/token with network streaming in this container; ≈ 68.9 GB per token after R1 | CPU |
| Kimi on physical VOID hardware | **BLOCKED** (no hardware). Not claimed. | — |

Next Kimi step for the AI track: fix the multi-token difference (needed for any speculative / batched use), then decide
whether Kimi is worth running as the reasoning base at all on the target machine — at SSD speed it is not
interactive (`VOID_HARDWARE_INDEPENDENCE.md` §4C); a 7–14 B coder model is the practical H0 base.
