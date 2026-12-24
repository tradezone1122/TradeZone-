# VOID ZERO — Remaining Blockers (2026-12-24)

| # | item | why blocked / open | needs |
|---|---|---|---|
| B-1 | model-level bit-exact check of quantised kernels | PyTorch emulation of the int8 activations leaves 1.8–4.5 % rel-L2 vs the engine, unexplained; op-level kernel tests pass | find the remaining arithmetic difference (head path, rounding, accumulation order); software, here |
| B-2 | Kimi K3.1 in the orchestrator | own executor; ≈ 1.56 TB weights, ≈ 68.9 GB read per token; PARTIALLY_SUPPORTED | an adapter of `vz_kimi_real` to the worker protocol (software) + the 5 TB SSD machine to measure |
| B-3 | more architectures (Llama 3 rope scaling, sliding window, soft-capping, Mixtral, DeepSeek, Mamba) | operators not implemented; reported UNSUPPORTED by name | engine operators + adapters (software) |
| B-4 | pre-quantised sources (GPTQ / AWQ / FP8) and GGUF | converter reads F32 / F16 / BF16 safetensors only | readers (software) |
| B-5 | local model used for project reasoning / planning | not wired | software |
| B-6 | memory / intelligence engine units in the general runtime | simulator / Kimi-only; gains not shown for dense models | measurement first, then integration |
| B-7 | application hosting platform ("like Shopify") | not started | design + software |
| B-8 | faster-than-GPU claim | no fair benchmark; no GPU here (and none bought) | a GPU run of the same harness, or the VOID processor |
| B-9 | real NVMe / 5 TB SSD streaming numbers | this host has a virtual (rotational) disk, 1.8 GB free | the target machine |
| B-10 | dedicated VOID processor | RTL, HDL simulation, formal only | FPGA board, then ASIC (physical hardware) |
| B-11 | full 53-suite regression after the L1 fix | long suites (up to 73 min each) not re-run; affected fast suites re-run | time on this or the target machine |
| B-12 | stray empty file `/netns_run.sh` created by a command typo | the safety check blocked my removal | the owner may delete it (empty, harmless) |
