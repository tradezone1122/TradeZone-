# VOID ZERO — Architecture Master

VOID ZERO is an independent AI inference compute architecture: its own language, compiler, IR, instruction sets,
binary formats, runtime, and an RTL engine (sequencer, vector unit, quantised matrix-vector unit, attention, MoE
routing, DMA, network-on-chip). It needs **no CUDA, no NVIDIA software and no GPU**; NVIDIA documents were used for
comparison only (`docs/VOID_ZERO_BLACKWELL_ARCHITECTURE_ANALYSIS.md`), CUDA samples for ideas only, with no code copied
(`docs/VOID_ZERO_CUDA_RESEARCH.md`).

Evidence labels used everywhere: **CPU** (measured), **ARCH-SIM**, **HDL-SIM** (cycles, no frequency), **FORMAL**
(PROVEN / FAILED), **SYNTH-EST** (no timing), **FPGA** and **ASIC** (never run — blocked). Detailed status per layer:
`docs/VOID_ZERO_INTEGRATION_STATUS.md`. Hardware: `docs/VOID_ZERO_HARDWARE_READINESS.md`. Open work:
`docs/VOID_ZERO_REMAINING_WORK.md`. Tests: `docs/VOID_ZERO_FINAL_REGRESSION.md`.

## 1. Stack

```
 software (CPU, measured)                             hardware (RTL; HDL-SIM / FORMAL / SYNTH-EST)
 ─────────────────────────                            ─────────────────────────────────────────────
 VOID LANG  lang/*.void                               rtl/vz_engine2.sv  — VZX-H v2 sequencer (512 × 128-bit program)
   │ tools/voidc: lexer, parser                         ├─ vz_vpu_simd   16 fp32 lanes, banked data memory, microcode
   ▼                                                    │                (exp, rsqrt, recip), NORM / MAP / MV / RoPE
 IR  (SSA + dispatch regions; passes: fusion, DCE,      ├─ vz_qmv_unit   Q4G64 / Q8 weights streamed over AXI4 256-bit,
      placement, exactness, liveness)                   │                int8 bit-plane MAC lanes + fp32 epilogue
   │ codegen                                            ├─ vz_attn2      ATTD: QKᵀ, online softmax, P·V, GQA, KV stride
   ▼                                                    ├─ vz_moe        ROUTE (softmax / sigmoid+bias, streaming top-k),
 VZX  (binary, unchanged format)                        │                COMB (weighted combine)
   ├─► C runtime src/vz_rt.c (CPU / NDP device /       └─ vz_dma_mo     AXI4 DMA, 4 outstanding bursts, 4 KB rule
   │   MOCK FPGA backend), storage streaming,          NoC: vz_noc_ring, vz_mesh (XY), vz_mesh_vc (2 VCs, new)
   │   paged KV, prefetch                              Formats: vz_fmt_dec (BF16 / FP8 / MXFP4 → fp32),
   └─► tools/vz_vzx2h2.py  VZX → VZX-H v2  (new) ─────►        vz_mx_lane (MXFP4 × int8, new)
 VZM  weights (unchanged format): F32, Q8, Q4G64, Q4-AW, MXFP4
```

The arrow from `vz_vzx2h2` to the engine is the integration closed in this session: a VOID LANG program is compiled
and translated into an engine program automatically, and runs one OLMoE layer in HDL-SIM bit-exact against the
device model and within 1.6e-7 (relative) of the CPU runtime (`tests/test_e2e_hw_path.py`).

## 2. Design principles
1. **Memory first.** Decode is bound by weight bytes. Weights are quantised (Q4G64, MXFP4) and streamed from external
   memory into the matrix unit; activations are re-used across rows; experts are fetched only when routed.
2. **Exactness is checked, not assumed.** Every RTL unit has a bit-exact Python model (`tools/vz_a5.py`, `vz_hdl.py`,
   `vz_vpu.py`); fp32 results that differ from the CPU are explained by operation order and bounded.
3. **Errors halt.** Each unit reports geometry / alignment / AXI / range errors as codes; the sequencer halt is
   formally proved for any unit behaviour.
4. **No vendor dependency.** Plain SystemVerilog, open tools (Icarus, Verilator, Yosys); AXI4 at the boundary.

## 3. Comparison with NVIDIA Blackwell (engineering, not performance)

Facts about Blackwell / RTX PRO 6000 are only those printed in the two supplied documents (page references in
`docs/VOID_ZERO_BLACKWELL_ARCHITECTURE_ANALYSIS.md`). VOID figures are HDL-SIM cycles or SYNTH-EST counts — **no
throughput comparison is possible or claimed**: VOID has no silicon and no measured frequency.

| Area | Blackwell (published) | VOID ZERO (evidence) | Gap |
|---|---|---|---|
| Compute | many SMs + Tensor Cores; two dies, 10 TB/s die link | one engine2 tile: sequencer + VPU + QMV + attention + MoE + DMA (HDL-SIM) | multi-tile execution not wired (R7) |
| Matrix | Tensor Cores, FP4 … FP64 | QMV: int8 × Q4/Q8 bit-plane lanes, fp32 epilogue (HDL-SIM bit-exact; lane products FORMAL) | throughput limited by the weight port (§4) |
| Vector | CUDA cores | SIMD VPU, 16 fp32 lanes (HDL-SIM; control FORMAL) | single-cycle fp ops, pipelined units not wired (A1) |
| Attention | Tensor Cores + libraries | ATTD engine, online softmax, GQA (HDL-SIM, n = 1024 bit-exact) | K/V must be local (A2) |
| Precision | FP4 / FP6 / FP8 / BF16 / FP16 / TF32 / FP32 / FP64, micro-tensor scaling | CPU: F32, Q8, Q4, Q4-AW, MXFP4; RTL: Q4 / Q8 MAC, BF16 / FP8 / MXFP4 decoder (exhaustive), MXFP4 integer lane (new) | MXFP4 not in the QMV epilogue (A7, decision D2); no FP6 / FP16 |
| Memory bandwidth | HBM3e up to 8 TB/s per GPU; GDDR7 1,792 GB/s (RTX PRO 6000) | no physical memory; QMV port 32 B/beat at 0.49 beats/cycle (HDL-SIM) | double buffering + second tile port (R2); a real memory controller (B1) |
| DMA | copy engines (not detailed in the Brief) | `vz_dma_mo` in engine2: 4 outstanding, 3.9× faster than one-outstanding bound at 100-cycle latency (HDL-SIM; FORMAL) | 32-bit local port (A4) |
| Interconnect | NVLink 5 (1.8 TB/s per GPU), NVLink Switch, SHARP | mesh NoC with XY routing (FORMAL), 2-VC mesh with class isolation (HDL-SIM, router FORMAL) | not connected to engines; no in-network reduction |
| Scheduling | in-flight batching, chunked prefill | runtime batching, expert prefetch, expert-parallel simulator (CPU / ARCH-SIM) | engine executes one instruction at a time |
| MoE | expert parallelism + all-to-all | ROUTE with streaming top-k (Kimi size: selection 959 cycles; total 3,867), expert regions + COMB in the E2E path | sigmoid/bias scoring in the VPU dominates ROUTE (R3) |
| Reliability | RAS engine, self-test, ECC GDDR7 | error codes in every unit, sequencer halt FORMAL, loader fuzzing | no ECC / parity / BIST in RTL (A8, R10) |
| Software stack | CUDA, CUDA-X, TensorRT-LLM | VOID LANG → voidc → IR → VZX → C runtime; VZX → VZX-H v2 → engine (new) | engine path covers one decoder layer (R6) |

## 4. Where the cycles go (HDL-SIM, OLMoE layer, position 2)
| Part | Cycles | Share |
|---|---|---|
| QMV (Q4 weight streaming + MAC) | 2,403,248 | 97.7 % |
| VPU (norms, RoPE, MAP, router MV) | 55,199 | 2.2 % |
| attention (ATTD, 16 heads, n = 3) | 3,200 | 0.1 % |
| total | 2,459,398 | |

(`results/a5/olmoe_layer.json`, hand-written program; the generated E2E program spends 2,394,800 QMV cycles out of
2,452,255 — activation re-use is detected by the translator.) The architecture's bottleneck is therefore the weight
path, which is where R2 points.

## 5. What is not claimed
No FPGA or ASIC result, clock frequency, power, tokens/s on VOID hardware, comparison of speed with any GPU, Kimi
execution (the checkpoint is not here), or patent clearance (the patent file was not supplied).
