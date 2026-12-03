# VOID ZERO — NVIDIA Blackwell Reference Analysis

Sources (provided by the user, read in full for this analysis):
- *NVIDIA Blackwell Architecture Technical Brief* V1.1 (24 pp., © 2024 NVIDIA) — "Brief".
- *NVIDIA RTX PRO 6000 Blackwell Workstation Edition Datasheet* (3 pp., Mar 2025) — "Datasheet".

Purpose: engineering comparison and a list of ideas for VOID ZERO. **Nothing from NVIDIA is copied into VOID, and VOID
does not depend on CUDA or NVIDIA in any way.** All NVIDIA figures below are NVIDIA's own published numbers (many are
marked "preliminary" or "with sparsity" in the sources); none were measured here. VOID numbers are labelled with how
they were obtained (MEASURED-CPU, HDL-SIM, SYNTH-EST); VOID has **no** silicon or FPGA measurement, so no
performance-per-chip comparison is possible.

## 1. What the documents say (only what is in them)

| Topic | Published statement | Source |
|---|---|---|
| Die / package | 208 B transistors, two reticle-limit dies joined by a 10 TB/s chip-to-chip link (NV-HBI) into one coherent GPU; TSMC 4NP | Brief p. 6–7 |
| Transformer Engine (2nd gen) | new precisions incl. community micro-scaling formats; "micro-tensor scaling"; FP4 doubles throughput and halves weight bytes vs FP8 | Brief p. 7 |
| Precisions (GB200, per superchip = 2 GPUs) | FP4 20/40 PF, FP8/FP6 10/20 PF, INT8 10/20 POPS, FP16/BF16 5/10 PF, TF32 2.5/5 PF, FP32 180 TF, FP64 90 TF (dense/sparse) | Brief Table 1 |
| Per GPU (HGX B200) | FP4 18 PF, FP8/FP6/INT8 9 P, FP16/BF16 4.5 PF, FP32 80 TF; 192 GB HBM3e, up to 8 TB/s; NVLink 1.8 TB/s; PCIe Gen6 256 GB/s; ≤ 1000 W ("all with sparsity except FP64") | Brief Table 3 |
| Memory (GB200) | HBM3e, up to 384 GB, up to 16 TB/s per superchip; Grace LPDDR5X up to 480 GB at 512 GB/s | Brief Table 1 |
| NVLink 5 | 18 links × 50 GB/s/direction = 1.8 TB/s per GPU; NVLink Switch: 72-GPU domain, 130 TB/s; up to 576 GPUs; SHARP in-network reduction with FP8 | Brief p. 8 |
| Decompression Engine | up to 800 GB/s; LZ4, Snappy, Deflate | Brief p. 9 |
| RAS Engine | dedicated reliability / availability / serviceability engine; in-system self-test ("100%"); telemetry-based predictive fault management; diagnostics to localise faults | Brief p. 6, 10 |
| Confidential computing | TEE extended to the GPU, TEE-I/O, inline protection over NVLink | Brief p. 7–8 |
| Parallelism for MoE inference | data / tensor / pipeline / **expert** parallelism; expert parallelism needs all-to-all over the GPU interconnect; in-flight batching and chunked prefill trade TTFT against tokens/s | Brief App. A |
| RTX PRO 6000 (workstation) | 24,064 CUDA cores, 5th-gen Tensor Cores with FP4, 4000 "AI TOPS" (FP4, sparse), 125 TFLOPS FP32, 96 GB GDDR7 **with ECC**, 512-bit, 1,792 GB/s, PCIe 5.0 ×16, MIG up to 4 × 24 GB, 600 W | Datasheet p. 3 |

## 2. Comparison table (engineering, not performance)

| Area | Blackwell (published) | VOID ZERO today (evidence) | Gap / idea for VOID |
|---|---|---|---|
| Compute architecture | many SMs + Tensor Cores, two dies, coherent | sequencer `vz_engine2` driving VPU / QMV / attention / MoE / DMA (HDL-SIM); 4×4 mesh of tiles (HDL-SIM, formal) | multi-tile execution of one model is not wired (only one engine in the OLMoE run) |
| Matrix engine | Tensor Cores, FP4…FP64 | QMV unit: Q4G64 / Q8 int8 MAC lanes, fp32 epilogue (HDL-SIM bit-exact, lane products formally proved) | narrow-format paths beyond Q4/Q8 (FP8, MXFP4) not in the MAC datapath (A7) |
| Vector engine | CUDA cores | SIMD VPU, 16 fp32 lanes, microcoded exp / rsqrt / recip (HDL-SIM bit-exact; control formally proved) | single-cycle fp ops (frequency risk); pipelined multiplier exists, not wired (A1) |
| Attention | via Tensor Cores + libraries | descriptor attention engine, GQA, KV stride, online softmax (HDL-SIM, n = 1024 bit-exact) | K/V must be resident in local memory (A2) |
| Precision | FP4 / FP6 / FP8 / BF16 / FP16 / TF32 / FP32 / FP64, micro-scaling | CPU runtime: F32, Q8, Q4, Q4-AW, MXFP4 (`VZ_DT_MXFP4`); RTL decoder BF16 / E4M3 / E5M2 / MXFP4 exhaustively verified | FP6, FP16 not implemented; decoder not wired (A7) |
| Memory bandwidth | 8 TB/s HBM3e per GPU; 1.8 TB/s GDDR7 (RTX PRO 6000) | no physical memory; QMV port 32 B/beat, 0.49 beats/cycle in the OLMoE layer (HDL-SIM); CPU runtime measured on the VM's DRAM / SSD | bandwidth is THE bottleneck (97.7 % of layer cycles are weight streaming): wider / more outstanding requests (A4) |
| DMA / data movement | async copy engines, TMA (not described in the Brief) | AXI DMA (formal), multi-outstanding DMA (formal, not wired), QMV weight streaming | wire `vz_dma_mo`, double buffering (A4) |
| Compression | 800 GB/s decompression (LZ4 / Snappy / Deflate) for analytics | weights are *quantised* (Q4 / MXFP4) — a fixed-rate compression decoded in the datapath; no entropy decompressor | entropy decoding would add variable latency to a fixed-rate stream; evaluate before building |
| Interconnect | NVLink 5, NVLink Switch, SHARP | mesh NoC with XY routing (formal), VC router (simulation), HTTP cluster in software | in-network reduction is an idea for multi-tile combine; VC router not wired (A6) |
| Scheduling | in-flight batching, chunked prefill (software) | runtime batching (S1), expert prefetch (VPF), expert-parallel simulator (S2) | — |
| MoE | expert parallelism + all-to-all | `vz_moe` routing / combine (HDL-SIM, Kimi size 896/16 bit-exact), sequential top-k (74,703 cycles) | parallel top-k (A3) |
| Reliability | RAS engine, in-system self-test, ECC GDDR7 | every unit halts with an error code (formally proved for the sequencer); loader fuzzing; checksums for resident weights | no ECC / parity on RTL memories, no BIST, no telemetry engine (A8 / reliability) |
| Isolation | MIG, confidential computing | — | not in scope; noted |
| Software stack | CUDA, CUDA-X, TensorRT-LLM | VOID LANG → voidc → IR → VZX → runtime (C), VZX → VZX-H | the VZX-H path from the compiler to the engine is the integration target |

## 3. Ideas taken (as independent designs) and their status
1. **Micro-scaling (MXFP4: E2M1 elements, one E8M0 scale per 32)** — an open community format (OCP MX spec), not
   NVIDIA-specific. VOID already has it in the CPU runtime and an RTL decoder; the MAC integration is the next step.
   Because every E2M1 value × 2 is an integer in [−12, 12], an MXFP4 block can feed VOID's **existing int8 MAC**
   with a power-of-two scale — no new multiplier type is needed.
2. **Expert parallelism / all-to-all** — already modelled in software (S2); the mesh is the hardware substrate.
3. **Dedicated reliability machinery** — VOID's answer is narrower and provable: error codes that halt, sticky,
   formally proven not to be dropped; next steps are parity on memories and a self-test mode (documented in
   VOID_ZERO_HARDWARE_READINESS.md).
4. **Chunked prefill / in-flight batching** — runtime scheduling ideas, already partly in the runtime (S1).

## 4. What must not be claimed
- No VOID-vs-Blackwell performance, energy or cost ratio: VOID has no hardware.
- NVIDIA's numbers above are vendor claims (some "projected", "preliminary", "with sparsity"); they are quoted, not
  verified.
