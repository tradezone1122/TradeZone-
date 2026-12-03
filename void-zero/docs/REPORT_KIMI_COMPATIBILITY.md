# VOID ZERO — Kimi K3.1 Pro Compatibility Report

**Bottom line: the Kimi model has NOT been converted, loaded or run.** The checkpoint is 1.56 TB; this machine has
252 GB of disk and no approval to buy storage (blocker B3 / B6). What exists is (a) a metadata-level adapter validated
against the **real** config, index and shard headers, (b) every Kimi-specific operation as a C kernel checked against
independent float64 formulations, with definitions taken from a pinned public source, and (c) a complete
Kimi-**structured** program running end to end on a **tiny random-weight** model. None of this is a claim that Kimi
runs. Details: `docs/S5_KIMI_ADAPTER.md`.

Definition source for every op: vLLM commit `9ec9eff2113e0abaf37fa2a5f8df1223d4e3114f` (files fetched at that commit).

## 1. Operation matrix

| Kimi component | VOID implementation | Status | Check |
|---|---|---|---|
| Config: 93 layers = 69 KDA + 24 MLA/DSA, 1-based layer lists | `tools/vz_kimi.py KimiConfig` | DONE (metadata) | layer positions checked against where `kv_b_proj` sits in the real index |
| Tensor mapping | `tensor_plan` | DONE (metadata) | 497,172 tensors of the real index: 0 missing, 0 unexpected |
| Shard headers | `check_header` | DONE (metadata) | 10,835 tensors in 4 real shard headers: 0 dtype/shape mismatches |
| MXFP4 experts (compressed-tensors) | `repack_mxfp4` → `VZ_DT_MXFP4`; RTL decoder `rtl/vz_fmt_dec.sv` | DONE; nibble order **ASSUMED** (compressed-tensors convention; statistics cannot decide it) | bit-exact vs an independent packer; RTL exhaustive (4,096 code×scale pairs) |
| KDA recurrence (gated delta rule) | VZX `LATT` mode 1 | AVAILABLE (VZX opcode) | float64 reference (S4) |
| KDA causal depthwise conv k=4 + SiLU | `vz_k_conv` | KERNEL (C, not a VZX opcode yet) | rel < 1e-5; incremental == prefill bit-exact |
| KDA gate (bounded `lb·sigmoid(exp(A)·(…+dt_bias))`, lb −5; softplus form) | `vz_k_gate` | KERNEL | both forms rel < 1e-5 |
| q/k L2 norm, sigmoid-gated o_norm | `vz_k_l2norm`, `vz_k_rmsnorm_gated` | KERNEL | rel < 1e-5 |
| MLA with latent KV (NoPE: `mla_use_nope = true`) | VZX `MLA` | AVAILABLE | 2,304 B / token / layer (F32) vs 122,880 B uncompressed |
| DSA indexer (LayerNorm key, relu scores, weights × dI^-½ × HI^-½, top-2048) | `vz_dsa_select`, `vz_k_layernorm` | KERNEL | selections identical to float64 in the program |
| Sparse MLA over the latent cache | `vz_mla_sparse` | KERNEL | == dense MLA bit-exact when all positions selected; rel < 1e-5 sparse |
| `situ` activation (β 4, linear β 25) | `vz_k_situ_mul` | KERNEL — **RESOLVED** from the source (was unknown) | rel < 1e-5 |
| Attention Residual (block every 12 layers, softmax over block summaries + prefix, final AttnRes) | `vz_k_attn_res` | KERNEL — **RESOLVED** from the source | rel < 1e-5 |
| Sigmoid routing + bias, renorm, 896 experts / 16 active, 2 shared (fused) | VZX `SROUTE` + shared experts; RTL `vz_moe` | AVAILABLE; RTL routing at Kimi size (896 / 16) bit-exact in HDL-SIM (74,703 cycles) | float64 + HDL-SIM |
| RoPE scaling (YaRN?) for non-MLA paths | — | **NOT REVIEWED** | — |
| Tokenizer | config downloaded | NOT INTEGRATED in the runtime | — |

## 2. Complete Kimi-structured program (`tools/vz_kimi_prog.py`, `results/kimi/kimi_program.json`)
7 layers (KDA ×4, DSA ×3), AttnRes block size 3, dense SiTU layer 0, latent MoE (sigmoid + bias, 8 experts top-3,
2 shared), final AttnRes, lm_head; d = 64; **random weights**.

| Check | Result |
|---|---|
| logits vs independent float64 reference | rel **5.3e-6** |
| DSA selections | identical |
| sparse selection actually exercised (top-k < positions) | yes |
| MoE routing | identical |
| decode after prefill vs full prefill | rel **6.5e-6** |
| argmax | identical |

This shows the operations and their order compose correctly. It is not Kimi: no checkpoint, random weights, tiny sizes.

## 3. Hardware (RTL) coverage of Kimi
- Routing at Kimi dimensions: HDL-SIM bit-exact (H5).
- MXFP4 / FP8 / BF16 decode: RTL, exhaustive (`tests/test_rtl_fmt.py`).
- QMV with streamed weights, attention, RMSNorm, MoE sequencing: the A5 engine runs a full **OLMoE** layer in HDL-SIM
  (REPORT_RTL_INTEGRATION.md). **KDA, MLA, DSA and AttnRes have no RTL** (NOT IMPLEMENTED); on the VZX-H engine they
  would have to be composed from VPUD commands, which has not been written.

## 4. To actually run Kimi (all BLOCKED here)
1. ≥ 1.6 TB storage and a host to convert 96 shards (B3 / B6).
2. Promote the KERNEL ops to VZX opcodes (interpreter + VOID LANG) — design work, NOT DONE.
3. Confirm the MXFP4 nibble order and RoPE scaling against a reference run of the real model.
4. End-to-end test against a reference implementation on real tokens — only then may "Kimi runs" be claimed.
