# S5 — Kimi K3.1 Pro adapter (metadata level)

**Status: adapter PARTIAL. The model was NOT converted, NOT loaded and NOT run.**
The checkpoint is 1.56 TB (96 shards). This environment has 252 GB of disk, 15 GB of RAM and no approval to buy storage, so it cannot hold the model (blocker B3).
Only the following were downloaded, all via HTTP range reads: the config, the index, the modelling code, the tokenizer config, the headers of 4 shards, and a 64-row slice of one expert.

## What `tools/vz_kimi.py` does
| Part | Function | Validation |
|---|---|---|
| Config parser | `KimiConfig` | 93 layers = 69 KDA + 24 MLA (+DSA). The config's layer lists are **1-based**; checked against where `kv_b_proj` actually sits in the index (0-based 3, 7, …, 91, 92). |
| Tensor mapping | `tensor_plan`, `plan_names` | Covers the **real** index exactly: 497 172 text tensors, 0 missing, 0 unexpected. |
| Checkpoint metadata | `check_header` | dtype + shape of 10 835 tensors across 4 real shard headers: 0 mismatches. |
| 896 experts / 16 active / 2 shared | plan + `memory` | Shapes w1/w3 [3072, 3584], w2 [3584, 3072] (MXFP4). The shared experts are fused at 6144. |
| Sigmoid routing + bias | VZX `SROUTE` (S4) | Router F32 [896] bias; renormalise; scale. |
| MXFP4 compressed-tensors | `repack_mxfp4` → `VZ_DT_MXFP4` | Matches an independent packer bit-for-bit. A real slice decodes plausibly (std 0.024, every block uses the top codes). |
| Linear attention (KDA) | VZX `LATT` mode 1 | Core recurrence only. conv1d, the KDA gate, L2 norm and the output gate are **MISSING**. |
| MLA + latent KV | VZX `MLA` | 2304 B per token per layer (F32) instead of 122 880 B. |
| DSA | VZX `SATT` | **MISSING** over the MLA latent cache (SATT works over a plain K/V cache). |
| VOID LANG / VZX program | `program_plan` | Marks each op AVAILABLE / MISSING (see the report). |

## Unknowns (not hidden)
- **`situ` activation:** its definition is in Moonshot's modelling code, which is not available. Tests use SiLU and label it as a stand-in.
- **MXFP4 nibble order:** low nibble = even element, taken from the compressed-tensors convention. Statistics cannot prove it, because swapping the order produces the same distribution.
- **`attn_res_proj` / `attn_res_norm`:** semantics not reviewed.
- **RoPE scaling (YaRN?):** not reviewed.

## Memory (from `results/s5/kimi_adapter_report.json`)
- Checkpoint: 1 560 GB (2.78 T params; 1 446 GB of that is MXFP4 experts).
- Routed-expert bytes read per token: 25.8 GB (MXFP4).
- Fixed KDA state: 0.43 GB. Cache plus state: 0.74 GB at 4k context, 9.3 GB at 128k, 71 GB at 1M.
- **Required files:** all 96 shards plus the tokenizer.
- **Required hardware:** ≥1.6 TB of storage (the 5 TB SSD, B6), and an expert-streaming path at a bandwidth that sets the speed.

## Tests — `tests/test_kimi_adapter.py` (9/9 PASS)
- Config.
- 1-based layer lists.
- Full index coverage.
- Real headers.
- Memory arithmetic.
- MISSING ops flagged.
- MXFP4 repack vs the independent packer.
- Real slice.
- **A Kimi-shaped MoE block through VZX v2** (sigmoid routing + bias, latent down + norm, 8 MXFP4 experts, latent up, fused shared experts) vs float64 numpy: rtol 2e-3.
  - This proves the dataflow. It does **not** prove Kimi's exact FFN, because SiLU stands in for `situ`.

## Not supported (to run the real model)
- conv1d.
- The KDA gate.
- The q/k L2 norm.
- The output gates.
- DSA over the latent cache.
- `situ`.
- attn-res.
- A full program.
- Converting 1.5 TB on a machine with the storage for it.
