# VOID ZERO — Kimi K3.1 Pro acceleration architecture (software path today, hardware path planned)

Labels: CPU / ARCH / HDL-SIM / PUB as defined in the master progress file. Status per block: DONE / PARTIAL / NOT DONE.

## 1. Decode data path (per token, per layer)

```
          dense weights (attn, shared expert, router, latent)        routed experts (16 of 896, MXFP4)
 SSD/net ──► PackStore (Q8G64/Q4G64, SHA-checked) ──► residency (pinned in RAM)       │
                    │  hub.bg prefetch of layer l+1 (overlaps layer l compute)        │
                    ▼                                                                 ▼
 attn-res ─► KDA (69 layers) / MLA+DSA (24) ─► attn-res ─► router ──► S19: expert fetch issued at once,
                                                                     own pool, in chunks
                                                  latent proj + shared expert run meanwhile
                                                  experts computed chunk by chunk as they land (zero-copy MXFP4)
```

| block | status | evidence |
|---|---|---|
| Streamed loader, whole model on CPU, same tokens as BF16 | DONE (CPU) | `results/kimi_k31/gen_paris_q8pack.json` |
| Dense Q8G64 + outlier split (PackStore on disk) | DONE (CPU, layer 0 on disk here) | `pack_store_check.json` |
| Dense residency planner (RAM budget) | DONE, bit-identical | `resident_check.json` |
| Zero-copy MXFP4 expert tensors | DONE, bit-identical | `tests/test_kimi_real.py` |
| Next-layer dense prefetch (hub.bg) | DONE | `vz_kimi_real.py forward` |
| S19 non-blocking chunked expert fetch | DONE in code, bit-identical; gain measured in `async_expert_check.json` | §3 |
| Multi-token verify + drafter (DSpark-style) | NOT DONE — bytes model only (ARCH 1.64–2.5×) | `specverify_bytes_model.json` |
| Byte-cost-aware verify scheduler | NOT DONE (proposed) | research §3.1 |
| Demand-first idle-bandwidth prefetch | NOT DONE | research §3.3 |
| Expert packs + O_DIRECT reads | NOT DONE | research §3.6 |
| Per-tensor Q4/Q8 by sensitivity | NOT DONE | research §3.11 |
| Prefill (T > 1) kernel path | PARTIAL | S16 |
| Long context > 2048 (DSA) | NOT DONE on Kimi | S9 / A6 |

## 2. Hardware mapping (planned; HDL-SIM where noted)

| function | VOID unit | status |
|---|---|---|
| MXFP4 / Q4 / Q8 matvec | QMV (VZX-H v2) | HDL-SIM + formal (not OUTS 8) |
| Expert fetch overlap | multi-outstanding DMA (vz_dma_mo) in engine2 | HDL-SIM |
| Routing top-k | parallel top-k in vz_moe | HDL-SIM |
| Expert parallelism | multi-engine VC mesh, multicast | HDL-SIM + mesh deadlock check |
| KDA / SiTU / MLA / DSA ops | engine ops (Kimi program) | HDL-SIM for single layers; whole model NOT DONE |
| Weights near compute (the GPU-parity requirement) | HBM / large SRAM per engine | NOT DONE — needs FPGA board then ASIC |

## 3. S19 (this phase)

`KimiReal.ffn`: after routing, the expert names are split in chunks (default 4 experts) and each chunk is submitted to
a dedicated 2-thread pool (`self.xbg`), separate from the dense prefetch thread (`hub.bg`). The compute thread then runs
the MoE latent projection and the shared expert, and consumes chunks in the original expert order, so the floating-point
accumulation order is unchanged → output bit-identical. `async_experts=False` restores the blocking path (used as A in
the check). Measured result: see `results/kimi_k31/async_expert_check.json` and `docs/KIMI_SPEED_BOTTLENECKS.md` §7.

## 4. Risks

* Overlap only hides latency; it does not reduce bytes. On a storage-bound laptop the bytes/token lever (multi-token
  verify, residency, Q4) matters more.
* Two fetch streams share one device; on an SSD with low queue depth the overlap gain may be smaller than over the
  network here — must be measured on the laptop.
