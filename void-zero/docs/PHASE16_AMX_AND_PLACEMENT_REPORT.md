# PHASE 16 — AMX-INT8 kernel (MEASURED) and expert placement (SIMULATED)

Machine: KVM VM, 4 × Xeon @ 2.1 GHz with AVX-512 VNNI and **AMX-INT8** (kernel grants `ARCH_REQ_XCOMP_PERM`), 15 GB.
Raw data: `results/phase16/`.

## 1. Optional AMX-INT8 matmul path — COMPLETE (opt-in), commit `683318c`
**Design.** One `TDPBUSD` per (16 weight rows × 16 tokens × one 64-group) yields the **exact** integer dot product of
the group (unsigned 4/8-bit codes × int8 activations); the float epilogue adds `(float)dot × (s·sx)` group by group and
the zero-point term (vectorised over 16 tokens). Used for `T ≥ 16` only (prefill); decode (`T = 1`) is untouched.

**Why it is opt-in (`VZ_AMX=1`).** The reference kernel accumulates 16 lane partial sums in float before reducing them;
AMX reduces the whole group in integers first. Both are deterministic, but the rounding order differs, so the results
are **not bit-identical**. Exact Mode keeps the reference kernel (default; every earlier test unchanged).

**Kernel level (median of 7, same weights and inputs):**
| Matrix | T | reference ms | AMX ms | speed-up |
|---|---|---|---|---|
| blk.3.wq Q4 2048×2048 | 64 | 2.48–3.25 | 0.85–0.90 | ~3× |
| | 128 | 4.96–6.64 | 1.44–1.91 | ~3.4× |
| expert w_up Q4 1024×2048 | 128 | 2.63–3.04 | 0.90–1.53 | ~2–3× |
| lm_head Q8 50304×2048 | 128 | 134–141 | 23–32 | ~5× |

Accuracy vs a float64 evaluation of the same quantised arithmetic: AMX 3e-7…1.3e-6 of max|y|, reference 3e-7…9e-7.

**Model level (`tools/vz_phase16_amx_quality.py`, 1024 tokens, all-logits windows):**
| Model | ppl reference | ppl AMX | Δppl | logits rel. L2 (mean / max) | top-1 agreement | same greedy tokens (of 32) |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B | 19.830 | 19.788 | −0.21% | 1.8% / 7.8% | 97.7% | 31 |
| OLMo-1B q4mix | 19.743 | 19.755 | +0.07% | 1.6% / 5.8% | 100% | 31 |
| Qwen2.5-0.5B | 32.574 | 32.431 | −0.44% | 3.3% / 7.3% | 96.1% | 11 |

Per-matmul differences of ~1e-6 grow through the layers into percent-level logit differences: quality (perplexity) is
equivalent, individual tokens can diverge (Qwen after 11 greedy tokens).

**Speed (1 warm-up + 5 runs, `vz_repro.compare`):**
| Model | Engine | prefill tok/s off → on | verdict | decode tok/s off → on | verdict |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | vz_llm | 202 → 478 (+136%) | distinct | 48.9 → 47.0 | within noise |
| | VOID runtime | 229 → 481 (+110%) | distinct | 49.9 → 45.4 | within noise |
| OLMoE-1B-7B | vz_llm | 49.6 → 58.9 (+19%) | distinct | 23.3 → 25.0 | within noise |
| | VOID runtime | 55.1 → 81.3 (+48%) | distinct | 23.8 → 26.4 | within noise |

OLMoE gains less: its experts receive fewer than 16 tokens each in a 64-token prompt, so most expert matmuls stay on
the reference path.

Tests: `tests/test_amx.py` (3; SKIPPED on CPUs without AMX): accuracy bound, determinism across 1/2/4 threads, unused for
T < 16, off by default, and documented non-identity.

## 2. Expert placement — SIMULATED (`tools/void_sim/placement.py`)
OLMoE trace replayed with experts held by G tile groups (G = 1: every expert row-split over all tiles):
| Preset | G | decode ms/token | prefill ms/token | idle tile share | bank BW util |
|---|---|---|---|---|---|
| void_pim_128t | 16 (old default) | 0.653 | 0.185 | 66% | 27% |
| | 4 | 0.372 | 0.128 | 41% | 47% |
| | **1 (striped)** | **0.284** | **0.115** | **22%** | **62%** |
| fpga_hbm_32t | 4 (old default) | 3.709 | 1.729 | 40% | 42% |
| | **1 (striped)** | **2.776** | **1.513** | **19%** | **56%** |

**Simulated conclusion:** striping every expert over all tiles beats fixed expert groups (2.3× on the PIM point) because
only 8 of 64 experts are active per layer; the cost is one activation broadcast + result gather per expert, which the
model includes. Presets keep their old default for comparability; `expert_groups=1` is the recommended design choice in
`docs/PHASE11_ARCHITECTURE_SPEC.md` terms. Test: `test_striped_expert_placement_reduces_idle_tiles`.

## 3. Not done in this round
Better 4-bit quantisation (the remaining quality gap: OLMoE Q4G64 ppl 19.83 vs GGUF q4_0 19.14) — needs an
activation-aware re-quantisation of 7 B parameters (calibration statistics for every matrix input, including expert and
`wo` inputs the engine does not yet expose); planned, NOT IMPLEMENTED.

## 4. Tests
143 PASS, 0 FAIL, 0 SKIPPED (17 suites, `docs/TEST_RESULTS.md`); hardware acceptance tests still BLOCKED.
