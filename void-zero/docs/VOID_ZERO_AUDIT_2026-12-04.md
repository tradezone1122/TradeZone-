# VOID ZERO — Audit of the actual repository (2026-12-04)

Checked in the repository itself, not taken from earlier reports. Labels as everywhere: CPU / ARCH-SIM / HDL-SIM /
FORMAL / SYNTH-EST / FPGA / ASIC.

## 1. Version
| Item | Found |
|---|---|
| Branch | `claude/void-zero-memory-computing-qcfhzy` |
| Commit named in the PDF report | `23fe2e1` — present; the branch head is newer: `1456902` (adds the report itself and refreshed result metadata only) |
| Working tree | clean |
| New input files in this environment | none arrived with this request (the PDF, ZIP and reference files are those already processed); the patent file US 2023/0118662 A1 is still **not available** |

## 2. Results that were still running when the PDF report was written
| Item | PDF said | Verified now |
|---|---|---|
| Full regression (`tools/run_tests.py`) | 203 PASS in 32 suites so far | **44 suites: 307 PASS, 0 FAIL, 0 SKIPPED** (`results/final_regression/TEST_RESULTS.md`); 7 hardware / external acceptance tests listed BLOCKED (not counted as PASS) |
| VC router formal, full parameters (FW 12, DA 2) | TIMEOUT at 30 min | unchanged: **TIMEOUT** (counts as not proven) |
| VC router formal, reduced (FW 10, DA 1, V 2, router (1,1) of 3×3) | running | **PROVEN** in 3,432 s (`results/a_items/formal/formal_mesh_router_vc_x1_y1.txt`) — only the centre position, reduced FIFO depth |
| MX lane formal | PROVEN 64/64 | confirmed (`formal_mx_lane.txt`) |
| Engine2 / DMA / VPU control formal | PROVEN | confirmed |
| H9 formal | 135 PROVEN | confirmed: 135 PROVEN files + 1 historical file recording the failure found before a fix |

## 3. Claims in the PDF report checked against the code
| Claim | Check | Result |
|---|---|---|
| E2E path VOID LANG → engine (one OLMoE layer) | `tests/test_e2e_hw_path.py` passes in the regression (`test_e2e_hw_path` suite) | confirmed |
| A3 selection 959 cycles / total 3,867 | `results/a_items/topk_results.json` | confirmed |
| A4 3,842 vs 14,848 cycles | `results/a5/rtl_a5_results.json` | confirmed |
| A6 isolation 480/480 | `results/a_items/mesh_vc_results.json` | confirmed |
| QMV 97.7 % of layer cycles | `results/a5/olmoe_layer.json` (2,403,248 / 2,459,398) | confirmed |
| "Full model on the engine" | — | **not true yet**: only one decoder layer has been translated; no embedding, LM head, or multi-layer program runs on the engine |

## 4. Gaps found for running a full model on the engine (Qwen2.5-0.5B, the smallest model in the project)
The compiled full program (`lang/qwen2.void`) has 460 VZX instructions: EMB 1, NORM 49, QMV 169, BIAS 72, ROPE 48,
KVW 24, ATT 24, MAP 72, END 1. Against `tools/vz_vzx2h2.py` and `rtl/vz_engine2.sv`:
1. **EMB** not supported — the engine has no gather from external memory by a data-dependent row.
2. **BIAS** not supported by the translator (trivial: vector add).
3. **Address window:** NORM weights (49 × 896) + biases + registers + descriptors exceed the 64 K-word window of the
   16-bit v1 opcodes; the LM-head output (151,936 words) must live above 64 K.
4. **Program size:** ~1,600 engine instructions per position > 512 (IAW = 9).
5. **External image:** ≈ 0.3 GB Q4 + the embedding; disk free ≈ 4 GB → Qwen fits; OLMoE (4 GB Q4) does not fit
   on this disk as a second copy (constraint of this machine, recorded).

## 5. Classification at the start of this phase
| Item | State |
|---|---|
| A1 pipelined fp in VPU | not started (unit exists, not wired) |
| A2 K/V streaming | not started |
| A3 | partial (selection met, total not) |
| A4 | partial (integrated, 15.7 B/cycle < 32) |
| A5 | done |
| A6 | partial (mesh + tests done; router formal only reduced / one position; not connected to engines) |
| A7 | partial; acceptance-gate conflict awaiting decision D2 |
| A8 | blocked (B7); documentation can be extended |
| Full model on engine | not started (gaps §4) |
| Multi-tile / multi-engine | not started |
| FPGA / ASIC | blocked (B1, B2, B7) |
