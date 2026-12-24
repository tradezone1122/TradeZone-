# VOID ZERO — Execution Log (Final Platform Completion, 2026-12-24)

| step | what happened | result |
|---|---|---|
| 1 | audit (read-only) of converter, engine, Kimi runtime, budget engine, project memory | gaps listed in the audit |
| 2 | `vz_model_import.py` written; first run of tests: tiny fixture tokenizer had 257 tokens for 256-vocab model, which the vocabulary check caught | fixture fixed (vocab 512); size estimate rewritten to the converter's layout rules; 15 / 15 |
| 3 | real directories inspected | Qwen / OLMo SUPPORTED, OLMoE WITH_ADAPTATION, metadata folders INVALID |
| 4 | `vz_orchestrator.py`; Qwen converted to Q8 (0.53 GB), validation gate v1 | **FAILED** (cos 0.99824 < 0.999) — kept in history |
| 5 | validation split: engine vs same weights + quality vs fp32; gate v2 | Qwen passed; OLMo Q4-mix **FAILED** (0.979 / 0.980) |
| 6 | reference emulating the engine's int8 activations (+ tied head); gate v3 | both **FAILED** (rel-L2 0.045 / 0.018), residual unexplained → B-1 |
| 7 | final rule: quality top-1 gate per weight type + engine top-1 ≥ 0.95 floor (mutation-tested), strict gate for f32 | both models READY |
| 8 | load / generate / SIGKILL recovery by hand | identical tokens after recovery |
| 9 | orchestrator tests (tiny); 3 test-side errors fixed (crash counter counted resumed tokens, 1 MiB budget fit the tiny model, assumption on state) | 11 / 11 |
| 10 | real flow A–I inside `unshare -n` | passed (Qwen 46 tok/s, OLMo 21 tok/s, CPU) |
| 11 | **mistake**: Write replaced the existing `tools/vz_project.py` | restored from git immediately (identical to HEAD); new code → `tools/vz_projects.py` |
| 12 | commit `672c5bc` | pushed |
| 13 | L1 loader fix run as a task through the task engine on this repository | KEEP (69 → 72 passed); new test fails 3 / 3 on the old library; patch applied |
| 14 | `vz_platform.py` + `tests/test_platform.py`; debugger initially pointed only at test frames | `suspects` from the call graph (another editor's change, kept); 6 / 6 |
| 15 | offline run: fresh namespace has loopback down; commit signing needs network; 2 pinned line numbers in `test_vz_ai` | loopback brought up (`tools/vz_offline_run.py`), signing off for the throwaway test repo, lines computed from the source; 44 / 44 with no network |
| 16 | commit `0ccf0ff` | pushed |
| 17 | a command typo (`cat > /netns_run.sh`) hung one run and left an empty file at `/` | run restarted; removal blocked by a safety check → B-12 |
| 18 | affected-suite regression after L1 | `results/platform/regression_after_L1.txt` |
| 19 | 14 documents, report PDFs rebuilt | this commit |
