# Regression 2026-12-10/11 (pre-hardware HEAD, CPU + HDL-SIM)

- 23 suites listed in the run script; all 23 passed (rc=0), 0 failures.
- `test_full_model_engine` was run as its 4 tests separately (qwen2.5-0.5b, fast_build, olmoe-1b-7b, olmo-1b), all passed.
- Interruptions (no result, not failures) are listed in `INTERRUPTED.txt`: two background time limits and three container restarts; each affected suite/test was rerun to completion.
- Result JSON files whose only change was wall-clock timing were restored to the committed version; files with new fields (EP counters) from passing runs were committed.
- Labels: all numbers here are CPU / HDL-SIM. No FPGA or ASIC results.
