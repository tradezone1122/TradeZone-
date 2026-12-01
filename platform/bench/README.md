# Coding-agent benchmark

12 real programming tasks with **hidden tests**: the agent never sees them; they are copied into the project only after it
says it is done. A task counts as passed only if every hidden test passes.

| category | tasks |
|---|---|
| bugfix | fix_pagination, fix_shared_state, money_rounding |
| feature | cli_top_words, lru_cache, log_summary |
| multi-file | coupons_multi_file |
| debugging | debug_traceback (fix the root cause from a traceback) |
| testing | write_tests (scored by mutation testing: your tests must catch 7 injected bugs) |
| security | sql_injection |
| performance | perf_duplicates (200,000 items in under 1.5 s) |
| concurrency | thread_safe_stats |

## Run

```bash
cd platform
python3 bench/bench.py --validate                      # proves each task is fair: checks fail on the start code, pass with the reference solution
export KIMI_API_KEY=...                                # key for the model in config/platform.json
UP_CONFIG=config/platform.json python3 bench/bench.py --model kimi/kimi-k3-pro --out bench/results/kimi
python3 bench/bench.py --tasks "fix_*,lru_cache" --repeat 3 --no-review   # subsets, repeats, ablations
```

Output: `report.md` (score per category and per task, failure details), `results.json`, and the final project of every
attempt under `projects/` so you can read what the agent did.

Compare models or settings by running the same tasks with different `--model`, `--effort`, `--no-verify`, `--no-review`,
and `--attempts 3` (three parallel attempts per task, the one that passes the project's checks is kept).
Use `--repeat 3` or more before drawing conclusions: one run of 12 tasks is noisy.

The agent runs in auto mode (no permission prompts) inside throwaway copies of the tasks and may run any shell command
there as your user. Run the benchmark on a machine or container you are comfortable with.
