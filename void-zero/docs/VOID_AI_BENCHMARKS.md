# VOID AI — Benchmarks (measured only)

All numbers below are **CPU** (this container, 4 vCPU, 15 GB RAM), produced by `tests/test_vz_ai.py` and
`results/vz_ai/*.json`. Nothing is estimated in this table; the estimates live in the plan documents, labelled ARCH.

## Accuracy (against independent ground truth)

| Check | Ground truth | Result | File |
|---|---|---|---|
| Repository scan | `git ls-files` | 1,788 / 1,788 identical | test_scan_matches_git |
| C function definitions, `src/*.c` (+ included repo headers) | gcc -O0 + nm symbol table | precision 1.000, recall 0.944 (271 / 287; all 16 misses are `##` macro-generated) | accuracy_c_functions.json |
| Python top-level functions / classes, `tools/*.py` | stdlib `pyclbr` | 510 / 510 (7 files pyclbr itself cannot read: skipped, listed) | accuracy_python_defs.json |
| Call sites of `read_full` in `src/vz_llm.c` | plain text search | identical (8 sites) | test_known_relationships |
| Mutation check (5 deliberate bugs in the analyzer) | the test suite must fail | 5 / 5 caught | mutation.json |

## Speed and size

| Repository | Files | Parsed | Symbols | File edges | Full index | Re-index (no change) | DB |
|---|---:|---:|---:|---:|---:|---:|---:|
| void-zero | 1,788 | 463 | 2,459 | 568 | 1.45 s | 0.21 s | 4.0 MB |
| claude-mem (TS) | 5,087 | 4,396 | 31,679 | 2,862 | 7.20 s | 0.15 s | 15.2 MB |
| ponytail (JS) | 234 | 134 | 572 | 122 | 0.71 s | 0.02 s | 0.3 MB |
| founder-skill (Py) | 30 | 24 | 93 | 5 | 0.05 s | 0.004 s | 0.2 MB |

Peak memory of the three external runs in one process: 44.9 MB RSS. External repositories were read as data only
(never executed, `python3 -I`).

## Not measured yet

Retrieval quality (no retrieval yet), code-generation correctness, model latency for project questions, training.
"Analyse a large project in milliseconds" is a goal: today a 5,000-file project takes 7.2 s for a full index and
0.15 s to confirm nothing changed.
