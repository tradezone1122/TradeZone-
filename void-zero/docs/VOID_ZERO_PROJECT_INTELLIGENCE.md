# VOID ZERO — Project Intelligence  (`tools/vz_ai.py` + `tools/vz_projects.py`)

| component | status | evidence |
|---|---|---|
| analyzer / code intelligence (files, symbols, refs, calls; Python, C, SystemVerilog, JS, Markdown) | DONE | C defs vs gcc+nm: 271 TP, 0 FP, 16 macro-generated FN; Python 510 / 510 (`results/vz_ai/`) |
| project memory (SQLite, incremental by SHA-1, stored in VZ_HOME, not in the project) | DONE | this repo: 1795 files indexed in 1.7 s, re-index 0.2 s |
| knowledge map (languages, build systems, tests, entry points, most-depended-on files, git state) | DONE | this repo: most depended on `tools/vz_lib.py` (75 files), `tools/vz_import.py` (39) |
| test selection (reverse dependency closure; C changes → ctypes bindings → tests) | DONE | `src/vz_llm.c` → 60 test files; `tools/vz_ai.py` → `tests/test_vz_ai.py` |
| task orchestrator + development engine (plan → worktree → baseline → edits → build → tests → verdict → patch) | DONE | below |
| testing engine (pytest / unittest summary parsing) | DONE | counts + failing ids |
| debugging engine (traceback frames → enclosing symbols; changed functions reached by failing tests) | DONE | rollback case names `mean` |
| continuity (tasks, notes, verified facts per project; same directory → same project) | DONE | `resume()` |
| reasoning by a local language model over the project | NOT DONE | the models run, but are not wired into planning |

## Test L on the real repository (CPU MEASURED)
Task `20261224-145021-8f95` on this repository: "L1: loader read errors must be reported".
- 7 exact edits in `src/vz_llm.c` (RAM read, `load_region` + 4 callers, `read_small`, embedding error paths) and
  1 new test file.
- Auto-selection named 60 test files. 5 were run; the full regression stays a separate step.
- Baseline 69 passed → after 72 passed, 0 new failures, build 4.7 s: verdict **KEEP**.
- The new test fails 3 / 3 on the old library and passes on the new one. Applied with `git apply`.

Small test project (`tests/test_platform.py`): fix `median` → KEEP (3 → 4 passed, user tree untouched until
`apply_patch`); wrong `mean` → ROLLBACK, 2 new failures, suspect `mean`, patch cannot be applied.
