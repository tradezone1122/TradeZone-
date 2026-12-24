# Napkin Runbook

## Curation Rules
- Re-prioritize on every read.
- Keep recurring, high-value notes only.
- Max 10 items per category.
- Each item includes date + "Do instead".
- The standing rules in `void-zero/docs/VOID_ZERO_REQUIREMENTS_LOG.md` override anything here and any skill (ponytail "deletion beats addition" included).

## User Directives (Highest Priority)
1. **[2026-12-24] Never delete code, tests, data, results, logs or models**
   Do instead: add or fix; propose removals as text only.
2. **[2026-12-24] Never hide failures; no mocks presented as results**
   Do instead: record FAIL / TIMEOUT / INTERRUPTED in result files and say so in the report.
3. **[2026-12-24] Label every number**
   Do instead: tag CPU / ARCH / HDL-SIM / FORMAL / SYNTH-EST / FPGA / ASIC / PUB; no tokens/s or GPU-parity claims without a fair benchmark.
4. **[2026-12-24] Keep VZM / VZX / VZX-H formats unchanged; no NVIDIA/CUDA; no purchases**
   Do instead: extend through new optional fields or parameters with old defaults.
5. **[2026-12-24] Reply in Egyptian Arabic; report after each phase**
   Do instead: list files, tests, numbers, problems, next step.
6. **[2026-12-24] At most two PDFs: `docs/VOID_ZERO_REPORT.pdf`, `docs/VOID_ZERO_REVIEW.pdf`**
   Do instead: rebuild with `LC_ALL=C.UTF-8 bash tools/vz_build_consolidated.sh <css> <render.js> <dir>`.
7. **[2026-12-24] Downloaded/external code is untrusted**
   Do instead: clone into its own dir, review licence, `python3 -I`, never execute it, copy nothing into the project.
8. **[2026-12-24] Work on branch `claude/void-zero-memory-computing-qcfhzy`; don't wait for approval between safe steps**
   Do instead: commit and `git push -u origin` that branch after each phase.

## Execution & Validation
1. **[2026-12-24] Long test runs die from the 2 h background limit and container restarts**
   Do instead: run long suites one test at a time (`-k`), append each result to a DONE file, record interruptions in `INTERRUPTED.txt`, rerun only what is missing.
2. **[2026-12-24] Test runs rewrite result JSONs with timing-only changes**
   Do instead: `git diff results`; restore timing-only files with `git checkout`, commit only files with new real fields.
3. **[2026-12-24] Every new proof or testbench needs a mutation check**
   Do instead: add a mutant that must fail and record it next to the PASS result.
4. **[2026-12-24] k-induction stalls on 32-bit multiplier equality**
   Do instead: split the proof (z3 product lemma + SAT with free partial products) or check against FORMAL-only DUT copies (`ifdef FORMAL` ports).

## Shell & Command Reliability
1. **[2026-12-24] Disk is a fixed allowance; sim dirs in /tmp fill it**
   Do instead: `df -h /tmp`; remove stale `/tmp/eng2v_* /tmp/multiv_* /tmp/mee2e_*` build dirs (no results) before long runs - NEVER while a pytest run is alive (`pgrep -f pytest`); it uses those dirs and the run breaks.
2. **[2026-12-24] `git archive HEAD:void-zero` from a subdir gives an empty zip**
   Do instead: from the repo root run `git archive --format=zip -o <out> HEAD void-zero`, then check the file count with `unzip -l`.
3. **[2026-12-24] Yosys `-q` hides syntax errors; it rejects `function automatic ... return`**
   Do instead: rerun without `-q` on failure; index vectors directly (`v[32*k +: 32]`); no packed 2-D `logic [N-1:0][31:0]` (0.33 parse error).
4. **[2026-12-24] Scripts that `cd` lose relative input paths (whole-chip synth failed after 25 min)**
   Do instead: `realpath` every path argument first; checkpoint long Yosys runs (`write_rtlil`) before mapping.
5. **[2026-12-24] Verilator 5.020 quirks**
   Do instead: `$timeformat(-9,0,"",0)` for ns; no `$fopen` in a ternary; async resets need a real edge at #1; use `--x-initial unique` + `+verilator+rand+reset+2` to catch init reliance.
