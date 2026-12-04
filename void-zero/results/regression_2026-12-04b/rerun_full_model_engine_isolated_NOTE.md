# test_full_model_engine — "isolated" re-run 1 (2026-12-04 21:37 .. 23:00): FAIL, kernel OOM-kill (not isolated in practice)

* Result: `rerun_full_model_engine_isolated.{json,md}` — FAIL "suite crashed" after 4906 s.
* Cause (kernel log): `Memory cgroup out of memory: Killed process 4078 (python3) anon-rss 5.0 GB, shmem 0.74 GB` at
  48556 s uptime, together with a yosys process. During this run other jobs shared the 16 GB machine (the real Kimi
  capture of layers 0-1, peak RSS 5.3 GB; the Kimi HDL layer replay; the BF16 QMV RTL test; formal proofs). The run was
  therefore NOT isolated; this is a scheduling error of the operator, not a code failure — and it is not counted as a pass.
* The suite passed 4 / 4 in the full regression of the same day (`results/regression_2026-12-04b/`).
* Files the run rewrote before it was killed (`results/full_model/olmo_1b_engine.json`) were copied to
  `regenerated_by_rerun/isolated_run_1/` and the committed originals restored.
* The RTL changed after the run started (MXFP4, commit 97e84eb; default build parameters, QMX = 0); the next re-run
  must be done with NOTHING else running.

## Found afterwards: leaked /dev/shm images (fixed)
`/dev/shm` (RAM-backed tmpfs) still held 2 x 4.31 GB of engine images (`vz_fullm_22345_*`, `vz_fullm_4078_*`) from the two
OOM-killed runs of this suite: a SIGKILL skips `addCleanup`. 8.6 GB of the 16 GB were therefore unavailable to every later
job, which contributed to the later OOM kills. Both owning processes were verified dead and the files removed;
`tests/test_full_model_engine.py` now removes images of dead processes before it writes its own (`_remove_stale_images`).
