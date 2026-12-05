# Final regression 2026-12-05 — notes

* Started at commit 3d8fc94 (2026-12-04 23:54 UTC), run alone (only light doc work and one Yosys job in parallel).
* **60 suites: 368 PASS, 0 FAIL, 2 SKIPPED.**
* The 2 skips (`test_kimi_real`) are the opt-in network tests (`VZ_KIMI_NET=1`): they stream real Kimi K3.1 weights from
  huggingface.co. Not set in the regression; the same weights ran in the recorded whole-model CPU run (`results/kimi_k31/`).
* No OOM / ENOSPC failure in this run. The earlier failure of `test_full_model_engine` (OOM-kill, R-1 and isolated
  re-run 1) passed 4 / 4 here (8,966 s) after the `/dev/shm` leak fix (3d8fc94).
* Result files the suites rewrote (timings only; tokens / bit-exact flags unchanged) are kept in
  `regenerated_by_regression/`; the committed originals were restored.
* Commits after 3d8fc94 change docs, the Vivado template, ASIC scripts and the hub-mirror doc only; the affected suites
  (`test_fpga_flow`, `test_kimi_hub_cache`) and `fpga/check_templates.py` were re-run at the final HEAD: 8 / 8 OK, no
  missing placeholders.
* BLOCKED (hardware-only, listed in `test_results.json`): real 5 TB SSD, FPGA board, NVIDIA GPU, VOID vs NVIDIA,
  energy counters, RTL on an FPGA, Kimi local checkpoint copy.
