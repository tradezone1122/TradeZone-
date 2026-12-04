# VOID ZERO — change log, FINAL PRE-HARDWARE phase

Branch `claude/void-zero-memory-computing-qcfhzy`. Nothing was deleted: every failed / interrupted / OOM-killed run is
kept next to its re-run (`*_OOMKILLED*`, `*_INTERRUPTED*`, `regenerated_by_rerun/`). VZM / VZX formats unchanged;
VZX-H backward compatible; no NVIDIA / CUDA dependency added. Labels: CPU, ARCH-SIM, HDL-SIM, FORMAL, SYNTH-EST.

| Commit | Area | Change | Label |
|---|---|---|---|
| 97e84eb | RTL | MXFP4 in the QMV path (`vz_mx_lane`, tile OP_QMVX, epilogue mx mode, QMVD flags bit 1, engine param `QMX`; default 0 = unchanged) | HDL-SIM |
| b2d42a0 | tools | BF16 on the QMV path as four Q4G64 planes, no new RTL (`vz_a5.bf16_*`, `tests/test_rtl_qmv_bf16.py`) | HDL-SIM |
| faee83c | Kimi | capture of real layer 0-1 intermediates for HDL replay (`tools/vz_kimi_capture.py`) | CPU |
| d3016e4 | tests | isolated re-run 1 of `test_full_model_engine`: FAIL (OOM-kill, concurrent jobs) recorded, not hidden | CPU |
| b3623c4 | formal | QMV unit MXF 0 / 1, 6 configurations PROVEN; OOM-killed attempt kept | FORMAL |
| b793777, ad6b8e6 | tests | Kimi BLOCKED entry in `tools/run_tests.py` with the measured whole-model CPU times | CPU |
| e56e70e, 1214346 | laptop/SSD | Kimi streamer: external-SSD mirror (resume, free-space guard, size + hub SHA-256 check, local reads first, no re-download); 5 / 5 offline tests | CPU |
| e3e98c5 | Kimi HDL | real KDA core (conv, l2norm, gate, delta rule 96 heads, gated RMSNorm), SiTU, AttnRes, 2 real MXFP4 experts on engine2; every program bit-exact vs model. `asic/` templates | HDL-SIM |
| 3d8fc94 | tests | `test_full_model_engine` removes `/dev/shm` images left by killed runs (they held 8.6 GB of RAM) | — |
| 0c8d3a5 | docs | Kimi execution report, formal report §2.12, `tools/vz_master_progress.py` | — |
| (this commit) | FPGA | `@@QMX@@` generic in `fpga/vivado/build_engine2.tcl.template`; FPGA readiness §8; this change log | — |

Later commits of this phase (final regression, isolated re-runs, master progress, final report) are listed in
`VOID_ZERO_MASTER_PROGRESS.md` ("last commit") and in `git log`.
