# VOID ZERO PROCESSOR — Hardware verification plan

## 1. Levels
| Level | Method | Coverage today | Next |
|---|---|---|---|
| unit (engine units) | self-checking testbenches vs Python device models; random + exhaustive | existing: 26 `tests/test_rtl_*.py` suites | keep in regression |
| unit (formal) | SymbiYosys / Yosys k-induction, BMC | existing: 22 `.ys` scripts (sequencer, DMA, lanes, VPU control, mesh, VC router, MX lane, host bridge, ECC) | add `vz_irq_ctrl`, `vz_sysctl`, SoC bus, `vz_soc_axil_m` |
| CPU | lock step vs ISA model, random programs, compiled C, mutation check | **new**: `tests/test_hw_core.py` | RISC-V architectural compliance tests (riscv-arch-test, licence review), formal ISA check |
| SoC integration | firmware-driven end-to-end jobs vs device model | **new**: `tests/test_hw_soc.py` (job bit-exact, interrupts, throttle, trip, ECC 1-bit / 2-bit, bad image) | 3×3 mesh; full-model token through firmware; random job generator |
| clock / reset | gated-clock handshake rule, reset sequence | tested under throttling (bit-exact) | CDC lint when real asynchronous domains exist (PLL, DRAM, PCIe) |
| gate level | post-synthesis simulation with the PDK cell models | — | after the step 3 flow |
| timing / power | STA, IR drop, power analysis | — | step 3 |
| FPGA | the same tests driven from the board | — | step 2 |
| silicon bring-up | JTAG, boot ROM, MBIST, scan, engine vectors, thermal sensor calibration | — | step 4 |
| system | the VOID platform on the processor: model import → prepare → run; project tasks | software tests exist on CPU (`results/platform/`) | on FPGA, then on VZP-2 |

## 2. Pass rules
* Bit-exact against the device model / reference for every compute result. No tolerance is added to make a test
  pass.
* Every fault path has a test that triggers it: thermal trip, ECC, bad image, bus error, RX overflow (existing
  bridge test).
* A failing test is recorded with its output; it is not removed or skipped.

## 3. Results recorded this phase
* `results/core_lockstep.json`
* `results/soc_sim.json`
* `results/synth_sky130.txt`
