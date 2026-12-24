# hardware/void_zero_processor — VOID ZERO PROCESSOR

The physical processor design for VOID ZERO: a small, socketed compute module carrying a VOID ZERO SoC (control CPU +
VOID AI engines + interconnect + memory controller) and its DRAM, on a mini-ITX motherboard.

**Status in one line:** the SoC v0 (new control CPU + the existing engines) runs in HDL simulation with real
firmware. The package, board, fabrication path and costs are designed on paper. **Nothing has been manufactured,
and nothing here is a silicon performance claim.**

| Read first | |
|---|---|
| `00_AUDIT_AND_GAPS.md` | what existed, what was missing, what this phase added |
| `PROCESSOR_MASTER_ARCHITECTURE.md` | the architecture and every component's state |
| `COMPONENT_REUSE_TABLE.md` | which existing parts are reused |
| `QMV_MEMORY_AREA_STUDY.md` | QMV area split, SRAM version, VZP-1 10 mm² budget (IHP 130 nm) |

| Documents (directive §11) | |
|---|---|
| 1 `PROCESSOR_MASTER_ARCHITECTURE.md` | 8 `RTL_IMPLEMENTATION_PLAN.md` |
| 2 `PHYSICAL_PACKAGE_DESIGN.md` | 9 `FABRICATION_TECHNOLOGY_COMPARISON.md` |
| 3 `MOTHERBOARD_ARCHITECTURE.md` | 10 `BILL_OF_MATERIALS.md` |
| 4 `CPU_ARCHITECTURE.md` | 11 `COST_ESTIMATION.md` |
| 5 `AI_PROCESSING_ENGINE.md` | 12 `DEVELOPMENT_ROADMAP.md` |
| 6 `MEMORY_AND_INTERCONNECT.md` | 13 `HARDWARE_VERIFICATION_PLAN.md` |
| 7 `POWER_AND_THERMAL_DESIGN.md` | |

Drawings (editable SVG, regenerate with `python3 tools/make_diagrams.py`):

| Drawing | Shows |
|---|---|
| `diagrams/processor_block_diagram.svg` | the processor's blocks |
| `diagrams/motherboard_block_diagram.svg` | the motherboard's blocks |
| `diagrams/package_exterior.svg` | top, side and bottom views with dimensions |
| `diagrams/die_floorplan.svg` | how the components sit inside the die |
| `diagrams/unit_scaling.svg` | logical units vs physical engines |

Run the tests (Verilator, clang with the RISC-V target, ld.lld, llvm-objcopy):
```
python3 -m pytest -q tests/test_hw_core.py tests/test_hw_soc.py      # from void-zero/
tools/synth_sky130.sh <sky130_fd_sc_hd__tt_025C_1v80.lib> <out>        # SYNTH-EST (liberty file not included)
```
