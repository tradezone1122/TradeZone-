# VZP-1 FPGA validation guide

Status: the FPGA build is **IMPLEMENTED** and **SIMULATED** (`tests/test_hw_vzp1_soc.py::test_fpga_prototype_top`).
It has **not been FPGA TESTED**: no FPGA board or vendor tools were available, and no purchase was made. Every result
below that is not marked FPGA comes from simulation.

## 1. What can be validated on an FPGA

| Mode | What runs in the FPGA | What it proves | What it does not prove |
|---|---|---|---|
| **A. Prototype** (`fpga/vzp1_fpga_top.sv`) | the whole VZP-1 chip core (`rtl/vzp1_top.sv`, unchanged) + the link endpoint + companion RAM | RTL function at real clock rates: boot, firmware, engine, interrupts, JTAG, UART, MBIST logic, link protocol across two real unrelated clocks | the IHP pads, board traces, SRAM macro timing, the 130 nm timing |
| **B. Companion** (`rtl/vzp1_link_fpga.sv` + board memory) | only the FPGA side of the link, next to a fabricated VZP-1 | the real chip-to-FPGA interface | needs silicon, which is not ordered |

Mode A is the only one possible before fabrication.

## 2. Files

| File | Purpose |
|---|---|
| `fpga/vzp1_fpga_top.sv` | vendor-neutral top: chip core + endpoint + inferred RAM (2^16 words = 256 KiB, `$readmemh(MEM_HEX)`), LEDs |
| `fpga/vzp1_fpga_sram.sv` | synthesisable stand-ins for the `RM_IHPSG13_1P_*` macros (same pins, bit mask honoured) |
| `fpga/tb_vzp1_fpga.sv` | simulation of the FPGA build (25 MHz core, 33 MHz link) |
| `tools/vzp1_srcs.py` | the source list (`--synth` leaves out the simulation-only macro models) |
| `tools/vzp1_sim.py` | `build_firmware()` makes the boot ROM and the firmware; `fpga_image()` + `write_hex()` make the companion memory image |

## 3. Preparing a build

1. Build the firmware and memory image. Run this from `void-zero/`, with the job described as in
   `tests/test_hw_vzp1_soc.py`:

   ```python
   import sys; sys.path.insert(0, "tools"); import vzp1_sim as S
   rom_hex, rom, app = S.build_firmware("build")          # build/rom.hex = vzp1_rom.hex for the FPGA
   mem = S.fpga_image(app, prog, data, 0, 16, 80, ext_bytes)
   S.write_hex("build/vzp1_fpga_mem.hex", mem)
   ```

2. Copy `build/rom.hex` to `vzp1_rom.hex` in the synthesis directory (the ROM reads that name under `SYNTHESIS`).

3. Sources: everything from `python3 tools/vzp1_srcs.py --synth`, then `rtl/vzp1_link_fpga.sv`,
   `fpga/vzp1_fpga_sram.sv` and `fpga/vzp1_fpga_top.sv`. Define `SYNTHESIS`.

4. Board file (user-provided):
   - pins;
   - `clk` from an oscillator, ≤ 25 MHz to start;
   - `lk_clk` from a second oscillator or PLL output. It may be the same net as `clk`; the CDC FIFOs work either way;
   - reset button → `rst_btn_n`;
   - UART to USB-serial at 115200 Bd: the ROM sets the divider from `DBG_SCRATCH`, default 8, which is for simulation
     only. For a real board, set the divider through JTAG (`DBG_SCRATCH = f_clk / 115200 − 1`) before releasing the
     CPU, or change the default in `fw/vzp1/rom.c`;
   - JTAG header (`tck tms tdi trst_n tdo`);
   - 8 LEDs and `link_err`.

5. Clock constraints: `clk`, `lk_clk` and `tck` are asynchronous groups (as in `physical/vzp1.sdc`).

## 4. Expected result (from the simulation of this build)

| Observation | Expected |
|---|---|
| `led[0]` | 1 (job finished) |
| `led[1]` | 1 (end code 0) |
| `led[7:2]` | 0 |
| `link_err` | 0 |
| Companion RAM at `RES_OFF` | 80 engine-memory words, then the 8-word status block |
| Companion RAM at `EXT_OFF + DMA result offset` | the 32 DMA-written words |
| UART | `VZP1 ROM rc=00000001 boot 0000015a` then `APP st=00000002 irq=00000001` |

Read the companion RAM back through the vendor's memory-content tool or JTAG-to-AXI. Compare it with
`tools/vz_a5.py seq2_exec`, exactly as the test does.

## 5. Test vectors

`tests/test_hw_vzp1_soc.py` generates the vectors deterministically (seed 11): Q4G64 32 × 128 weights, x, the VZX-H
program (DMAD, QMVD, VPU SILU, DMAD, END) and the expected outputs from the bit-exact model. The same script can
write them to files for the board.

## 6. What remains before an FPGA result can be claimed

- Choose a board and run vendor synthesis, place and route, and timing. Not done: no tools here.
- The FPGA SRAM stand-ins may map to distributed RAM. Check resource use in the vendor report.
- On the board, run the image above and record LEDs, UART and the RAM dump. Only then does this item become
  **FPGA TESTED**.
