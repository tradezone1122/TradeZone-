# VZP-1 ↔ FPGA companion memory link — protocol and electrical interface

Status: **IMPLEMENTED, SIMULATED, partly FORMALLY PROVEN** (CDC FIFO). It has **not been tested on an FPGA** and is
**not fabricated**. RTL: `rtl/vzp1_link.sv` (chip side) and `rtl/vzp1_link_fpga.sv` (FPGA endpoint). Reference model:
`tools/vzp1_link_model.py`. Tests: `tests/test_hw_vzp1_link.py`, `tests/test_hw_vzp1_soc.py`.

## 1. Purpose

VZP-1 has no DRAM controller. The model weights, the data images and the firmware image are in a memory behind an
FPGA on the board. All engine weight reads (QMV, 256-bit beats), all engine DMA (32-bit, read and write) and the CPU's
external window (`0x2000_0000`, 256 MiB) share one byte-wide link to that FPGA, clocked by `lk_clk` from the FPGA.

## 2. Pins (22 signals, plus power)

| Pin | Dir (chip) | Width | Function |
|---|---|---|---|
| `lk_clk` | in | 1 | link clock, driven by the FPGA. It is unrelated to the core clock. Every link pin is registered on its rising edge. |
| `lk_rst_o` | out | 1 | link reset to the FPGA endpoint, active high, asserted during recovery |
| `lk_tx_d` | out | 8 | request bytes, chip → FPGA |
| `lk_tx_v` | out | 1 | `lk_tx_d` holds a byte this cycle |
| `lk_tx_rdy` | in | 1 | the FPGA can take bytes |
| `lk_rx_d` | in | 8 | response bytes, FPGA → chip |
| `lk_rx_v` | in | 1 | `lk_rx_d` holds a byte this cycle |
| `lk_rx_rdy` | out | 1 | the chip can take bytes |

**Flow control.** A byte moves in every `lk_clk` cycle in which the sender's valid is high. A sender may send while
it sees the receiver's ready high. Because ready is registered on both sides, the receiver must still accept **4 more
bytes** after it drops ready (skid margin).

- Chip side: `lk_rx_rdy = (free RX FIFO entries ≥ 6)`, with a 16-entry FIFO.
- FPGA endpoint: `lk_tx_rdy = (free ≥ 7)`, with a 16-entry FIFO.

**Electrical (planned, not characterised).**

- IHP SG13G2 IO cells (`sg13g2_io.lef`, 80 × 180 µm each), 3.3 V IO supply, 1.2 V core.
- Inputs use `sg13g2_IOPadIn`; outputs use `sg13g2_IOPadOut4mA`.
- `lk_clk` target ≤ 50 MHz with board traces under ~10 cm. Raw rate is 1 byte per `lk_clk` per direction (50 MB/s at
  50 MHz). This rate is ARCH, not measured.
- Pad timing has not been analysed. IO-ring STA is an open item (`VZP1_AREA_AND_TIMING_REPORT.md`).
- The FPGA should sample on the rising `lk_clk` edge and launch on the same edge. It needs an input delay constraint,
  derived when the board is designed.

## 3. Packets (all multi-byte fields little-endian; CRC-8 poly 0x07, init 0, over every byte before the CRC)

**Request (chip → FPGA):**

| Byte | Content |
|---|---|
| 0 | `{cmd[3:0], seq[3:0]}`: cmd 1 = read, 2 = write |
| 1–2 | number of words − 1 (16 bits) |
| 3–6 | byte address (32 bits, word aligned) |
| 7… | write data (writes only), 4 bytes per word |
| last | CRC-8 |

**Response (FPGA → chip):**

| Byte | Content |
|---|---|
| 0 | `{type[3:0], seq[3:0]}`: type 8 = read data, 9 = write ack, 0xE = error |
| 1 | status: 0 ok, 1 bad request CRC, 2 address out of range or misaligned, 3 bad command |
| 2… | read data (type 8 only) |
| last | CRC-8 |

Up to 4 requests may be outstanding (`OUTS`). Responses come back in order, and sequence numbers are checked.

## 4. Error handling (each class has a test in `tests/test_hw_vzp1_link.py`)

| Fault | Chip behaviour |
|---|---|
| FPGA status ≠ 0 or bad response CRC | That transaction completes with SLVERR: AXI `rresp` / `bresp` = 2, CPU bus error. The error is counted and the link keeps running. |
| Wrong sequence number or response type, RX overflow | Link enters ERROR, cause 2 or 3, `irq`. |
| No byte moved for TIMEOUT core cycles while work is pending | Link enters ERROR, cause 1. |
| In ERROR | Every pending and new transaction completes at once with SLVERR. Reads return zero data and the full beat count; writes consume their data. No master waits forever. |
| Recovery | Software writes `CTRL.RESET`. Once nothing is outstanding, `lk_rst_o` is held for ≥ 32 core cycles and ≥ 16 `lk_clk` cycles, both FIFOs are reset and sequence numbers restart. If `lk_clk` is dead, recovery gives up after TIMEOUT cycles and sets `STATUS.rfail`. |

**Known limitation.** The FPGA endpoint writes write data to memory as it arrives. A write request with a bad CRC
may therefore have already changed memory before it is reported as an error. Software must treat a failed write as
"memory content undefined" and repeat it.

## 5. Registers (`0x4000_5000`)

| Offset | Register | Access | Content |
|---|---|---|---|
| 0x00 | ID | RO | `0x565A4C4B` ("VZLK") |
| 0x04 | CTRL | W | bit 0 RESET (start recovery) |
| 0x08 | STATUS | RO | [0] run, [1] error, [3:2] cause (1 timeout, 2 protocol, 3 overflow), [4] recovering, [7:5] outstanding, [8] rfail |
| 0x0C | TIMEOUT | RW | core cycles; default 65535 |
| 0x10 | N_REQ | RO | requests sent |
| 0x14 | N_SLVERR | RO | transactions completed with an error |
| 0x18 | N_CRC | RO | response CRC failures |

## 6. Verification evidence

| Check | Result | Label |
|---|---|---|
| Four core/link clock ratios × three concurrent masters, every byte on the pins checked by the independent Python model | 0 data mismatches | HDL-SIM |
| Fault classes: range, misaligned, CRC, timeout, sequence error, recovery | all detected as specified | HDL-SIM |
| Dual-clock FIFO (`rtl/vzp1_async_fifo.sv`): no loss, no duplication, order, full / empty | k-induction depth 12 PROVEN; BMC depth 14 pass | FORMAL |
| Whole chip: firmware boot over the link, QMV weights over the link, DMA read and write, 3 clock ratios | bit-exact vs `tools/vz_a5.py` | HDL-SIM |

Not done: FPGA hardware test, pad and board signal-integrity analysis, IO timing.
