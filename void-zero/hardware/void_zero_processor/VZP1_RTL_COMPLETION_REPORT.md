# VZP-1 RTL completion report

**Scope:**

- IHP SG13G2 130 nm demonstrator: one reduced VOID engine, the existing control CPU, boot ROM, 4 KiB data RAM, SRAM
  macros.
- External FPGA companion for weights and data. External clocks. JTAG.
- No VZP-2 features: no mesh, no multi-engine, no DDR or PCIe.

The VZM / VZX / VZX-H formats and the ISA are unchanged.

## 1. Chip core (`rtl/vzp1_top.sv`)

```
            JTAG ── vzp1_jtag (TAP + debug module) ──┐ bus master 2 (priority; halt holds the CPU's requests)
 por_n ── vzp1_rstctl ── sys / por resets            │
          vz_rv32_core (existing) ── bus master 1 ───┴── one-request interconnect ──┬─ boot ROM 2 KiB (logic)
                                                                                     ├─ vzp1_ram_ecc 4 KiB SECDED (1 macro)
                                                                                     ├─ ext window 256 MiB ─┐
                                                                                     ├─ vz_soc_axil_m ── vz_engine2_axi (VZP-1)
                                                                                     ├─ vz_irq_ctrl, vz_sysctl (existing)
                                                                                     ├─ debug / console port
                                                                                     ├─ vzp1_uart, vzp1_timer (+watchdog)
                                                                                     ├─ link registers      │
                                                                                     └─ vzp1_mbist ──── test bus of every macro
          engine weight port (256 b) + DMA port (32 b) + CPU window ── vzp1_link ── 22 pins ── FPGA companion
```

**Address map.**

| Address | Block |
|---|---|
| `0x0` | ROM |
| `0x1000_0000` | RAM |
| `0x2000_0000` | FPGA window |
| `0x3000_0000` | engine registers |
| `0x4000_0000` + `k·0x1000` | IC, SC, DBG, UART, TMR, LNK, MB |

Unmapped addresses give a bus error. An engine access while the engine is held in reset also gives a bus error, not a
hang.

**Interrupts.**

| Line | Source |
|---|---|
| 0 | engine |
| 1 | sysctl |
| 2 | ECC corrected (edge) |
| 3 | ECC uncorrectable (edge) |
| 4 | UART |
| 5 | timer |
| 6 | link |
| 7 | external pin |

**Clocks.** `clk` (core), `lk_clk` (from the FPGA) and `tck`, all unrelated. Clock-domain crossings use the gray-code
FIFOs (formally proven) and the JTAG toggle handshake.

**Resets.** `por_n` → 2-flop synchroniser. The system reset is held for 16 cycles after a watchdog, debugger or
software request. The reset cause is sticky: `{sw, dbg, wdt, por}`. The debugger can also hold only the CPU in reset.

## 2. Status per directive item

| Item | What was done | Status |
|---|---|---|
| A. Engine parameterisation | `QLANES`, `QBANK_AW`, `QMEM`, `IMEM`, `XU` in `vz_engine2` / `_axi` / `vz_qmv_unit` / `vz_tile`; defaults keep the old behaviour | IMPLEMENTED, SIMULATED, FORMALLY PROVEN (sequencer, 4 options) |
| B. Program memory → SRAM | 64 × 128 in 2 × `RM_IHPSG13_1P_64x64`. The host writes while idle; fetch has one extra cycle (state FW). | IMPLEMENTED, SIMULATED (cycle-exact relation checked), FORMALLY PROVEN (sequencer with free macro data) |
| C. VPU banks → SRAM | **Not converted.** `S_MV` reads port 0 and writes port 1 in the same cycle, and a host read and write can coincide. Single-port macros would break that behaviour. They stay flip-flops (2 × 128 × 32 bit). | decision documented, tested (VPUD MV) |
| D. FPGA memory link | `vzp1_link` + `vzp1_link_fpga`: request/response, FIFOs, backpressure, CRC, timeout, errors, recovery, CDC. Reference model. Protocol and electrical doc. | IMPLEMENTED, SIMULATED, FIFO FORMALLY PROVEN |
| E. JTAG + debug | TAP, IDCODE, IR / DR, debug DR: halt, CPU reset, system reset, bus access, MBIST | IMPLEMENTED, SIMULATED, TAP FORMALLY PROVEN |
| F. DFT | MBIST over every macro (engine group + RAM group), reachable from JTAG and the bus, fault-injection tested. Scan: see section 3. | MBIST IMPLEMENTED + SIMULATED; scan NOT inserted |
| SoC | Boot ROM, 4 KiB ECC RAM, AXI4-Lite engine registers, interrupts, clock / reset sync, watchdog + reset cause, timer, UART | IMPLEMENTED, SIMULATED (timer compare interrupt and UART RX not tested) |
| E2E | power-up → ROM → firmware → engine config → weights from the FPGA → VZX-H QMV + VPU + DMA → results → interrupts | SIMULATED, bit-exact |
| FPGA prep | Prototype top, SRAM stand-ins, testbench, guide | IMPLEMENTED, SIMULATED; not FPGA TESTED |

## 3. DFT: scan readiness (honest state)

- **Scan chains are not inserted.** The design is scan-friendly in structure: one clock per domain, no latches,
  no internal clock gating (the engine clock gate of `vz_sysctl` is not used in VZP-1), and asynchronous resets
  only through synchronisers.
- The existing full-scan insertion flow (commit `035f7e9`, C3) has not been run on `vzp1_top`.
- No ATPG tool is available, so there is **no fault coverage number**. One is not claimed.
- MBIST covers the macros (March C−: stuck-at, transition, address decoder, inter-word coupling; intra-word coupling
  is not covered).
- Manufacturing test plan: (1) JTAG IDCODE, (2) MBIST of both groups through JTAG, (3) boot ROM self-check over the
  link (an FPGA tester), (4) the E2E job, (5) scan / ATPG once inserted.

## 4. Code size (new for VZP-1)

| Kind | Files | Lines |
|---|---|---|
| RTL | `vzp1_top`, `_link`, `_link_fpga`, `_jtag`, `_async_fifo`, `_ram_ecc`, `_mbist`, `_periph` | 1,545 |
| FPGA | `vzp1_fpga_top`, `vzp1_fpga_sram`, testbench | 234 |
| Firmware | ROM + application + header + linker scripts (ROM 860 B, app 1,384 B) | 256 |
| Testbenches | `tb_vzp1_top` / `_link` / `_jtag` | 602 |
| Tools + tests | `vzp1_sim`, `vzp1_srcs`, `vzp1_link_model`, 4 test files | 960 |
| Changes to existing engine RTL / model | `vz_engine2`, `_axi`, `vz_qmv_unit`, `vz_tile`, `vz_a5.py` | +125 / −41 |

Reused unchanged:

- `vz_rv32_core`, `vz_irq_ctrl`, `vz_sysctl`, `vz_soc_axil_m`, `vz_rst_sync`;
- `vz_mbist`, `vz_ecc_secded`;
- the engine sub-units: VPU, QMV lanes, epilogue, DMA.

## 5. Known limitations (all in the code comments as well)

- The link carries all weight traffic over one byte-wide link: about 50 MB/s at 50 MHz `lk_clk` (ARCH). VZP-1 is a
  functional demonstrator, not a performance part.
- DMA writes must be full words. Link addresses are the low 32 bits.
- The FPGA endpoint applies write data as it arrives, so a write with a bad CRC may already have changed memory.
- Boot ROM UART divider defaults to the simulation value (8). It can be set through JTAG (`DBG_SCRATCH`).
- No thermal sensor IP: `temp_c` is tied to 0.
