# VOID ZERO PROCESSOR — Power, thermal and performance envelope

**Nothing on this page is measured.** There is no P&R, no timing report, and no power analysis. Every number is
labelled as one of: an **assumption** (a design input to replace with data), **arithmetic** on assumptions or on
HDL-SIM cycles, or **implemented** (RTL that exists and was simulated).

## 1. What is implemented (HDL-SIM, `tests/test_hw_soc.py`)
* Cluster clock gating. Software turns the cluster clock on or off (`vz_sysctl` CTRL[0]), and the cluster stays in
  reset until software releases it (CTRL[1]).
* Thermal policy:
  * At or above T_WARN (85 °C after reset), the cluster runs 1 cycle in THR_DIV + 1 (default 1 in 4). Throttling
    ends below T_WARN − T_HYST.
  * At or above T_CRIT (105 °C), the cluster clock stops and the `therm_trip` pin rises (sticky).
  * Events raise an interrupt.
* Measured in simulation:
  * Throttling from cycle 3,000 at 90 °C: the job stayed **bit-exact**. Job cycles went 306,058 → 323,108
    (×1.056); the job is CPU-driver bound, so the cluster had slack.
  * The trip fired 2 cycles after the sensor crossed 105 °C. The job then could not finish (cluster stopped), as
    intended.
* VID register to request a regulator voltage (pins to the board). There is no DVFS loop yet.

## 2. Clock frequency (assumption)
| Block | Target | Basis |
|---|---|---|
| engines + mesh | 500 MHz in a 28 nm-class process | assumption for sizing only; the RTL has never been through timing |
| control CPU | same clock as the system bus (v0: one clock) | multi-cycle core, short paths |
| LPDDR5X | 8533 MT/s interface | JEDEC LPDDR5X data rate; set by the IP and DRAM |
| test chip VZP-1 (130 nm) | 25–100 MHz | assumption for a first MPW chip in an older node |

## 3. Power envelope for VZP-2 (assumption-based)

| Part | Assumption | Arithmetic |
|---|---|---|
| DRAM traffic | 4–8 pJ/bit for LPDDR5X interface + device (assumption, replace with IP / DRAM datasheet) | 136.5 GB/s = 1.092 Tbit/s → **4.4–8.7 W** |
| 8 engines | 2–4 W each at 500 MHz, 28 nm class (assumption, replace with P&R power) | **16–32 W** |
| 4 application cores + control CPU | 1–2 W per application core (assumption) | **4–8 W** |
| PCIe Gen4 ×16 PHYs + controllers | 3–6 W (assumption) | **3–6 W** |
| leakage + clocking | 10–20 % of the above (assumption) | **3–11 W** |
| **total** | | **≈ 30–66 W** |

**Design TDP target: 65 W.** Chosen so that a standard desktop tower or 92 mm heatsink-fan cooler is enough,
and so that the VRM and socket are sized with margin. It is a target for the design, not a prediction. Throttling
(implemented) keeps the die within limits if the real number is higher.

Core current: 45 W of core power at 0.8 V (assumption) → about 56 A. That fits the 128 core power lands
(`PHYSICAL_PACKAGE_DESIGN.md` §3), and a 4–6 phase VRM at about 10–15 A per phase.

## 4. Cooling
* 65 W over a 40 × 40 mm IHS is about 4 W/cm² at the IHS (arithmetic). That is the range of ordinary air-cooled
  desktop CPUs; no liquid cooling is required by the target.
* Thermal path: die → TIM1 → IHS → TIM2 → heatsink → fan (board PWM header). The board power controller reads the
  trip pin.
* An on-die sensor is needed per cluster (analog hard IP from the PDK / IP vendor). v0 has one digital temperature
  input.

## 5. Bandwidth and capacity (arithmetic)
| Path | Value | Basis |
|---|---|---|
| DRAM | 136.5 GB/s | 8533 MT/s × 16 B (128-bit) |
| engine weight demand | 42.9 B/cycle each (HDL-SIM) → 21.5 GB/s at 500 MHz | measured cycles × assumed clock |
| mesh link | 16 B/cycle flit, 4–8 B payload → 2–4 GB/s at 500 MHz | flit format × assumed clock |
| NVMe | 2 × PCIe Gen4 ×4 | interface class; drive rate from its datasheet |
| processing capacity | Qwen2.5-0.5B: 6,986,909 engine cycles/token (HDL-SIM) → 71.6 tokens/s per engine at 500 MHz *if memory keeps up* | projection only; no tokens/s claim for hardware |

No comparison with NVIDIA or any other processor is made. That needs a manufactured part and a fair benchmark
(project rule).
