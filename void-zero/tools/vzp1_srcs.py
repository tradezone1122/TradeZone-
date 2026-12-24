"""VZP-1 chip source list (one place for simulation, synthesis and lint): rtl/ engine sources reused unchanged plus the
hardware/void_zero_processor/rtl VZP-1 files. srcs(sim=True) adds the SRAM macro simulation models."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402

RTL = os.path.join(ROOT, "rtl")
HW = os.path.join(ROOT, "hardware", "void_zero_processor", "rtl")
ENGINE = [s for s in A.SEQ2_SRCS if not s.startswith("tb/")] + ["vz_engine2_axi.sv", "vz_mbist.sv", "vz_ecc_secded.sv"]
SOC = ["vz_rv32_core.sv", "vz_soc_small.sv", "sram/vz_sram_1p.sv", "vzp1_async_fifo.sv", "vzp1_link.sv", "vzp1_jtag.sv",
       "vzp1_mbist.sv", "vzp1_ram_ecc.sv", "vzp1_periph.sv", "vzp1_top.sv"]
MODELS = ["sram/ihp_sram_models.sv"]


def srcs(sim=True):
    s = [os.path.join(RTL, f) for f in ENGINE] + [os.path.join(HW, f) for f in SOC]
    return s + ([os.path.join(HW, f) for f in MODELS] if sim else [])


if __name__ == "__main__":
    print("\n".join(srcs("--synth" not in sys.argv)))
