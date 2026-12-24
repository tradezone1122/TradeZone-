"""VOID ZERO PROCESSOR memory-area study: QMV area breakdown, FF / SRAM / hybrid comparison and the VZP-1 10 mm2
test-chip area budget on IHP SG13G2 (130 nm).

Every number carries its source:
  SYNTH-EST  Yosys + ABC cell area on sg13g2_stdcell_typ_1p20V_25C (tools/synth_ihp.sh), no placement / wires / timing
  PUB-LEF    macro / pad outline from the published IHP-Open-PDK LEF files (SIZE statement), not measured by us
  PUB-CFG    a value from the OpenROAD-flow-scripts ihp-sg13g2 platform config (pad / seal-ring dimensions)
  ASSUMPTION an engineering assumption, stated with its value (utilisation, halo, allowances for blocks with no RTL)
usage: python3 area_budget.py <stdcell lib> <lef dir> <stat dir> <out json>
"""
import glob
import json
import os
import re
import sys

LIB, LEFD, STATD, OUT = sys.argv[1:5]
UM2 = 1e-6                      # um2 -> mm2


def lib_areas(path):
    a, cur = {}, None
    for ln in open(path):
        m = re.match(r"\s*cell\s*\(\s*\"?(\w+)\"?\s*\)", ln)
        if m:
            cur = m.group(1)
        m = re.match(r"\s*area\s*:\s*([0-9.]+)", ln)
        if m and cur and cur not in a:
            a[cur] = float(m.group(1))
    return a


def lef_sizes(d):
    s = {}
    for f in glob.glob(os.path.join(d, "*.lef")):
        cur = None
        for ln in open(f):
            m = re.match(r"\s*MACRO\s+(\S+)", ln)
            if m:
                cur = m.group(1)
            m = re.match(r"\s*SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", ln)
            if m and cur:
                s[cur] = (float(m.group(1)), float(m.group(2)))
    return s


def modname(raw):
    """'$paramod$<hash>\\vz_tile' / '$paramod\\vz_moe\\FSIG=..' / '\\vz_x' -> module name"""
    raw = re.sub(r"^\$paramod\$?[0-9a-f]*\\", "", raw)
    return raw.lstrip("\\").split("\\")[0]


def parse_stat(path):
    """yosys stat -liberty: per-module local area and cell counts; top total (hierarchical) if present"""
    mods, cur, top_area, top_cells, in_top = {}, None, None, {}, False
    for ln in open(path):
        m = re.match(r"=== (.+) ===", ln)
        if m:
            cur = modname(m.group(1))
            in_top = (cur == "design hierarchy")
            if not in_top:
                mods[cur] = dict(area=0.0, cells={})
            continue
        m = re.match(r"\s+(\S+)\s+(\d+)\s*$", ln)
        if m and cur:
            (top_cells if in_top else mods[cur]["cells"])[modname(m.group(1))] = int(m.group(2))
        m = re.search(r"Chip area for (top )?module '(.+)': ([0-9.]+)", ln)
        if m:
            if m.group(1):
                top_area = float(m.group(3))
            else:
                mods[modname(m.group(2))]["area"] = float(m.group(3))
    if top_area is None:                                    # flat single-module run
        (name, v), = mods.items()
        top_area, top_cells = v["area"], v["cells"]
    return dict(modules=mods, top_area=top_area, top_cells=top_cells)


A = lib_areas(LIB)
L = lef_sizes(LEFD)
SEQ = re.compile(r"sg13g2_(s?df|dl|sdl)")


def seq_area(cells):
    return sum(n * A[c] for c, n in cells.items() if SEQ.match(c) and c in A)


def ff_count(cells):
    return sum(n for c, n in cells.items() if SEQ.match(c))


def macro_area(cells):
    t = 0.0
    for c, n in cells.items():
        if c.startswith("RM_IHPSG13"):
            w, h = L[c]
            t += n * w * h
    return t


def stat(name):
    p = os.path.join(STATD, name + ".stat")
    return parse_stat(p) if os.path.exists(p) else None


R = dict(sources=dict(stdcell_lib=os.path.basename(LIB), lef_dir="IHP-Open-PDK via OpenROAD-flow-scripts "
                      "flow/platforms/ihp-sg13g2 (Apache-2.0)"), macros_used={})
for c in sorted(L):
    if c.startswith("RM_IHPSG13"):
        w, h = L[c]
        d, wd = map(int, re.search(r"_(\d+)x(\d+)_", c).groups())
        R["macros_used"][c] = dict(w_um=w, h_um=h, area_mm2=round(w * h * UM2, 4), bits=d * wd,
                                   um2_per_bit=round(w * h / (d * wd), 2))
FFA = A["sg13g2_dfrbpq_1"]
R["ff_cell"] = dict(cell="sg13g2_dfrbpq_1", area_um2=FFA)

# ------------------------------------------------------------------ 1. QMV implementations
impl = {}
for mem, label in ((0, "flip-flop arrays (MEM=0, original)"), (1, "SRAM macros (MEM=1)"), (2, "hybrid (MEM=2)")):
    s = stat(f"qmv_mem{mem}")
    if not s:
        continue
    logic = s["top_area"]
    mac = macro_area(s["top_cells"])
    impl[f"MEM{mem}"] = dict(label=label, logic_mm2_SYNTH_EST=round(logic * UM2, 4),
                             flip_flops=ff_count(s["top_cells"]),
                             macros={c: n for c, n in s["top_cells"].items() if c.startswith("RM_")},
                             macro_mm2_PUB_LEF=round(mac * UM2, 4), total_mm2=round((logic + mac) * UM2, 4))
R["qmv_implementations"] = impl

# ------------------------------------------------------------------ 2. QMV breakdown (from the MEM=0 and MEM=1 runs)
s0, s1 = stat("qmv_mem0"), stat("qmv_mem1")
if s0 and s1:
    def mod(s, pat):
        for k, v in s["modules"].items():
            if re.search(pat, k):
                return v
        raise KeyError(pat)
    t0, t1 = mod(s0, r"vz_tile$"), mod(s1, r"vz_tile$")
    lane, epi, unit = mod(s0, r"^vz_qmv_lane$"), mod(s0, r"^vz_epi_lane$"), mod(s0, r"^vz_qmv_unit$")
    n_lane = s0["modules"][[k for k in s0["modules"] if k.endswith("vz_tile")][0]]["cells"].get("vz_qmv_lane", 0)
    n_epi = s0["modules"][[k for k in s0["modules"] if k.endswith("vz_tile")][0]]["cells"].get("vz_epi_lane", 0)
    small_buf_bits = 64 * 32 + 64 * 8 + 11 * 32          # XB, QB, P in rtl/vz_qmv_unit.sv
    br = []

    def row(group, what, area, ffs, src):
        br.append(dict(group=group, what=what, area_mm2=round(area * UM2, 4), flip_flops=ffs, source=src))
    mem_ff = ff_count(t0["cells"]) - ff_count(t1["cells"])
    row("flip-flop memories", "tile memory arrays as flip-flops incl. their write decode / read multiplexers "
        "(tile MEM=0 minus tile MEM=1)", t0["area"] - t1["area"], mem_ff, "SYNTH-EST (difference of two runs)")
    row("flip-flop memories", "QMV unit small buffers XB 64x32, QB 64x8, P 11x32 (flip-flop cells only; their "
        "multiplexers are inside the next row)", small_buf_bits * FFA, small_buf_bits,
        "flip-flop count x cell area (lib)")
    row("pure compute", f"{n_lane} x vz_qmv_lane combinational (int4 x int8 dot products)",
        n_lane * (lane["area"] - seq_area(lane["cells"])), 0, "SYNTH-EST")
    row("pure compute", f"{n_epi} x vz_epi_lane combinational (fp32 epilogue multiply / add)",
        n_epi * (epi["area"] - seq_area(epi["cells"])), 0, "SYNTH-EST")
    row("other sequential", "lane + epilogue pipeline registers", n_lane * seq_area(lane["cells"]) +
        n_epi * seq_area(epi["cells"]), n_lane * ff_count(lane["cells"]) + n_epi * ff_count(epi["cells"]), "SYNTH-EST")
    row("control and address", "tile command decode, issue FSM, address generation, error checks, completion "
        "tracking (combinational)", t1["area"] - seq_area(t1["cells"]), 0, "SYNTH-EST")
    row("other sequential", "tile control / pipeline registers", seq_area(t1["cells"]), ff_count(t1["cells"]),
        "SYNTH-EST")
    unit_seq_other = seq_area(unit["cells"]) - small_buf_bits * FFA
    row("other sequential", "QMV unit registers other than XB / QB / P (descriptor state, AXI fetch queue, tile "
        "write staging, quantiser state)", unit_seq_other, ff_count(unit["cells"]) - small_buf_bits,
        "SYNTH-EST minus the row above")
    row("mixed: compute + control", "QMV unit combinational: activation quantiser (fp32 max / divide / round), AXI "
        "fetcher and descriptor control, XB / QB multiplexers (one module, not separable without restructuring)",
        unit["area"] - seq_area(unit["cells"]), 0, "SYNTH-EST")
    tot = sum(r["area_mm2"] for r in br)
    R["qmv_breakdown_MEM0"] = dict(rows=br, sum_mm2=round(tot, 4), top_mm2=round(s0["top_area"] * UM2, 4),
                                   total_flip_flops=ff_count(s0["top_cells"]))

# ------------------------------------------------------------------ 3. other blocks (SYNTH-EST)
blocks = {}
for n in ("vz_rv32_core", "vz_sysctl", "vz_irq_ctrl", "vz_soc_axil_m", "mesh_host_axil", "boot_rom", "ecc_enc",
          "ecc_dec", "mbist", "engine2_noqmv", "engine2_axi_noqmv"):
    s = stat(n)
    if s:
        blocks[n] = dict(area_mm2=round(s["top_area"] * UM2, 4), flip_flops=ff_count(s["top_cells"]),
                         modules={k: round(v["area"] * UM2, 4) for k, v in s["modules"].items()},
                         module_ff={k: ff_count(v["cells"]) for k, v in s["modules"].items()})
R["blocks_SYNTH_EST"] = blocks

# ------------------------------------------------------------------ 4. VZP-1 10 mm2 budget
DIE = 10.0                                     # mm2, minimum billed area (IHP MPW, PUB in COST_ESTIMATION.md)
side = (DIE / UM2) ** 0.5                      # um, square die
PAD_W, PAD_H, CORNER, SEAL = 80.0, 180.0, 180.0, 70.0        # PUB-LEF (pads, corner) / PUB-CFG (seal ring offset)
RING_MARGIN = 30.0                             # ASSUMPTION: core power ring + spacing per side
UTIL = 0.60                                    # ASSUMPTION: standard-cell placement utilisation (range 0.5 - 0.7)
HALO = 1.15                                    # ASSUMPTION: macro footprint x 1.15 for halo / routing channels
core_side = side - 2 * (SEAL + PAD_H + RING_MARGIN)
core = core_side ** 2 * UM2
pads_per_side = int((side - 2 * SEAL - 2 * CORNER) // PAD_W)
R["vzp1_floor"] = dict(die_mm2=DIE, die_side_um=round(side, 1), core_side_um=round(core_side, 1),
                       core_mm2=round(core, 3), pad_sites=4 * pads_per_side, pad_um=[PAD_W, PAD_H],
                       utilisation=UTIL, macro_halo=HALO,
                       labels=dict(pads="PUB-LEF sg13g2_io (80 x 180 um pad, 180 x 180 um corner)",
                                   seal="PUB-CFG IO_SEALRING_OFFSET 70 um",
                                   ring_margin="ASSUMPTION 30 um", utilisation="ASSUMPTION 0.60",
                                   halo="ASSUMPTION 1.15"))


def mac(name, n=1):
    w, h = L[name]
    return n * w * h * UM2


items = []


def item(name, logic_mm2, macro_mm2, src, decision, note="", ff=0):
    items.append(dict(block=name, logic_cell_mm2=round(logic_mm2, 4), macro_mm2=round(macro_mm2, 4), ff=ff,
                      placed_mm2=round(logic_mm2 / UTIL + macro_mm2 * HALO, 4), source=src, decision=decision,
                      note=note))


def b(n):
    return blocks[n]["area_mm2"] if n in blocks else None


if "MEM1" in impl:
    q = impl["MEM1"]
    item("QMV unit, SRAM version (LANES 2, BANK_AW 8)", q["logic_mm2_SYNTH_EST"], q["macro_mm2_PUB_LEF"],
         "SYNTH-EST + PUB-LEF", "keep (reduced size)", "10 x 256x64 + 9 x 64x64 macros", ff=q["flip_flops"])
eng = blocks.get("engine2_axi_noqmv") or blocks.get("engine2_noqmv")
if eng:
    mods = eng["modules"]

    def m(pat):
        return sum(v for k, v in mods.items() if re.search(pat, k))

    def mf(pat):
        return sum(v for k, v in eng["module_ff"].items() if re.search(pat, k))
    vpu = m(r"vz_vpu_simd")
    item("VPU (L 2, AW 8, DMAX 16; banks 2 x 128x32, 2 read ports, kept in flip-flops)", vpu, 0, "SYNTH-EST",
         "keep (reduced size)", "dual-read banks: a single-port macro would need duplication (2 x 256x64 per bank) "
                                "and would be larger than the flip-flops at this depth", ff=mf(r"vz_vpu_simd"))
    rest = {"attention (vz_attn)": r"^vz_attn$", "attention v2 (vz_attn2)": r"vz_attn2", "MoE router (vz_moe)":
            r"vz_moe", "top-k (vz_topk_radix)": r"vz_topk", "general DMA (vz_dma_w 256)": r"vz_dma_w|vz_dma_mo"}
    for nm, pat in rest.items():
        a = m(pat)
        dec = "keep" if "DMA" in nm else "DEFER to VZP-2 (not needed to prove QMV + VPU silicon)"
        item(nm, a, 0, "SYNTH-EST", dec, ff=mf(pat))
    seq = m(r"vz_engine2$")
    item("engine2 sequencer + 64x128 program memory (flip-flops)", seq, 0, "SYNTH-EST",
         "keep; program memory to 2 x 64x64 macros possible (not done)", ff=mf(r"vz_engine2$"))
    if "engine2_axi_noqmv" in blocks:
        item("AXI4-Lite host wrapper (vz_engine2_axi registers)", m(r"vz_engine2_axi$"), 0, "SYNTH-EST",
             "keep: the control CPU drives it directly (replaces mesh + bridge)", ff=mf(r"vz_engine2_axi$"))
for n, nm in (("vz_rv32_core", "control CPU vz_rv32_core"), ("vz_sysctl", "system / power / thermal controller"),
              ("vz_irq_ctrl", "interrupt controller"), ("vz_soc_axil_m", "CPU AXI4-Lite master")):
    if b(n) is not None:
        item(nm, b(n), 0, "SYNTH-EST", "keep", ff=blocks[n]["flip_flops"])
item("CPU data RAM 4 KiB + ECC (1024 x 39 bit in one 1024x64 macro)", (b("ecc_enc") or 0) + (b("ecc_dec") or 0),
     mac("RM_IHPSG13_1P_1024x64_c2_bm_bist"), "PUB-LEF + SYNTH-EST (ECC enc / dec)",
     "REDUCE from 64 KiB (SoC v0 simulation) to 4 KiB", "64 KiB would be 4 x 2048x64 = %.2f mm2"
     % mac("RM_IHPSG13_1P_2048x64_c2_bm_bist", 4))
if b("boot_rom") is not None:
    item("boot ROM: the current 6.7 KB firmware as standard-cell ROM", b("boot_rom"), 0, "SYNTH-EST",
         "REDUCE from 64 KiB ROM space to the firmware size (or execute from the QSPI flash port)")
if b("mbist") is not None:
    item("MBIST controller (vz_mbist AW 11, DW 64), macros have BIST ports", b("mbist"), 0, "SYNTH-EST", "keep",
         ff=blocks["mbist"]["flip_flops"])
item("off-chip memory link (replaces a DRAM controller: weights + DMA to an FPGA companion over a narrow bus)",
     0.05, mac("RM_IHPSG13_1P_64x64_c2_bm_bist", 2), "ASSUMPTION 0.05 mm2 logic (no RTL yet) + PUB-LEF 2 FIFO macros",
     "NEW, not designed", "DDR / LPDDR PHY + controller deferred to VZP-2 (licensed IP)")
item("clock / reset: external clock, reset synchroniser, clock gate (inside sysctl / SoC top)", 0.005, 0,
     "ASSUMPTION (cells counted in sysctl; PLL none)", "PLL DEFERRED (no open PLL macro used)")
item("JTAG TAP + debug access", 0.02, 0, "ASSUMPTION (no RTL yet)", "NEW, not designed")
if "mesh_host_axil" in blocks:
    item("mesh host bridge (vz_mesh_host_axil X 2 Y 2, queues in flip-flops)", b("mesh_host_axil"), 0, "SYNTH-EST",
         "REMOVE for VZP-1 (one engine: the CPU talks to the engine wrapper directly)", "not counted in the total")
    items[-1]["excluded"] = True
R["vzp1_items"] = items
inc = [i for i in items if not i.get("excluded") and not i["decision"].startswith("DEFER")]
need = sum(i["placed_mm2"] for i in inc)
R["vzp1_totals"] = dict(placed_mm2_kept=round(need, 3), core_mm2=round(core, 3), fits=need <= core,
                        margin_mm2=round(core - need, 3),
                        deferred_placed_mm2=round(sum(i["placed_mm2"] for i in items
                                                      if i["decision"].startswith("DEFER")), 3))
SCAN_D = A["sg13g2_sdfrbpq_1"] - A["sg13g2_dfrbpq_1"]
kept_ff = sum(i.get("ff", 0) for i in inc)
scan = kept_ff * SCAN_D * UM2
R["vzp1_scan"] = dict(flip_flops_kept=kept_ff, delta_um2_per_ff=SCAN_D, logic_mm2=round(scan, 4),
                      placed_mm2=round(scan / UTIL, 4),
                      source="PUB-LIB sg13g2_sdfrbpq_1 - sg13g2_dfrbpq_1 cell area x SYNTH-EST flip-flop count")
base = need + scan / UTIL
# measured cost of one flip-flop memory bit in the QMV tile (array + read register + decode / mux), SYNTH-EST
bit_hi = R["qmv_breakdown_MEM0"]["rows"][0]["area_mm2"] / 182272 if "qmv_breakdown_MEM0" in R else None
bit_lo = FFA * UM2                                # flip-flop cell only (lower bound)
lg = sum(i["logic_cell_mm2"] for i in inc) + scan      # standard-cell area of the kept blocks (+ scan)
mc = sum(i["macro_mm2"] for i in inc)                   # macro area of the kept blocks


def at(u):
    return {f"util_{x}": round(lg / x + mc * HALO, 3) for x in (0.5, 0.6, 0.7)}


sc = [dict(step="S0: SoC v0 blocks, one engine, QMV SRAM (BANK_AW 8), attention / MoE / top-k deferred, mesh + "
                "bridge removed, scan DFT added", placed_mm2=round(base, 3), source="SYNTH-EST + PUB-LEF + ASSUMPTION", **at(0))]
cur = base
if "qmv_mem1_ba6" in [os.path.basename(x)[:-5] for x in glob.glob(os.path.join(STATD, "*.stat"))]:
    s6 = stat("qmv_mem1_ba6")
    q6 = s6["top_area"] * UM2 / UTIL + macro_area(s6["top_cells"]) * UM2 * HALO
    q8 = [i for i in items if i["block"].startswith("QMV unit")][0]["placed_mm2"]
    cur += q6 - q8
    qi = [i for i in items if i["block"].startswith("QMV unit")][0]
    lg += s6["top_area"] * UM2 - qi["logic_cell_mm2"]
    mc += macro_area(s6["top_cells"]) * UM2 - qi["macro_mm2"]
    R["qmv_ba6"] = dict(logic_mm2=round(s6["top_area"] * UM2, 4), macro_mm2=round(macro_area(s6["top_cells"]) * UM2, 4),
                        macros={c: n for c, n in s6["top_cells"].items() if c.startswith("RM_")})
    sc.append(dict(step="S1: QMV weight bank 64 words per lane (BANK_AW 6; rows x groups per pass <= 128)",
                   placed_mm2=round(cur, 3), delta=round(q6 - q8, 3), source="SYNTH-EST + PUB-LEF (tested bit-exact)",
                   **at(0)))
for nm, bits, macs in (("S2: engine2 program memory 64 x 128 into 2 x 64x64 macros (RTL change NOT made)", 8192,
                        mac("RM_IHPSG13_1P_64x64_c2_bm_bist", 2)),
                       ("S3: VPU banks 2 x 128 x 32 (2 read ports) into duplicated macros 4 x 256x64 (RTL change NOT "
                        "made)", 8192, mac("RM_IHPSG13_1P_256x64_c2_bm_bist", 4))):
    lo = bits * bit_lo / UTIL - macs * HALO
    hi = bits * bit_hi / UTIL - macs * HALO
    cur -= (lo + hi) / 2
    lg -= bits * (bit_lo + bit_hi) / 2
    mc += macs
    sc.append(dict(step=nm, placed_mm2=round(cur, 3), saving_range_mm2=[round(lo, 3), round(hi, 3)],
                   source="ESTIMATE: bits x (flip-flop cell %.1f .. measured %.1f um2 per bit) / utilisation - macro "
                          "PUB-LEF x halo" % (bit_lo / UM2, bit_hi / UM2), **at(0)))
for st in sc:                                  # square die that would hold this placed area (same ring / margins)
    st["die_mm2_needed"] = round(((st["placed_mm2"] / UM2) ** 0.5 + 2 * (SEAL + PAD_H + RING_MARGIN)) ** 2 * UM2, 2)
R["vzp1_scenarios"] = dict(core_mm2=round(core, 3), steps=sc)
R["vzp1_sensitivity"] = {f"util_{u}": round(sum(i["logic_cell_mm2"] for i in inc) / u + sum(i["macro_mm2"] for i in inc)
                                          * HALO + kept_ff * SCAN_D * UM2 / u, 3) for u in (0.5, 0.6, 0.7)}
R["vzp1_pads"] = dict(signals=dict(clock_reset=2, jtag=5, uart=2, qspi_flash=6, offchip_link_ASSUMPTION=22,
                                   trip_irq_gpio=5, test_scan=2, debug_clock_out=1),
                      power=dict(core_vdd_vss_pairs=8, io_vdd_vss_pairs=4), sites=4 * pads_per_side)
R["vzp1_pads"]["total"] = sum(R["vzp1_pads"]["signals"].values()) + 2 * sum(R["vzp1_pads"]["power"].values())
json.dump(R, open(OUT, "w"), indent=1)
print(json.dumps(dict(totals=R["vzp1_totals"], scan=R["vzp1_scan"], scen=R["vzp1_scenarios"],
                      sens=R["vzp1_sensitivity"], pads=R["vzp1_pads"]), indent=1))
