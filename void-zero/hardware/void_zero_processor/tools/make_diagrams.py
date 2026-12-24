#!/usr/bin/env python3
"""Generates the editable SVG drawings of hardware/void_zero_processor/diagrams/ (plain SVG: rectangles, lines, text;
open and edit in Inkscape / any editor, or change this script and re-run). Dimensions in the package drawing are the
PROPOSED values of PHYSICAL_PACKAGE_DESIGN.md (design proposal, not a manufactured part)."""
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diagrams")
C = {"cpu": "#dbe9f6", "eng": "#fde2c8", "mem": "#e2f0d9", "io": "#efe3f6", "sys": "#f6f1d1", "ext": "#eeeeee",
     "new": "#2b6cb0", "reuse": "#2f855a", "plan": "#b7791f", "line": "#333333"}


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.e = w, h, []
        self.e.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>')
        self.text(w / 2, 28, title, 18, bold=True)

    def rect(self, x, y, w, h, fill, label="", sub="", stroke=C["line"], dash=False, fs=13, rx=6):
        d = ' stroke-dasharray="6,4"' if dash else ""
        self.e.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                      f'stroke-width="1.5"{d}/>')
        if label:
            ly = y + h / 2 - (7 * len(sub.split("|")) if sub else 0) + 4
            self.text(x + w / 2, ly, label, fs, bold=True)
            for k, s in enumerate(sub.split("|") if sub else []):
                self.text(x + w / 2, ly + 16 + 14 * k, s, 11)

    def text(self, x, y, s, fs=12, bold=False, anchor="middle", color="#111"):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        b = ' font-weight="bold"' if bold else ""
        self.e.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, Arial, sans-serif" font-size="{fs}"{b} '
                      f'text-anchor="{anchor}" fill="{color}">{s}</text>')

    def line(self, x1, y1, x2, y2, arrow=True, w=2, color=None, dash=False):
        a = ' marker-end="url(#ar)"' if arrow else ""
        d = ' stroke-dasharray="5,4"' if dash else ""
        self.e.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color or C["line"]}" stroke-width="{w}"'
                      f'{a}{d}/>')

    def save(self, name):
        with open(os.path.join(OUT, name), "w") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                    f'viewBox="0 0 {self.w} {self.h}">\n<defs><marker id="ar" markerWidth="10" markerHeight="8" '
                    f'refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#333"/></marker></defs>\n')
            f.write("\n".join(self.e) + "\n</svg>\n")


def legend(s, x, y):
    s.text(x, y, "Border colour:", 12, bold=True, anchor="start")
    for k, (c, t) in enumerate([(C["reuse"], "existing RTL, simulated (rtl/)"),
                                (C["new"], "new RTL this phase, simulated (hardware/.../rtl)"),
                                (C["plan"], "proposed / licensed IP / not built (dashed)")]):
        s.e.append(f'<rect x="{x}" y="{y + 10 + 22 * k}" width="26" height="14" fill="#fff" stroke="{c}" stroke-width="3"/>')
        s.text(x + 34, y + 22 + 22 * k, t, 12, anchor="start")


def processor():
    s = Svg(1180, 820, "VOID ZERO PROCESSOR — block diagram (VZP-2 proposal; v0 SoC parts simulated)")
    s.rect(30, 50, 1120, 660, "#fafafa", stroke="#555", rx=12)
    s.text(60, 72, "die / chiplet boundary", 12, anchor="start", color="#555")
    # control + app CPUs
    s.rect(60, 90, 230, 100, C["cpu"], "Control CPU", "vz_rv32_core (RV32I+Zicsr)|boot, power, cluster driver", stroke=C["new"])
    s.rect(60, 205, 230, 100, C["cpu"], "Application CPU cluster", "4x RV64GC + MMU (Linux)|open-source core, licence review", stroke=C["plan"], dash=True)
    s.rect(60, 320, 230, 70, C["sys"], "Boot ROM + ECC SRAM", "64 KiB / 64 KiB (vz_mem_ecc)", stroke=C["new"])
    s.rect(60, 405, 230, 70, C["sys"], "Interrupt controller", "vz_irq_ctrl", stroke=C["new"])
    s.rect(60, 490, 230, 95, C["sys"], "System / power / thermal", "vz_sysctl: clock gate, throttle,|critical trip, VID; sensor = hard IP", stroke=C["new"])
    s.rect(60, 600, 230, 90, C["sys"], "Security engine", "secure boot hash/signature,|key store, debug lock", stroke=C["plan"], dash=True)
    # system bus
    s.rect(320, 90, 40, 600, "#e5e5e5", stroke="#777", rx=4)
    s.text(340, 400, "", 11)
    s.e.append('<text x="345" y="400" font-family="DejaVu Sans" font-size="12" text-anchor="middle" transform="rotate(-90 345 400)">system bus / interconnect (v0: single-master bus)</text>')
    for y in (140, 255, 355, 440, 537, 645):
        s.line(290, y, 320, y, arrow=False)
    # bridge
    s.rect(390, 90, 200, 90, C["io"], "Mesh host bridge", "vz_mesh_host_axil|AXI4-Lite -> mesh node 0", stroke=C["reuse"])
    s.line(360, 135, 390, 135)
    # intelligence controller
    s.rect(390, 200, 200, 110, C["sys"], "VOID Intelligence", "Controller: task queue,|scheduling, credits|(v0: firmware on control CPU)", stroke=C["plan"], dash=True)
    # mesh of engines
    s.rect(620, 90, 500, 430, "#fff7ef", stroke=C["reuse"], rx=10)
    s.text(870, 112, "VOID AI Processing Engine array — VC mesh (vz_mesh_vc, vz_mesh_router_vc)", 12, bold=True)
    k = 0
    for r in range(3):
        for c in range(3):
            x, y = 645 + 155 * c, 128 + 125 * r
            if r == 0 and c == 0:
                s.rect(x, y, 140, 105, C["io"], "node 0", "host port", stroke=C["reuse"])
            else:
                k += 1
                s.rect(x, y, 140, 105, C["eng"], f"engine2 #{k}", "QMV (Q4/Q8/MXFP4)|VPU SIMD, attn, MoE|DMA + node agent", stroke=C["reuse"], fs=12)
            if c < 2:
                s.line(x + 140, y + 52, x + 155, y + 52, arrow=False, w=3)
            if r < 2:
                s.line(x + 70, y + 105, x + 70, y + 125, arrow=False, w=3)
    s.line(590, 135, 645, 180)
    s.text(870, 510, "verified: 2x2 mesh, 3 engines (HDL-SIM); 3x3 = proposal", 11, color="#555")
    # memory
    s.rect(390, 540, 200, 150, C["mem"], "Memory controller", "LPDDR5X 128-bit + PHY|licensed IP (not built)|ECC, refresh, scheduler", stroke=C["plan"], dash=True)
    s.rect(620, 540, 240, 70, C["mem"], "Shared L2 / scratch SRAM", "SRAM compiler macros + vz_mem_ecc", stroke=C["plan"], dash=True)
    s.rect(620, 620, 240, 70, C["mem"], "DMA engines", "vz_dma_mo / vz_dma_w (in engine2)", stroke=C["reuse"])
    s.rect(880, 540, 240, 150, C["io"], "I/O", "PCIe Gen4 x8 host/peer|2x PCIe Gen4 x4 NVMe|QSPI boot, UART, JTAG, I2C|(PHYs licensed; not built)", stroke=C["plan"], dash=True)
    s.line(590, 615, 620, 580, arrow=False)
    s.line(870, 520, 870, 540, arrow=False, w=3)
    # off-chip
    s.rect(390, 735, 200, 60, C["ext"], "LPDDR5X 32 GB", "on module, next to the die", stroke="#777")
    s.rect(880, 735, 240, 60, C["ext"], "NVMe SSDs (5 TB+)", "on motherboard M.2 slots", stroke="#777")
    s.line(490, 690, 490, 735)
    s.line(1000, 690, 1000, 735)
    legend(s, 60, 725)
    s.save("processor_block_diagram.svg")


def motherboard():
    s = Svg(1180, 800, "VOID ZERO motherboard — block diagram (proposal, mini-ITX-class 170 x 170 mm)")
    s.rect(40, 50, 1100, 700, "#f3f8f2", stroke="#2f5d2f", rx=14)
    s.text(70, 74, "PCB 170 x 170 mm (mini-ITX), 10-12 layers (estimate)", 12, anchor="start", color="#2f5d2f")
    s.rect(420, 200, 300, 300, "#fff", stroke="#000", rx=8)
    s.rect(445, 225, 250, 250, C["eng"], "VZP-2 module", "in LGA compression socket|die + LPDDR5X under IHS|52.5 x 52.5 mm", stroke=C["plan"], dash=True)
    s.text(570, 520, "socket + retention frame + cooler mount (4 screws)", 11)
    s.rect(120, 200, 220, 300, C["sys"], "VRM", "multi-phase buck: VCORE|single-phase: VDDQ, VDDIO,|PHY analog; controlled by VID|(VR controller + power stages)")
    s.line(340, 350, 420, 350)
    s.rect(120, 560, 220, 120, C["sys"], "Board power controller", "sequencing, therm_trip ->|power off, fan PWM, sensors|(small MCU)")
    s.line(230, 560, 230, 500, arrow=True)
    s.rect(120, 90, 220, 80, C["ext"], "Power input", "ATX 24-pin + EPS 8-pin|or 19 V DC barrel")
    s.line(230, 170, 230, 200)
    s.rect(800, 90, 300, 90, C["io"], "M.2 #1 (PCIe Gen4 x4)", "NVMe SSD, model weights")
    s.rect(800, 195, 300, 90, C["io"], "M.2 #2 (PCIe Gen4 x4)", "NVMe SSD, projects / data")
    s.rect(800, 300, 300, 90, C["io"], "PCIe x8 slot / connector", "host PC link or 2nd VZP board")
    s.rect(800, 405, 300, 90, C["io"], "Ethernet 2.5 GbE PHY", "local network (LAN only)")
    s.rect(800, 510, 300, 80, C["io"], "USB-C debug", "UART + JTAG bridge")
    s.rect(800, 605, 300, 80, C["sys"], "QSPI boot flash + clocks", "64 MiB NOR, 100 MHz PCIe ref clk,|25 MHz crystal")
    for y in (135, 240, 345, 450, 550, 645):
        s.line(720, 350 if y > 340 else 300, 800, y, arrow=True, w=1.5)
    s.rect(420, 560, 300, 120, C["ext"], "Cooler", "tower or 92 mm fan heatsink|on the module IHS; board fan header")
    s.text(570, 720, "Inside the module: die, LPDDR5X, decoupling. On the motherboard: power, storage, I/O, boot flash.", 12)
    s.save("motherboard_block_diagram.svg")


def package():
    s = Svg(1180, 760, "VZP-2 compute module — exterior (proposal; dimensions in mm, not a manufactured part)")
    sc = 5.0                      # px per mm
    # top view
    x0, y0 = 70, 110
    s.text(x0 + 52.5 * sc / 2, y0 - 20, "TOP VIEW", 14, bold=True)
    s.rect(x0, y0, 52.5 * sc, 52.5 * sc, "#3c6e47", stroke="#000", rx=4)
    s.rect(x0 + 6.25 * sc, y0 + 6.25 * sc, 40 * sc, 40 * sc, "#c9ccd1", "IHS 40 x 40", "nickel-plated copper|VOID ZERO VZP-2", stroke="#555", rx=3)
    s.e.append(f'<polygon points="{x0 + 4},{y0 + 4} {x0 + 22},{y0 + 4} {x0 + 4},{y0 + 22}" fill="#f2c94c"/>')
    s.text(x0 + 30, y0 + 52.5 * sc + 18, "pin-1 triangle", 11, anchor="start")
    s.line(x0, y0 + 52.5 * sc + 36, x0 + 52.5 * sc, y0 + 52.5 * sc + 36, arrow=False, w=1)
    s.text(x0 + 52.5 * sc / 2, y0 + 52.5 * sc + 52, "52.5", 12, bold=True)
    s.line(x0 - 20, y0, x0 - 20, y0 + 52.5 * sc, arrow=False, w=1)
    s.text(x0 - 30, y0 + 52.5 * sc / 2, "52.5", 12, bold=True)
    # side view
    x1, y1 = 470, 140
    s.text(x1 + 140, y1 - 50, "SIDE VIEW (not to scale vertically x4)", 14, bold=True)
    vs = 4 * sc
    layers = [("IHS 2.0", 2.0, "#c9ccd1", 40), ("TIM + die 0.8", 0.8, "#888", 18), ("substrate 1.2", 1.2, "#3c6e47", 52.5),
              ("LGA lands", 0.15, "#d4af37", 52.5)]
    y = y1
    for name, th, col, wd in layers:
        xx = x1 + (52.5 - wd) * sc / 2
        s.rect(xx, y, wd * sc, max(th * vs, 4), col, stroke="#000", rx=1)
        s.text(x1 + 52.5 * sc + 20, y + max(th * vs, 4) / 2 + 4, name, 11, anchor="start")
        y += max(th * vs, 4)
    for xx in (x1 + 8, x1 + 52.5 * sc - 8 - 60):
        s.rect(xx, y1 + 2.0 * vs - 2, 60, 0.8 * vs + 2, "#555", stroke="#000", rx=1)
    s.text(x1 + 38, y1 + 2.0 * vs - 8, "LPDDR5X", 10)
    s.text(x1 + 140, y + 30, "module height ~ 4.2 mm above the socket (estimate)", 12)
    s.text(x1 + 140, y + 48, "LPDDR5X packages sit on the substrate beside the die, under the IHS", 12)
    # bottom view: land grid
    x2, y2 = 70, 470
    s.text(x2, y2 - 18, "BOTTOM VIEW — LGA, 1.0 mm pitch, 44 x 44 grid, centre keep-out", 14, bold=True, anchor="start")
    g = 44
    p = 230 / g
    zones, cnt = [], {}
    for r in range(g):
        for c in range(g):
            if 16 <= r < 28 and 16 <= c < 28:
                continue
            ring = min(r, c, g - 1 - r, g - 1 - c)
            col = "#d9534f" if ring >= 12 else ("#3b7dd8" if ring < 4 else ("#999" if (r + c) % 2 else "#e0a800"))
            cnt[col] = cnt.get(col, 0) + 1
            zones.append(f'<circle cx="{x2 + c * p + p / 2:.1f}" cy="{y2 + r * p + p / 2:.1f}" r="{p * 0.33:.2f}" fill="{col}"/>')
    s.e += zones
    lx = x2 + 260
    for k, (col, t) in enumerate([("#d9534f", f"core power / ground, inner rings: {cnt['#d9534f']} lands"),
                                  ("#e0a800", f"I/O + PHY analog supplies: {cnt['#e0a800']} lands"),
                                  ("#999", f"ground returns: {cnt['#999']} lands"),
                                  ("#3b7dd8", f"signals (outer 4 rings): {cnt['#3b7dd8']} lands — PCIe x16, boot, debug, mgmt")]):
        s.e.append(f'<circle cx="{lx}" cy="{y2 + 20 + 26 * k}" r="7" fill="{col}"/>')
        s.text(lx + 14, y2 + 25 + 26 * k, t, 12, anchor="start")
    s.text(lx, y2 + 150, "1,792 lands on the grid (44 x 44 minus 12 x 12 keep-out) — budget in PHYSICAL_PACKAGE_DESIGN.md", 12, anchor="start")
    s.text(lx, y2 + 172, "Memory signals never leave the module (LPDDR5X on the substrate), so the socket carries", 12, anchor="start")
    s.text(lx, y2 + 190, "power, PCIe, boot, debug and management only.", 12, anchor="start")
    s.save("package_exterior.svg")


def floorplan():
    s = Svg(1000, 760, "VZP-2 die — internal floorplan sketch (proposal; placement intent only, not to scale, no P&R)")
    x0, y0, W, H = 100, 70, 800, 600
    s.rect(x0, y0, W, H, "#fafafa", stroke="#000", rx=2)
    # PHY ring
    s.rect(x0 + 10, y0 + 10, W - 20, 70, C["mem"], "LPDDR5X PHY + controller (128-bit)", "north edge: shortest route to the on-module DRAM", stroke=C["plan"], dash=True, rx=2)
    s.rect(x0 + 10, y0 + H - 80, W - 20, 70, C["io"], "PCIe Gen4 PHY (16 lanes) + controllers", "south edge: toward the socket lands", stroke=C["plan"], dash=True, rx=2)
    # engines 2 clusters x 4
    for cl in range(2):
        for e in range(4):
            x = x0 + 30 + (e % 2) * 155 + cl * 430
            y = y0 + 100 + (e // 2) * 150
            s.rect(x, y, 145, 140, C["eng"], f"engine {cl * 4 + e + 1}", "QMV + VPU|+ SRAM banks", stroke=C["reuse"], rx=2)
        s.rect(x0 + 30 + cl * 430, y0 + 400, 300, 60, C["mem"], f"cluster {cl} L2 SRAM + router", "", stroke=C["plan"], dash=True, rx=2)
    s.rect(x0 + 345, y0 + 100, 110, 360, "#e5e5e5", "mesh", "routers|+ links", stroke=C["reuse"], rx=2)
    s.rect(x0 + 30, y0 + 470, 200, 40, C["cpu"], "4x RV64 app CPU", "", stroke=C["plan"], dash=True, rx=2)
    s.rect(x0 + 240, y0 + 470, 150, 40, C["cpu"], "control CPU", "", stroke=C["new"], rx=2)
    s.rect(x0 + 400, y0 + 470, 180, 40, C["sys"], "ROM/SRAM, IRQ, sysctl", "", stroke=C["new"], rx=2)
    s.rect(x0 + 590, y0 + 470, 180, 40, C["sys"], "security, PLLs, sensors", "", stroke=C["plan"], dash=True, rx=2)
    legend(s, 100, 690)
    s.save("die_floorplan.svg")


def scaling():
    s = Svg(1100, 520, "From logical VOID units to physical hardware (hierarchy; counts are design targets, not built)")
    levels = [("Logical worker", "software task on an engine|(1600, 10k, 100k+ = logical)", "#fff"),
              ("Engine (physical)", "engine2: QMV + VPU + DMA|VZP-1 test chip: 3", C["eng"]),
              ("Cluster", "4 engines + L2 + router|VZP-2: 2 clusters = 8 engines", C["mem"]),
              ("Die / chiplet", "8-16 engines on one die|memory-bandwidth bound", C["cpu"]),
              ("Package / board", "chiplets or several modules|over PCIe / mesh bridge", C["io"])]
    for k, (t, sub, col) in enumerate(levels):
        x = 40 + 210 * k
        s.rect(x, 120, 190, 150, col, t, sub, stroke="#333")
        if k < len(levels) - 1:
            s.line(x + 190, 195, x + 210, 195)
    s.text(550, 330, "Logical units are time-multiplexed onto engines (docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md:", 13)
    s.text(550, 350, "hierarchical topology chosen, efficiency 0.50 at 1600 units in ARCH-SIM). The number of PHYSICAL", 13)
    s.text(550, 370, "engines is limited by memory bandwidth: one engine consumes 42.9 weight bytes per cycle (HDL-SIM),", 13)
    s.text(550, 390, "so a 136 GB/s LPDDR5X-8533 x128 interface feeds about 6 engines at 500 MHz or 3 at 1 GHz (arithmetic).", 13)
    s.save("unit_scaling.svg")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    processor(); motherboard(); package(); floorplan(); scaling()
    print("written:", sorted(os.listdir(OUT)))
