# VOID ISA — Specification (VZX v0 / v1)

Source of truth: `src/vz_rt.h` (format, opcodes), `src/vz_rt.c` (reference interpreter and validator),
`tools/voidc/vzx.py` (writer/reader). Earlier design notes: docs/09, docs/09_1, docs/PHASE11_ARCHITECTURE_SPEC.md.

## 1. Model
VOID ISA is a **virtual, hardware-independent** instruction set. Operands are **tensor registers** (`[rows][cols]`
arrays, F32 or I32), not scalars: one instruction moves or computes kilobytes to megabytes. Weights are **named
tensors** of a VZM model bound at load time; programs never contain weight data.

Execution semantics (all backends):
* **Sequential, in program order.** Each instruction completes (all its writes visible) before the next starts. A
  backend may overlap instructions internally only if the result is indistinguishable (e.g. parallel element-wise
  rows, expert-parallel dispatch with an ordered reduction).
* **Deterministic.** Exact Mode (default): every instruction reproduces the arithmetic of the engine `vz_llm`
  bit for bit; results are independent of the thread count. Approximate modes (AMX `VZ_AMX=1`, INT8 KV) are
  explicit opt-ins and are reported as not bit-identical.
* **State** outside registers: the KV cache (written by `VKVW`, read by `VATT`) and, in streaming mode, the engine's
  weight residency / expert cache (affects time and I/O only, never values).
* **Synchronisation:** the only intra-program synchronisation point is `VDSP` (all expert invocations of the region
  complete, then rows are reduced in a fixed order). `VPF` is a hint with no ordering effect.
* **Latency** is not architectural (it is backend-defined). Reference latencies on the CPU backend and simulated
  latencies per preset are in docs/PHASE11 and `tools/void_sim/sim.py`; the RTL `VQMV` tile needs
  `ceil(rows/4) × groups + 3` cycles (docs/HARDWARE_DESIGN.md).

## 2. File format (little endian)
```
vzx_header   magic "ZXX0" (0x3058585A), version (0 or 1), n_regs, n_weights, n_insts, n_str_bytes, in_reg,
             out_reg, topk, reserved[7]                                                        (64 bytes)
string table n_str_bytes, NUL-terminated names
vzx_reg      [n_regs]   dtype u8 (0 F32, 1 I32), rows u8, place u8, pad, rows_fixed u32, cols u32, name u32 (16 B)
vzx_weight   [n_weights] kind (0 tensor, 1 expert set), name, n_suffix, suffix[4], layer               (32 B)
vzx_inst     [n_insts]  op u8, flags u8, pad u16, o[6] u16 (0xFFFF = none), imm[4] u32                 (24 B)
```
Register rows kinds: `FIXED` (rows_fixed), `T` (tokens of the run), `TK` (T·topk), `N` (rows routed to the current
expert; region registers only), `OUT` (T or 1, chosen per run).
Program layout: main program ending with `END`, followed by the bodies of the dispatch regions.

## 3. Instructions
| Op | Name | Operands | Immediates | Semantics | Memory effects |
|---|---|---|---|---|---|
| 0 | END | — | — | end of the main program | — |
| 1 | EMB | a (F32 [T][d]), b ids (I32 [T]) | imm0 weight | `a[t] = W[ids[t]]` (dequantised row) | reads W rows; writes a |
| 2 | NORM | a, b (F32, same shape) | imm0 weight or −1, imm1 kind (0 RMS, 1 LayerNorm no affine), imm2..3 eps (f64) | per row | writes a |
| 3 | QMV | a, b (F32) | imm0 weight (bit 15: expert-relative), flag LAST | `a = b Wᵀ` (Q4G64 / Q8G64 / F32 kernels); LAST: only the last row | reads W; writes a |
| 4 | MAP | a, b, c (F32, same shape) | imm0 fn: ADD, SILU_MUL, COPY, MUL, SILU | element-wise | writes a |
| 5 | CLIP | a | imm0 c (f32 bits) | `a = clamp(a, −c, c)` | in place |
| 6 | ROPE | a | imm0 heads, imm1 dim (even), imm2..3 θ (f64) | rotary embedding at position pos + row | in place |
| 7 | KVW | b = k, c = v | imm0 layer | `KV[layer][pos+t] = (k[t], v[t])` | writes KV state |
| 8 | ATT | a, b = q | imm0 layer, imm1 heads, imm2 kv_heads, imm3 dim | causal attention over KV[layer][0..pos+t] | reads KV; writes a |
| 9 | ROUTE | a ids (I32 [T][k]), b weights, c logits | imm0 k, imm1 norm_topk | softmax + top-k | writes a, b |
| 10 | DSP | a out, b x, c ids, d w, e region-in, f region-out | imm0 expert set, imm1 region start, imm2 length, imm3 bit0 SwiGLU | for each selected expert: gather rows, run the region, scale by w, add rows in a fixed order | reads expert weights; writes a; region registers |
| 11 | BIAS | a | imm0 weight (F32 vector) | `a[t] += W` | in place |
| 12 | PF (v1) | a residual | imm0 layer | prefetch hint for layer imm0+lookahead's experts | none (may start I/O) |

## 4. Validity rules (enforced at load since Phase 17, `validate_tables` / `validate_insts`)
A program that violates any rule is **rejected with a reason**; nothing is executed.
* header: 1 ≤ n_regs ≤ 65534, 1 ≤ n_insts ≤ 2²², n_weights ≤ 2²⁰, n_str_bytes ≤ 64 MB, topk ≤ 256,
  in_reg/out_reg < n_regs, file size = exactly what the header announces; version ≤ VZX_VERSION_MAX.
* registers: dtype ∈ {F32, I32}, rows kind ≤ OUT, 1 ≤ cols ≤ 2²⁴, fixed rows 1…2²⁰, rows×cols < 2³¹, name in table.
* weights: kind ∈ {0, 1}, names in table; expert set: 1–4 suffixes, prefix contains exactly one `%d` and no other
  conversion (it is formatted), layer < 4096.
* instructions: opcode < 13 (`PF` only in v1 files); every register operand < n_regs and of the dtype / shape the
  operation needs; weight references valid (expert-relative only inside regions, valid suffix); region code uses
  only region registers and vice versa; KV layer < 4096; ROPE heads×dim = cols; ATT heads % kv_heads = 0 and
  heads×dim = cols; ROUTE k = topk and logits ≤ 256 experts; DSP region after `END`, non-empty, inside the program,
  no nested DSP / END / EMB / KVW / ATT / ROUTE / PF in regions; the main program ends with `END`.
* run time: EMB width = embedding width; NORM / BIAS weights are F32 vectors of the register width; token ids in
  [0, vocab); 1 ≤ T ≤ max_t; 0 ≤ pos and pos + T ≤ max_seq.

## 5. Versions and compatibility
* v0: opcodes 0–11. v1: v0 + `PF`. A v1 runtime runs every v0 program unchanged; a v0 file containing `PF` is
  rejected. Programs are written as v0 unless they use v1 opcodes (byte-identical to earlier compilers).
* Future opcodes (spec only, NOT IMPLEMENTED): see docs/PHASE11_ARCHITECTURE_SPEC.md.

## 6. Backends
| Backend | Status | Executes |
|---|---|---|
| CPU (`VZ_BK_CPU`) | COMPLETE — reference | everything |
| NDP (`VZ_BK_NDP`) | EMULATION (separate process, same CPU) | SwiGLU expert regions of `DSP`; rest on CPU |
| FPGA (`VZ_BK_FPGA`) | declared, **unavailable** (`vz_rt_set_backend` → −2 + reason) | — |
| HDL simulation (`tools/vz_hdl.py`) | RTL prototype, outside the runtime | integer part of `QMV` (Q4G64) |
A backend reports via `vz_rt_backend_info` which opcodes it executes; anything else falls back to the CPU reference.
No backend may report hardware execution when it ran on the CPU or in a simulator.

## 7. VZX-H v2 — hardware sequencer ISA (rtl/vz_engine2.sv, model tools/vz_a5.py `seq2_exec`)

Separate from VZX v0/v1 (the software runtime format). 128-bit instructions held in the engine's instruction memory
(2^IAW entries, IAW = 9 by default):

`[127:120] op  [119:112] sub  [111:96] len  [95:80] a  [79:64] b  [63:48] d  [47:32] s  [31:16] x0  [15:0] x1`

| op | name | operands |
|---|---|---|
| 0 | END | halt, done with err 0 |
| 1 | VPU | SIMD command `sub` on `len` words at a / b → d, scalar s (16-bit word addresses) |
| 2 | ATT | H4 per-row attention (kept for compatibility, 16-bit addresses) |
| 3 | ROUTE | MoE routing (H5): logits a, bias b, scale s, weights → d, ids → x0, scratch x1, `len` experts, k = sub[4:0] |
| 4 | COMB | MoE combine (H5) |
| 5 | NORM | RMSNorm as a fixed 6-command VPU sequence |
| 6 | ATTD | descriptor at word `a` (rtl/vz_attn2.sv: GQA, KV stride, 32-bit addresses) |
| 7 | QMVD | descriptor at word `a` (rtl/vz_qmv_unit.sv: Q4G64 weights streamed over AXI, optional expert index) |
| 8 | DMAD | descriptor at word `a`: dir, external byte address (32 bit), local word address (32 bit), words |
| 9 | VPUD | descriptor at word `a`: op, len, a, b, d, s, rows, stride (all 32 bit) |

### 7.1 Address width (A-item "VZX-H address width")
- **Instruction fields are 16 bit.** Ops 1–5 therefore address only the first 64 K words of the local memory.
- **Descriptor ops (6–9) carry 32-bit word addresses**, so any local memory size up to 2^32 words is addressable; the
  RTL parameter `AW` sets the implemented size (AW = 18 → 256 K words = 1 MiB in the OLMoE layer program). A descriptor
  itself must lie in the first 64 K words (its address is the 16-bit field `a`), and `a + 8 <= 2^AW` (error 15).
- **External addresses are 32-bit byte addresses** (AXI): 4 GiB per master. The weight image of one OLMoE layer
  (225.5 MiB) fits; a whole model does not have to, because the host / runtime re-bases the external window per layer.
  Wider external addresses (AXI 40/48-bit) are a parameter change of the AXI address ports — NOT IMPLEMENTED.
- **DMA local window:** rtl/vz_dma.sv has a 16-bit local address; the engine adds the upper bits
  (`loc & 0xFFFF0000`) so a DMAD may target any 64 K-word page, but one transfer must not cross a page (error 14).
- Errors are never silent: 9 illegal op, 10 parameter, 11 pc range, 12 host write while running / len > DMAX,
  13 QMV (+qmv_err), 14 DMA (+dma_err) or page crossing, 15 descriptor beyond memory.
