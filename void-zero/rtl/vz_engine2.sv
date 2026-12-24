// VOID ZERO RTL — A5: VZX-H v2 sequencer. Runs a whole transformer layer on the device: SIMD vector unit (A1),
// descriptor attention (A2), MoE routing / combine (H5), RMSNorm, QMV unit with weight streaming from external memory
// (A5) and an AXI DMA for fp32 data (H7). Model: tools/vz_a5.py seq2_exec (bit-exact).
//
// Instruction (128 bit, as rtl/vz_engine.sv): [127:120] op [119:112] sub [111:96] len [95:80] a [79:64] b [63:48] d
//   [47:32] s [31:16] x0 [15:0] x1
//   0 END   1 VPU   3 ROUTE   4 COMB   5 NORM       (unchanged semantics; 16-bit addresses: the first 64 K words)
//   2 ATT   (H4 per-row attention, kept for compatibility)
//   6 ATTD  a = descriptor (rtl/vz_attn2.sv: GQA, KV-cache stride, 32-bit addresses)
//   7 QMVD  a = descriptor (rtl/vz_qmv_unit.sv: Q4G64 weights streamed from AXI, exact activation quantisation,
//           optional expert index -> data-dependent weight address)
//   8 DMAD  a = descriptor: 0 flags (bit 0 dir: 0 ext -> local, 1 local -> ext; bit 1 indexed)  1 ext byte address
//           2 local word address  3 words  [indexed: 4 word address of an index i, 5 stride in bytes: the ext address
//           becomes word1 + i * word5 (low 32 bits) — a data-dependent row, e.g. the embedding row of a token]
//           (the local range must not cross a 64 K-word boundary: the DMA has a 16-bit local window). DMA unit: rtl/vz_dma_mo.sv
//           (DDW = 32, default) or rtl/vz_dma_w.sv (DDW = 256: 8 words per beat, A4 general DMA)
//           (up to 4 read bursts outstanding, A4; same ports and error semantics as rtl/vz_dma.sv)
//   9 VPUD  a = descriptor: 0 op 1 len 2 a 3 b 4 d 5 s 6 rows 7 stride   (any SIMD command, 32-bit addresses, MV / VM)
//  10 TOPKD a = descriptor: 0 scores 1 n 2 k 3 output 4 count  (A6, rtl/vz_topk_radix.sv: exact top-k, ascending
//           indices, lowest index first on ties - the Kimi DSA indexer selection over n > index_topk positions);
//           errors: n == 0 / k == 0 / a NaN score -> 10, an address range beyond the memory -> 15
// WIDE ADDRESSES: descriptors carry 32-bit word / byte addresses, so programs are not limited to 64 K words.
// Errors (err_code; the program halts, nothing is dropped silently): VPU codes 1..8 and 12, 9 illegal instruction,
//   10 attention / MoE parameter, 11 pc out of range, 12 host write while running (as rtl/vz_engine.sv; a VPU code 12
//   (len > DMAX) is reported as 12 too), 13 QMV unit error (qmv_err), 14 DMA error (dma_err) or a DMA local range
//   crossing 64 K words, 15 descriptor read beyond the memory.
/* verilator lint_off UNUSEDSIGNAL */
module vz_engine2 #(
    parameter int L    = 16,
    parameter int AW   = 18,
    parameter int DMAX = 2048,
    parameter int IAW  = 9,
    parameter int QACT_AW = 5,       // QMV activation groups 2**QACT_AW (K <= 64 * 2**QACT_AW); <= 7 (8-bit group count)
    parameter int QMW     = 1,       // QMV meta write width (rtl/vz_qmv_unit.sv MW: 1 or 8); results identical
    parameter int QWDW    = 256,     // QMV weight-port data width (rtl/vz_qmv_unit.sv WDW: 256 or 512); results identical
    parameter int QOUTS   = 4,
    parameter int QMX     = 0,       // Kimi / D2: QMVD MXFP4 weights (descriptor flags bit 1; rtl/vz_qmv_unit.sv MXF)
    parameter int VFP     = 0,       // A1: VPU microcode FMUL on the pipelined multiplier (rtl/vz_vpu_simd.sv FP)       // QMV outstanding AXI bursts (rtl/vz_qmv_unit.sv OUTS); results identical
    parameter int DDW     = 32,      // A4: general DMA data width. 32: rtl/vz_dma_mo.sv (unchanged default); 256 (64 / 128 /
                                     // 512): rtl/vz_dma_w.sv, WN = DDW / 32 words per beat written / read in one cycle
                                     // through the VPU memory's wide host port; same DMAD semantics and error codes
    parameter int MFS     = 0,       // A3: ROUTE mode 1 with the fused sigmoid pipeline (rtl/vz_moe.sv FSIG); same ids /
                                     // weights, scratch sigmoid / key words not written
    // VZP-1 (hardware/void_zero_processor): reduced QMV and SRAM-macro memories. Defaults = the unchanged engine.
    parameter int QLANES  = 16,      // QMV lanes (rtl/vz_qmv_unit.sv LANES)
    parameter int QBANK_AW = 12,     // QMV weight-bank words per lane 2**QBANK_AW (rtl/vz_qmv_unit.sv BANK_AW)
    parameter int QMEM    = 0,       // QMV tile memories: 0 flip-flops, 1 SRAM macros, 2 hybrid (rtl/vz_tile.sv MEM)
    parameter int QDIVW   = 0,       // QMV quantiser divider wait cycles (rtl/vz_qmv_unit.sv DIVW; 0 = original timing)
    parameter int XU      = 1,       // 1: ATT / ATTD attention, ROUTE / COMB MoE and TOPKD units present (unchanged).
                                     // 0 (VZP-1): the four units are not built; ops 2 3 4 6 10 halt with error 9
                                     // (illegal instruction in this build). VPU, VPUD, NORM, QMVD, DMAD are unchanged
    parameter int IMEM    = 0        // program memory: 0 flip-flop array (unchanged); 1 single-port SRAM macros
                                     // (hardware/void_zero_processor/rtl/sram/vz_sram_1p.sv; 2**IAW x 128 = 2 x 64x64 at
                                     // IAW 6). IMEM = 1 adds ONE cycle per fetched instruction (state FW: the macro's
                                     // read latency); instruction order and bits are unchanged
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          imem_we,
    input  logic [15:0]   imem_addr,
    input  logic [127:0]  imem_data,
    input  logic          h_we,
    input  logic [31:0]   h_wa,
    input  logic [31:0]   h_wd,
    input  logic [31:0]   h_ra,
    output logic [31:0]   h_rd,
    // R2 (multi-engine): two-word host write (h_w2: h_wd at h_wa, h_wd2 at h_wa + 1, one cycle) and the word after
    // h_rd (h_rd2 = memory[h_ra + 1]); only for DDW >= 64 (the VPU memory's wide host port, WW = DDW / 32 >= 2).
    // DDW = 32: h_w2 / h_wd2 are ignored (one word written) and h_rd2 = 0. Tie h_w2 = 0 for the old behaviour.
    input  logic          h_w2,
    input  logic [31:0]   h_wd2,
    output logic [31:0]   h_rd2,
    input  logic          start,
    input  logic [15:0]   start_pc,      // R2: first instruction of the run (resident programs); 0 = the old behaviour
    output logic          busy,
    output logic          done,
    output logic [3:0]    err_code,
    output logic [3:0]    qmv_err,
    output logic [2:0]    dma_err,
    output logic [15:0]   pc,
    output logic [31:0]   n_exec,
    output logic [31:0]   cycles,
    output logic [31:0]   vpu_cycles,
    output logic [31:0]   qmv_cycles,
    output logic [31:0]   dma_cycles,
    output logic [31:0]   att_cycles,
    output logic [31:0]   qmv_beats,
    output logic [31:0]   qmv_max_outstanding,
    output logic          nonfinite,
    // AXI4 read master: weights (256-bit)
    output logic [31:0]   w_araddr,
    output logic [7:0]    w_arlen,
    output logic [2:0]    w_arsize,
    output logic [1:0]    w_arburst,
    output logic          w_arvalid,
    input  logic          w_arready,
    input  logic [QWDW-1:0] w_rdata,
    input  logic [1:0]    w_rresp,
    input  logic          w_rlast,
    input  logic          w_rvalid,
    output logic          w_rready,
    // AXI4 master: DMA (DDW bits; 32 by default)
    output logic [31:0]   d_araddr,
    output logic [7:0]    d_arlen,
    output logic [2:0]    d_arsize,
    output logic [1:0]    d_arburst,
    output logic          d_arvalid,
    input  logic          d_arready,
    input  logic [DDW-1:0] d_rdata,
    input  logic [1:0]    d_rresp,
    input  logic          d_rlast,
    input  logic          d_rvalid,
    output logic          d_rready,
    output logic [31:0]   d_awaddr,
    output logic [7:0]    d_awlen,
    output logic [2:0]    d_awsize,
    output logic [1:0]    d_awburst,
    output logic          d_awvalid,
    input  logic          d_awready,
    output logic [DDW-1:0] d_wdata,
    output logic [DDW/8-1:0] d_wstrb,
    output logic          d_wlast,
    output logic          d_wvalid,
    input  logic          d_wready,
    input  logic [1:0]    d_bresp,
    input  logic          d_bvalid,
    output logic          d_bready,
    // memory test bus (VZP-1 MBIST): QMV tile SRAMs (QMEM != 0) and the program memory SRAM (IMEM = 1); tie tst_i to 0
    // when unused. tst_o: a test read mismatched in the previous cycle (hardware/void_zero_processor/rtl/sram/vz_sram_1p.sv)
    input  logic [15:0]   tst_i,
    output logic          tst_o
);
    localparam int IM = 1 << IAW;
    localparam int N  = 1 << AW;
    logic         im_we, t_im, t_q;
    logic [127:0] im_q;                              // IMEM = 1: macro output, valid in the cycle after FE
    assign im_we = imem_we && !busy && imem_addr < 16'(IM);
    generate if (IMEM == 0) begin : g_imem_ff
        logic [127:0] imem [0:IM-1];
        always_ff @(posedge clk) if (im_we) imem[imem_addr[IAW-1:0]] <= imem_data;
        assign im_q = imem[pc[IAW-1:0]];             // combinational read in FE (original behaviour)
        assign t_im = 1'b0;
    end else begin : g_imem_sram
        // single port: the host writes only while idle (im_we needs !busy); while running the macro reads pc every
        // cycle. pc is stable in FE, so the word read at the end of FE is the instruction at pc, used in FW.
        vz_sram_1p #(.DEPTH(IM), .WIDTH(128)) u_imem(.clk(clk), .en(1'b1), .we(im_we),
            .addr(im_we ? imem_addr[IAW-1:0] : pc[IAW-1:0]), .din(imem_data), .bm({128{1'b1}}), .dout(im_q),
            .tst_i(tst_i), .tst_o(t_im));
    end endgenerate
    assign tst_o = t_im || t_q;

    // ---------------------------------------------------------------- SIMD VPU
    logic        v_valid, v_ready, v_done, v_derr, v_we, v_clr, v_busy, v_nf;
    logic [31:0] v_last, v_tot;
    logic [4:0]  v_op;
    logic [15:0] v_len, v_rows, v_stride;
    logic [31:0] v_a, v_b, v_d, v_s, v_wa, v_ra, v_wd, v_rd, v_rd2;
    localparam int DWN = DDW / 32;                  // words per DMA beat
    logic [4:0]  v_wcnt;
    logic [DDW-1:0] v_wwide, v_rwide;
    logic        e_nf;
    logic [3:0]  v_err;
    vz_vpu_simd #(.L(L), .AW(AW), .DMAX(DMAX), .FP(VFP), .WW(DWN)) vpu(.clk(clk), .rst_n(rst_n), .cmd_valid(v_valid), .cmd_ready(v_ready),
        .cmd_op(v_op), .cmd_len(v_len), .cmd_a(v_a), .cmd_b(v_b), .cmd_d(v_d), .cmd_s(v_s), .cmd_rows(v_rows),
        .cmd_stride(v_stride), .done(v_done), .done_err(v_derr), .busy(v_busy), .stall(1'b0), .wr_en(v_we),
        .wr_addr(v_wa), .wr_data(v_wd), .rd_addr(v_ra), .rd_data(v_rd), .rd2_data(v_rd2), .wr_cnt(v_wcnt), .wr_wide(v_wwide),
        .rd_wide(v_rwide), .err_code(v_err), .err_clr(v_clr),
        .nonfinite(v_nf), .last_cycles(v_last), .total_cycles(v_tot));
    assign vpu_cycles = v_tot;
    assign nonfinite  = v_nf | e_nf;

    // ---------------------------------------------------------------- instruction fields
    logic [127:0] ins;
    logic [7:0]   f_op, f_sub;
    logic [15:0]  f_len, f_a, f_b, f_d, f_s, f_x0, f_x1;
    assign {f_op, f_sub, f_len, f_a, f_b, f_d, f_s, f_x0, f_x1} = ins;

    // ---------------------------------------------------------------- H4 attention (compat), A2 attention, H5 MoE
    logic        a_start, a_busy, a_done, a_valid;
    logic [3:0]  a_err;
    logic [4:0]  a_op;
    logic [15:0] a_len, a_a, a_b, a_d, a_s;
    logic        t_start, t_busy, t_done, t_valid;
    logic [3:0]  t_err;
    logic [4:0]  t_op;
    logic [15:0] t_len, t_rows, t_stride;
    logic [31:0] t_a, t_b, t_d, t_s, t_ra;
    logic        e_route, e_comb, e_busy, e_done, e_valid, e_we;
    logic [3:0]  e_err;
    logic [4:0]  e_op;
    logic [15:0] e_len, e_a, e_b, e_d, e_s, e_wa, e_ra;
    logic [31:0] e_wd;
    logic        k_start, k_busy, k_done, k_we;
    logic [3:0]  k_e;
    logic [31:0] k_wa, k_wd, k_ra, k_np;
    generate if (XU != 0) begin : g_xu
    vz_attn attn(.clk(clk), .rst_n(rst_n), .start(a_start), .q(f_a), .k(f_b), .v(f_x0), .n(f_len), .dd(f_x1), .out(f_d),
        .scale(f_s), .busy(a_busy), .done(a_done), .err(a_err), .m_valid(a_valid), .m_ready(v_ready), .m_op(a_op),
        .m_len(a_len), .m_a(a_a), .m_b(a_b), .m_d(a_d), .m_s(a_s), .m_done(v_done), .m_err(v_derr), .m_code(v_err));

    vz_attn2 attn2(.clk(clk), .rst_n(rst_n), .start(t_start), .desc(32'(f_a)), .busy(t_busy), .done(t_done), .err(t_err),
        .mem_ra(t_ra), .mem_rd(v_rd), .m_valid(t_valid), .m_ready(v_ready), .m_op(t_op), .m_len(t_len), .m_rows(t_rows),
        .m_stride(t_stride), .m_a(t_a), .m_b(t_b), .m_d(t_d), .m_s(t_s), .m_done(v_done), .m_err(v_derr), .m_code(v_err));

    vz_moe #(.FSIG(MFS)) moe(.clk(clk), .rst_n(rst_n), .start_route(e_route), .start_comb(e_comb), .logits(f_a), .bias(f_b), .scale(f_s),
        .wout(f_d), .idout(f_x0), .scr(f_x1), .y(f_a), .wts(f_b), .out(f_d), .ne(f_len[10:0]), .kk(f_sub[4:0]),
        .mode(f_sub[6]), .no_renorm(f_sub[7]), .dd(f_len), .busy(e_busy), .done(e_done), .err(e_err),
        .m_valid(e_valid), .m_ready(v_ready), .m_op(e_op), .m_len(e_len), .m_a(e_a), .m_b(e_b), .m_d(e_d), .m_s(e_s),
        .m_done(v_done), .m_err(v_derr), .m_code(v_err), .mem_we(e_we), .mem_wa(e_wa), .mem_wd(e_wd), .mem_ra(e_ra),
        .mem_rd(v_rd), .mem_rd2(v_rd2), .nonfinite(e_nf), .nf_clr(v_clr));
    vz_topk_radix #(.AW(AW)) topk(.clk(clk), .rst_n(rst_n), .start(k_start), .desc(32'(f_a)), .busy(k_busy),
        .done(k_done), .err(k_e), .mem_we(k_we), .mem_wa(k_wa), .mem_wd(k_wd), .mem_ra(k_ra), .mem_rd(v_rd),
        .n_passes(k_np));
    end else begin : g_no_xu                        // VZP-1: units not built, outputs idle
        assign {a_busy, a_done, a_err, a_valid, a_op, a_len, a_a, a_b, a_d, a_s} = '0;
        assign {t_busy, t_done, t_err, t_valid, t_op, t_len, t_rows, t_stride, t_a, t_b, t_d, t_s, t_ra} = '0;
        assign {e_busy, e_done, e_err, e_valid, e_op, e_len, e_a, e_b, e_d, e_s, e_we, e_wa, e_wd, e_ra, e_nf} = '0;
        assign {k_busy, k_done, k_e, k_we, k_wa, k_wd, k_ra, k_np} = '0;
    end endgenerate

    // ---------------------------------------------------------------- QMV unit
    logic        q_start, q_busy, q_done, q_we;
    logic [3:0]  q_e;
    logic [31:0] q_wa, q_wd, q_ra, q_tc;
    vz_qmv_unit #(.ACT_AW(QACT_AW), .MW(QMW), .WDW(QWDW), .OUTS(QOUTS), .MXF(QMX), .LANES(QLANES), .BANK_AW(QBANK_AW),
                  .MEM(QMEM), .DIVW(QDIVW)) qmv(.clk(clk), .rst_n(rst_n), .start(q_start), .desc(32'(f_a)), .busy(q_busy), .done(q_done), .err(q_e),
        .mem_we(q_we), .mem_wa(q_wa), .mem_wd(q_wd), .mem_ra(q_ra), .mem_rd(v_rd), .m_araddr(w_araddr), .m_arlen(w_arlen),
        .m_arsize(w_arsize), .m_arburst(w_arburst), .m_arvalid(w_arvalid), .m_arready(w_arready), .m_rdata(w_rdata),
        .m_rresp(w_rresp), .m_rlast(w_rlast), .m_rvalid(w_rvalid), .m_rready(w_rready), .n_beats(qmv_beats),
        .max_outstanding(qmv_max_outstanding), .tile_cycles(q_tc), .tst_i(tst_i), .tst_o(t_q));

    // ---------------------------------------------------------------- top-k unit (A6, TOPKD): in g_xu above

    // ---------------------------------------------------------------- DMA
    logic        d_start, d_busy, d_done, d_dir, dl_we;
    logic [2:0]  d_e;
    logic [31:0] d_ext;
    logic [15:0] d_loc, d_len, d_moved, dl_wa, dl_ra;
    logic [31:0] dl_wd, d_nb, d_hi;
    logic [4:0]  dl_wcnt;
    logic [DDW-1:0] dl_wdw;
    generate if (DDW == 32) begin : g_dma32
        assign dl_wcnt = 5'd1;
        assign dl_wdw  = DDW'(dl_wd);
        vz_dma_mo #(.OUTS(4), .MAXB(16), .LAW(16)) dma(.clk(clk), .rst_n(rst_n), .start(d_start), .dir(d_dir), .ext(d_ext), .loc(d_loc),
            .len(d_len), .busy(d_busy), .done(d_done), .err(d_e), .moved(d_moved), .n_bursts(d_nb), .l_we(dl_we),
            .l_wa(dl_wa), .l_wd(dl_wd), .l_ra(dl_ra), .l_rd(v_rd), .m_araddr(d_araddr), .m_arlen(d_arlen),
            .m_arsize(d_arsize), .m_arburst(d_arburst), .m_arvalid(d_arvalid), .m_arready(d_arready), .m_rdata(d_rdata),
            .m_rresp(d_rresp), .m_rlast(d_rlast), .m_rvalid(d_rvalid), .m_rready(d_rready), .m_awaddr(d_awaddr),
            .m_awlen(d_awlen), .m_awsize(d_awsize), .m_awburst(d_awburst), .m_awvalid(d_awvalid), .m_awready(d_awready),
            .m_wdata(d_wdata), .m_wstrb(d_wstrb), .m_wlast(d_wlast), .m_wvalid(d_wvalid), .m_wready(d_wready),
            .m_bresp(d_bresp), .m_bvalid(d_bvalid), .m_bready(d_bready));
    end else begin : g_dmaw
        assign dl_wd = dl_wdw[31:0];
        vz_dma_w #(.OUTS(8), .MAXB(16), .LAW(16), .DW(DDW)) dma(.clk(clk), .rst_n(rst_n), .start(d_start), .dir(d_dir),
            .ext(d_ext), .loc(d_loc), .len(d_len), .busy(d_busy), .done(d_done), .err(d_e), .moved(d_moved),
            .n_bursts(d_nb), .l_we(dl_we), .l_wa(dl_wa), .l_wcnt(dl_wcnt), .l_wd(dl_wdw), .l_ra(dl_ra), .l_rd(v_rwide),
            .m_araddr(d_araddr), .m_arlen(d_arlen), .m_arsize(d_arsize), .m_arburst(d_arburst), .m_arvalid(d_arvalid),
            .m_arready(d_arready), .m_rdata(d_rdata), .m_rresp(d_rresp), .m_rlast(d_rlast), .m_rvalid(d_rvalid),
            .m_rready(d_rready), .m_awaddr(d_awaddr), .m_awlen(d_awlen), .m_awsize(d_awsize), .m_awburst(d_awburst),
            .m_awvalid(d_awvalid), .m_awready(d_awready), .m_wdata(d_wdata), .m_wstrb(d_wstrb), .m_wlast(d_wlast),
            .m_wvalid(d_wvalid), .m_wready(d_wready), .m_bresp(d_bresp), .m_bvalid(d_bvalid), .m_bready(d_bready));
    end endgenerate

    // ---------------------------------------------------------------- sequencer-issued VPU commands (VPU / NORM / VPUD)
    logic        s_valid, is_norm, is_vpud;
    logic [4:0]  s_op;
    logic [15:0] s_len, s_rows, s_stride;
    logic [31:0] s_a, s_b, s_d, s_s;
    logic [2:0]  nidx;
    logic [31:0] DP [0:7];                          // descriptor words (VPUD / DMAD)
    logic [3:0]  dri;
    logic        drv, rd_desc;
    always_comb begin
        s_op = f_sub[4:0]; s_len = f_len; s_a = 32'(f_a); s_b = 32'(f_b); s_d = 32'(f_d); s_s = 32'(f_s);
        s_rows = '0; s_stride = '0;
        if (is_vpud) begin
            s_op = DP[0][4:0]; s_len = DP[1][15:0]; s_a = DP[2]; s_b = DP[3]; s_d = DP[4]; s_s = DP[5];
            s_rows = DP[6][15:0]; s_stride = DP[7][15:0];
        end else if (is_norm)
            case (nidx)
                3'd0: begin s_op = 5'd14; s_a = 32'(f_a); s_b = '0; s_d = 32'(f_x1); s_s = '0; end
                3'd1: begin s_op = 5'd2;  s_len = 16'd1; s_a = 32'(f_x1); s_b = '0; s_d = 32'(f_x1); s_s = 32'(f_x0); end
                3'd2: begin s_op = 5'd3;  s_len = 16'd1; s_a = 32'(f_x1); s_b = '0; s_d = 32'(f_x1); s_s = 32'(f_s); end
                3'd3: begin s_op = 5'd8;  s_len = 16'd1; s_a = 32'(f_x1); s_b = '0; s_d = 32'(f_x1); s_s = '0; end
                3'd4: begin s_op = 5'd2;  s_a = 32'(f_a); s_b = '0; s_d = 32'(f_d); s_s = 32'(f_x1); end
                default: begin s_op = 5'd1; s_a = 32'(f_d); s_b = 32'(f_b); s_d = 32'(f_d); s_s = '0; end
            endcase
    end

    // ---------------------------------------------------------------- VPU command / memory port multiplexing
    always_comb begin
        v_valid = s_valid; v_op = s_op; v_len = s_len; v_a = s_a; v_b = s_b; v_d = s_d; v_s = s_s;
        v_rows = s_rows; v_stride = s_stride;
        if (a_busy) begin v_valid = a_valid; v_op = a_op; v_len = a_len; v_a = 32'(a_a); v_b = 32'(a_b); v_d = 32'(a_d);
                          v_s = 32'(a_s); v_rows = '0; v_stride = '0; end
        if (t_busy) begin v_valid = t_valid; v_op = t_op; v_len = t_len; v_a = t_a; v_b = t_b; v_d = t_d; v_s = t_s;
                          v_rows = t_rows; v_stride = t_stride; end
        if (e_busy) begin v_valid = e_valid; v_op = e_op; v_len = e_len; v_a = 32'(e_a); v_b = 32'(e_b); v_d = 32'(e_d);
                          v_s = 32'(e_s); v_rows = '0; v_stride = '0; end
        v_we = h_we && !busy; v_wa = h_wa; v_wd = h_wd; v_ra = h_ra;
        v_wcnt = (h_w2 && DWN > 1) ? 5'd2 : 5'd1;
        if (rd_desc)     v_ra = 32'(f_a) + 32'(dri);
        if (st == DIX)   v_ra = DP[4];
        if (t_busy)      v_ra = t_ra;
        if (e_busy)      begin v_we = e_we; v_wa = 32'(e_wa); v_wd = e_wd; v_ra = 32'(e_ra); end
        if (q_busy)      begin v_we = q_we; v_wa = q_wa; v_wd = q_wd; v_ra = q_ra; end
        if (k_busy)      begin v_we = k_we; v_wa = k_wa; v_wd = k_wd; v_ra = k_ra; end
        if (d_busy)      begin v_we = dl_we; v_wa = d_hi + 32'(dl_wa); v_wd = dl_wd; v_ra = d_hi + 32'(dl_ra);
                               v_wcnt = dl_wcnt; end
        v_wwide = DDW'({h_wd2, v_wd});              // single-word writers: word 0 (v_wcnt = 1); host 2-word write: word 1
        if (d_busy) v_wwide = dl_wdw;
    end
    assign h_rd = v_rd;
    generate if (DWN > 1) begin : g_hrd2
        assign h_rd2 = v_rwide[63:32];
    end else begin : g_hrd2n
        assign h_rd2 = '0;
    end endgenerate

    // ---------------------------------------------------------------- sequencer FSM
    localparam logic [3:0] I = 4'd0, FE = 4'd1, DE = 4'd2, ISS = 4'd3, WV = 4'd4, WE = 4'd5, HALT = 4'd6, DRD = 4'd7,
                           DGO = 4'd8, WQ = 4'd9, WD = 4'd10, DIX = 4'd11, DIX2 = 4'd12, WK = 4'd13,
                           FW = 4'd14;      // IMEM = 1 only: wait for the program-memory macro
    logic [3:0] st;
    logic [7:0] dop;                                // instruction that requested the descriptor read
    logic [31:0] c0;
    assign busy = (st != I);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; pc <= '0; ins <= '0; done <= 1'b0; err_code <= '0; qmv_err <= '0; dma_err <= '0; n_exec <= '0;
            cycles <= '0; qmv_cycles <= '0; dma_cycles <= '0; att_cycles <= '0;
            s_valid <= 1'b0; a_start <= 1'b0; t_start <= 1'b0; e_route <= 1'b0; e_comb <= 1'b0; q_start <= 1'b0;
            d_start <= 1'b0; k_start <= 1'b0; v_clr <= 1'b0; nidx <= '0; is_norm <= 1'b0; is_vpud <= 1'b0; dri <= '0; drv <= 1'b0;
            rd_desc <= 1'b0; dop <= '0; d_dir <= 1'b0; d_ext <= '0; d_loc <= '0; d_len <= '0; d_hi <= '0; c0 <= '0;
            for (int k = 0; k < 8; k++) DP[k] <= '0;
        end else begin
            done <= 1'b0; a_start <= 1'b0; t_start <= 1'b0; e_route <= 1'b0; e_comb <= 1'b0; q_start <= 1'b0;
            d_start <= 1'b0; k_start <= 1'b0; v_clr <= 1'b0;
            if (busy) cycles <= cycles + 32'd1;
            if (q_busy) qmv_cycles <= qmv_cycles + 32'd1;
            if (d_busy) dma_cycles <= dma_cycles + 32'd1;
            if (t_busy) att_cycles <= att_cycles + 32'd1;
            if (h_we && busy && st != HALT) err_code <= 4'd12;
            case (st)
                I: if (start) begin
                    pc <= start_pc; err_code <= '0; qmv_err <= '0; dma_err <= '0; n_exec <= '0; cycles <= '0;
                    qmv_cycles <= '0; dma_cycles <= '0; att_cycles <= '0; st <= FE;
                end
                FE: begin
                    if (pc >= 16'(IM)) begin err_code <= 4'd11; st <= HALT; end
                    else if (IMEM == 0) begin ins <= im_q; st <= DE; end
                    else st <= FW;
                end
                FW: begin ins <= im_q; st <= DE; end
                DE: begin
                    n_exec <= n_exec + 32'd1;
                    is_norm <= 1'b0; is_vpud <= 1'b0; nidx <= '0; dop <= f_op;
                    if (XU == 0 && (f_op == 8'd2 || f_op == 8'd3 || f_op == 8'd4 || f_op == 8'd6 || f_op == 8'd10)) begin
                        err_code <= 4'd9; st <= HALT;       // unit not built in this configuration
                    end else
                    case (f_op)
                        8'd0: st <= HALT;
                        8'd1: begin s_valid <= 1'b1; st <= ISS; end
                        8'd5: begin is_norm <= 1'b1; s_valid <= 1'b1; st <= ISS; end
                        8'd2: begin a_start <= 1'b1; st <= WE; end
                        8'd3: if (f_len == 16'd0 || f_len > 16'd1024 || f_sub[5]) begin err_code <= 4'd10; st <= HALT; end
                              else begin e_route <= 1'b1; st <= WE; end
                        8'd4: if (f_sub == 8'd0 || f_sub > 8'd31) begin err_code <= 4'd10; st <= HALT; end
                              else begin e_comb <= 1'b1; st <= WE; end
                        8'd6: begin t_start <= 1'b1; st <= WE; end
                        8'd7: begin q_start <= 1'b1; st <= WQ; end
                        8'd10: begin k_start <= 1'b1; st <= WK; end
                        8'd8, 8'd9: begin
                            if (32'(f_a) + 32'd8 > 32'(N)) begin err_code <= 4'd15; st <= HALT; end
                            else begin dri <= '0; drv <= 1'b0; rd_desc <= 1'b1; st <= DRD; end
                        end
                        default: begin err_code <= 4'd9; st <= HALT; end
                    endcase
                end
                DRD: begin                                  // 8 descriptor words, read latency 1
                    drv <= (dri < 4'd8);
                    if (drv) DP[3'(dri - 4'd1)] <= v_rd;
                    if (dri < 4'd8) dri <= dri + 4'd1;
                    else if (!drv) begin rd_desc <= 1'b0; st <= DGO; end
                end
                DGO: begin
                    if (dop == 8'd9) begin is_vpud <= 1'b1; s_valid <= 1'b1; st <= ISS; end
                    else begin                              // DMAD
                        if (DP[3] == 32'd0 || DP[3] > 32'hFFFF || (DP[2] & 32'hFFFF) + DP[3] > 32'h10000 ||
                            DP[2] + DP[3] > 32'(N)) begin err_code <= 4'd14; st <= HALT; end
                        else if (DP[0][1]) begin                  // indexed: read the index word first
                            if (DP[4] >= 32'(N)) begin err_code <= 4'd15; st <= HALT; end
                            else st <= DIX;
                        end else begin
                            d_dir <= DP[0][0]; d_ext <= DP[1]; d_loc <= DP[2][15:0]; d_len <= DP[3][15:0];
                            d_hi <= DP[2] & 32'hFFFF0000; d_start <= 1'b1; st <= WD;
                        end
                    end
                end
                DIX: st <= DIX2;                            // index address on the memory port, read latency 1
                DIX2: begin
                    d_dir <= DP[0][0]; d_ext <= DP[1] + v_rd * DP[5]; d_loc <= DP[2][15:0]; d_len <= DP[3][15:0];
                    d_hi <= DP[2] & 32'hFFFF0000; d_start <= 1'b1; st <= WD;
                end
                ISS: if (v_ready) begin s_valid <= 1'b0; st <= WV; end
                WV: if (v_done) begin
                    if (v_derr) begin err_code <= v_err; v_clr <= 1'b1; st <= HALT; end
                    else if (is_norm && nidx != 3'd5) begin nidx <= nidx + 3'd1; s_valid <= 1'b1; st <= ISS; end
                    else begin pc <= pc + 16'd1; st <= FE; end
                end
                WE: if ((a_done || e_done || t_done) && !a_start && !e_route && !e_comb && !t_start) begin
                    if (a_done && a_err != 4'd0) begin err_code <= a_err; v_clr <= 1'b1; st <= HALT; end
                    else if (t_done && t_err != 4'd0) begin err_code <= t_err; v_clr <= 1'b1; st <= HALT; end
                    else if (e_done && e_err != 4'd0) begin err_code <= e_err; v_clr <= 1'b1; st <= HALT; end
                    else begin pc <= pc + 16'd1; st <= FE; end
                end
                WQ: if (q_done && !q_start) begin
                    if (q_e != 4'd0) begin err_code <= 4'd13; qmv_err <= q_e; st <= HALT; end
                    else begin pc <= pc + 16'd1; st <= FE; end
                end
                WK: if (k_done && !k_start) begin
                    if (k_e == 4'd2) begin err_code <= 4'd15; st <= HALT; end
                    else if (k_e != 4'd0) begin err_code <= 4'd10; st <= HALT; end
                    else begin pc <= pc + 16'd1; st <= FE; end
                end
                WD: if (d_done && !d_start) begin
                    if (d_e != 3'd0) begin err_code <= 4'd14; dma_err <= d_e; st <= HALT; end
                    else begin pc <= pc + 16'd1; st <= FE; end
                end
                HALT: begin done <= 1'b1; st <= I; end
                default: st <= I;
            endcase
        end
    end
`ifdef FORMAL
    // A-item formal (rtl/formal/fv_engine2.ys): sequencer properties for ANY behaviour of the sub-units — the VPU,
    // attention, MoE, QMV and DMA instances are removed and their outputs left unconstrained, except the interface
    // contract below (proved for rtl/vz_vpu_simd.sv by rtl/formal/fv_vpu_simd.ys).
    logic       f_past, f_start, fq_ev, fd_ev, fk_ev, f_hwe;
    logic [3:0] f_st, f_err, f_qe, f_ke;
    logic [2:0] f_de;
    logic [15:0] f_pc;
    initial f_past = 1'b0;
    always_ff @(posedge clk) begin
        f_past <= 1'b1; f_st <= st; f_err <= err_code; f_pc <= pc; f_start <= start; f_hwe <= h_we;
        fq_ev <= (st == WQ && q_done && !q_start); f_qe <= q_e;
        fd_ev <= (st == WD && d_done && !d_start); f_de <= d_e;
        fk_ev <= (st == WK && k_done && !k_start); f_ke <= k_e;
    end
    always_comb begin
        assume (!(v_done && v_derr) || v_err != 4'd0);                 // contract: a VPU error carries a nonzero code
        assert (st <= WK || (IMEM != 0 && st == FW));                   // legal state
        assert (s_valid == (st == ISS));                                // a command is offered only while issuing
        assert (rd_desc == (st == DRD));
        assert ($onehot0({a_start, t_start, e_route, e_comb, q_start, d_start, k_start}));   // one unit at a time
        if (q_start) assert (st == WQ);
        if (d_start) assert (st == WD);
        if (k_start) assert (st == WK);
        if (a_start || t_start || e_route || e_comb) assert (st == WE);
        if (done) assert (st == I);                                     // done only when the sequencer is idle again
        if (busy && !e_busy && !q_busy && !d_busy && !k_busy) assert (!v_we);      // a host write never reaches memory while busy
        if (f_past && rst_n) begin
            // no silent dropping: a QMV / DMA error halts with its code, and the pc does not advance past it
            if (fq_ev && f_qe != 4'd0) assert (st == HALT && err_code == 4'd13 && qmv_err == f_qe && pc == f_pc);
            if (fd_ev && f_de != 3'd0) assert (st == HALT && err_code == 4'd14 && dma_err == f_de && pc == f_pc);
            if (fk_ev && f_ke != 4'd0) assert (st == HALT && err_code == (f_ke == 4'd2 ? 4'd15 : 4'd10) && pc == f_pc);
            // an error, once raised, stays until the next start
            if (f_err != 4'd0 && !(f_st == I && f_start)) assert (err_code != 4'd0);
            // a host write while running is always reported (code 12, or an earlier nonzero code is kept)
            if (f_hwe && f_st != I && f_st != HALT) assert (err_code != 4'd0);
            // done without an error only after END
            if (done && err_code == 4'd0) assert (dop == 8'd0);
        end
    end
`endif
endmodule
/* verilator lint_on UNUSEDSIGNAL */
