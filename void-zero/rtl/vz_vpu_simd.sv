// VOID ZERO RTL — A1 / A2: SIMD vector unit. L lanes (power of two, 2..16+) run the H3 VPU microcode in lock-step on
// an L-banked word memory, plus two fused, pipelined MAC operations for attention. Bit-exact model: tools/vz_simd.py.
//
// Memory: word w lives in bank w % L, row w / L. Every operand is a run of L consecutive words starting at ANY address:
// each bank computes its own row (rotation), so no alignment is required. Each bank has two ports (BRAM-friendly):
//   P0 read (operand A, q / K / V chunks, scalars, host read while idle)
//   P1 read (operand B) or write (results, host write while idle)
// Addresses are 32-bit word addresses (range-checked against 2^AW words; A-item: VZX-H address width).
// Commands (cmd_valid & cmd_ready; backpressure: cmd_ready is low while busy or stalled):
//   0..15  as rtl/vz_vpu.sv (ADD MUL SCALE ADDS EXP SIGMOID SILU SILU_MUL RSQRT RECIP AXPY SUM MAX DOT SUMSQ SUBS),
//          L elements per step; reductions: per-lane partials + pairwise tree (order differs from the scalar unit)
//   16 MV  d[j] = DOT(a[0:len], b + j*stride) * S            j < rows   (attention scores, one L-chunk per cycle)
//   17 VM  d[0:len] = sum_j a[j] * (b + j*stride)[0:len]                (attention output, one L-chunk per cycle)
//          MV / VM keep q or the accumulators in an on-chip buffer of DMAX words (len <= DMAX, else error 12).
// stall: while high the unit holds every register and memory port (an arbiter / memory backpressure input); the cycle
//   counters count only un-stalled cycles. The host port works only while idle. Errors as rtl/vz_vpu.sv (1..8) plus 12 (len > DMAX).
// Pipelines (HDL simulation cycles, no clock frequency claimed; fp_mul / fp_add are single-cycle functions):
//   MV: issue -> data -> mul -> add (lane accumulators) -> log2(L) tree stages -> scale -> write
//   VM: issue -> data -> mul -> add into the buffer; one extra issue cycle per row reads the weight a[j]
// Cycle counts: tools/vz_simd.py simd_cycles (checked against last_cycles for every command in the tests).
// FP = 1 (A1): the microcode FMUL runs on a per-lane 3-stage pipelined multiplier (rtl/vz_fmul_pipe.sv, bit-identical
//   to fp_mul); the sequencer holds the micro-PC until the product returns (FMUL = 4 cycles instead of 1; results
//   identical; cycle model simd_cycles(..., FP=1)). The point is a shorter critical path (fp_mul is the longest single-
//   cycle function); its frequency effect can only be measured after place-and-route (not claimed). FP = 0: unchanged.
/* verilator lint_off UNUSEDSIGNAL */
module vz_vpu_simd #(
    parameter int L    = 16,
    parameter int AW   = 12,
    parameter int DMAX = 256,
    parameter int FP   = 0,
    parameter int WW   = 1                     // host port width in words (A4 wide DMA): WW > 1 adds a WW-word write
                                               // (wr_cnt words from wr_addr, word i = wr_wide[32i +: 32]) and a WW-word
                                               // read (rd_wide: words rd_addr .. + WW-1); WW = 1: unchanged
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         cmd_valid,
    output logic         cmd_ready,
    input  logic [4:0]   cmd_op,
    input  logic [15:0]  cmd_len,
    input  logic [31:0]  cmd_a,
    input  logic [31:0]  cmd_b,
    input  logic [31:0]  cmd_d,
    input  logic [31:0]  cmd_s,
    input  logic [15:0]  cmd_rows,
    input  logic [15:0]  cmd_stride,
    output logic         done,
    output logic         done_err,
    output logic         busy,
    input  logic         stall,
    input  logic         wr_en,
    input  logic [31:0]  wr_addr,
    input  logic [31:0]  wr_data,
    input  logic [31:0]  rd_addr,
    output logic [31:0]  rd_data,              // valid the cycle after rd_addr (idle only)
    output logic [31:0]  rd2_data,             // word at wr_addr, the cycle after (idle, P1; a write returns the old word)
    input  logic [4:0]   wr_cnt,               // WW > 1: words written by a host write (1..WW); ignored for WW = 1
    input  logic [32*WW-1:0] wr_wide,          // WW > 1: write data (word 0 = wr_wide[31:0]); ignored for WW = 1
    output logic [32*WW-1:0] rd_wide,          // words rd_addr .. rd_addr + WW - 1, the cycle after (idle)
    output logic [3:0]   err_code,
    input  logic         err_clr,
    output logic         nonfinite,
    output logic [31:0]  last_cycles,
    output logic [31:0]  total_cycles
);
`include "vz_fp32.svh"
`include "vz_vpu_ucode.svh"
`include "vz_ualu.svh"

    localparam int N   = 1 << AW;
    localparam int LW  = $clog2(L);
    localparam int NR  = N / L;
    localparam int RAW = AW - LW;
    localparam int CM  = DMAX / L;
    localparam int CW  = (CM > 1) ? $clog2(CM) : 1;
    localparam logic [31:0] ZERO = 32'h0;

    localparam logic [3:0] S_IDLE = 4'd0, S_SRD = 4'd1, S_SLD = 4'd2, S_RD = 4'd3, S_LD = 4'd4, S_EX = 4'd5,
                           S_ST = 4'd6, S_TREE = 4'd7, S_RED = 4'd8, S_QRD = 4'd9, S_MV = 4'd10, S_VM = 4'd11,
                           S_WB = 4'd12, S_DONE = 4'd13;

    logic [3:0]  st;
    logic [4:0]  op;
    logic [15:0] n, rows, stride;
    logic [31:0] a, b, d, s;
    logic        red, ub, us;
    logic [16:0] nrow;                         // ceil(len / L)
    logic [15:0] r;                            // row (element-wise) / chunk counter
    logic [8:0]  upc;
    logic [31:0] cyc, Sreg;
    logic        en;
    assign en = !stall;

    // ================================================================ banked memory, ports P0 / P1
    logic [31:0] p0_x, p1_x;                   // start word address of the L-word run
    logic        p1_w;                         // P1 writes this cycle
    logic [16:0] p1_cnt;                       // words written (lanes 0 .. cnt-1)
    logic [31:0] p1_wd [0:L-1];                // lane data to write
    logic [LW-1:0] o0_q, o1_q;
    logic [31:0] bd0 [0:L-1], bd1 [0:L-1];     // registered bank outputs
    logic [31:0] rotA [0:L-1], rotB [0:L-1];   // lane i = word (x + i)

    genvar gl;
    generate for (gl = 0; gl < L; gl++) begin : bank
        logic [31:0] m [0:NR-1];
        logic [RAW-1:0] r0, r1;
        logic [LW-1:0]  li;                    // lane that maps to this bank on a write
        logic           we;
        /* verilator lint_off CMPCONST */
        always @* begin
            r0 = (LW'(gl) >= p0_x[LW-1:0]) ? p0_x[AW-1:LW] : RAW'(p0_x[AW-1:LW] + 1'b1);
            r1 = (LW'(gl) >= p1_x[LW-1:0]) ? p1_x[AW-1:LW] : RAW'(p1_x[AW-1:LW] + 1'b1);
            li = LW'(LW'(gl) - p1_x[LW-1:0]);
            we = p1_w && (17'(li) < p1_cnt);
        end
        /* verilator lint_on CMPCONST */
        always_ff @(posedge clk) begin
            if (en || st == S_IDLE) begin
                if (we) m[r1] <= p1_wd[li];
                bd0[gl] <= m[r0];
                bd1[gl] <= m[r1];
            end
        end
    end endgenerate
    always_ff @(posedge clk) if (en || st == S_IDLE) begin o0_q <= p0_x[LW-1:0]; o1_q <= p1_x[LW-1:0]; end
    always_comb for (int i = 0; i < L; i++) begin
        rotA[i] = bd0[LW'(o0_q + LW'(i))];
        rotB[i] = bd1[LW'(o1_q + LW'(i))];
    end
    assign rd_data  = rotA[0];
    assign rd2_data = rotB[0];                 // A3: second host read (P1 reads wr_addr every idle cycle anyway)
    always_comb for (int i = 0; i < WW; i++) rd_wide[32*i +: 32] = rotA[i];

    // ================================================================ command check
    logic [2:0]  pr;
    logic [32:0] a_end, b_end, d_end, kv_end;
    logic [3:0]  chk;
    logic        mxop;                         // MV / VM (ops 16, 17); op 20 (CLIP), 21 (TANH, A10) element-wise
    assign mxop = (cmd_op == 5'd16) || (cmd_op == 5'd17);
    always_comb begin
        pr     = (cmd_op == 5'd16) ? 3'b011 : (cmd_op == 5'd17) ? 3'b010 : uprop(cmd_op);
        kv_end = 33'(cmd_b) + 33'((32'(cmd_rows) - 32'd1) * 32'(cmd_stride)) + 33'(cmd_len);
        a_end  = 33'(cmd_a) + ((cmd_op == 5'd17) ? 33'(cmd_rows) : 33'(cmd_len));
        b_end  = mxop ? kv_end : 33'(cmd_b) + 33'(cmd_len);
        d_end  = 33'(cmd_d) + ((cmd_op == 5'd16) ? 33'(cmd_rows) : (pr[2] ? 33'd1 : 33'(cmd_len)));
        chk    = 4'd0;
        if (cmd_op > 5'd17 && cmd_op != 5'd20 && cmd_op != 5'd21 && cmd_op != 5'd22) chk = 4'd1;   // 20 CLIP, 21 TANH, 22 RELU
        else if (cmd_len == 16'd0 || (mxop && cmd_rows == 16'd0))   chk = 4'd2;
        else if (mxop && 32'(cmd_len) > 32'(DMAX))                 chk = 4'd12;
        else if (a_end > 33'(N))                                  chk = 4'd3;
        else if (pr[1] && b_end > 33'(N))                         chk = 4'd4;
        else if (d_end > 33'(N))                                  chk = 4'd5;
        else if (pr[0] && 33'(cmd_s) >= 33'(N))                   chk = 4'd6;
    end

    // ================================================================ lane datapath (microcode + shared mul / add)
    logic [19:0] uw;
    logic [3:0]  uop, ud;
    logic [5:0]  ua, ub6;
    assign uw = urom(upc);
    assign {uop, ud, ua, ub6} = uw;
    logic [31:0] R [0:L-1][0:15];
    logic        act [0:L-1];
    logic [31:0] Y [0:L-1];
    function automatic logic [31:0] fkey(input logic [31:0] x);
        fkey = x[31] ? ~x : (x | 32'h80000000);
    endfunction
    logic [31:0] OA [0:L-1], OB [0:L-1];
    always_comb for (int i = 0; i < L; i++) begin
        OA[i] = ua[5] ? ucon(ua[4:0]) : R[i][ua[3:0]];
        OB[i] = ub6[5] ? ucon(ub6[4:0]) : R[i][ub6[3:0]];
        Y[i]  = ua_alu(uop, OA[i], OB[i]);
    end
    // A1: pipelined microcode FMUL (FP = 1)
    logic        fm_busy, fm_go, fm_mul;
    logic        fm_v [0:L-1];
    logic [31:0] fm_y [0:L-1];
    assign fm_mul = (FP != 0) && (st == S_EX) && (uop == 4'd0);
    assign fm_go  = fm_mul && !fm_busy;
    genvar gf;
    generate for (gf = 0; gf < L; gf++) begin : g_fm
        if (FP != 0) begin : g_p
            vz_fmul_pipe u(.clk(clk), .rst_n(rst_n), .en(en), .vin(fm_go), .a(OA[gf]), .b(OB[gf]), .vout(fm_v[gf]),
                           .y(fm_y[gf]));
        end else begin : g_n
            assign fm_v[gf] = 1'b0; assign fm_y[gf] = '0;
        end
    end endgenerate

    // reduction tree stage (combinational; registered in S_TREE). Kept out of the clocked loop: Verilator 5.020 mis-evaluated
    // fp_add called inside that always_ff loop (reductions read 0), Icarus did not; this form is equivalent and simulates
    // identically on both.
    // Continuous assigns in generate blocks (not always_comb loops): Icarus makes an always_comb that writes an array
    // element by element sensitive to the whole array and loops forever in delta cycles (found by the final regression).
    logic [31:0] TRS [0:L/2-1];
    genvar gt;
    generate for (gt = 0; gt < L / 2; gt++) begin : g_trs
        assign TRS[gt] = (op == 5'd12) ? ((fkey(R[2*gt][4]) > fkey(R[2*gt+1][4])) ? R[2*gt][4] : R[2*gt+1][4])
                                       : fp_add(R[2*gt][4], R[2*gt+1][4]);
    end endgenerate

    // ================================================================ MV / VM pipelines
    logic [31:0] BUF [0:CM-1][0:L-1];
    // issue counters
    logic [15:0] ji;
    logic [31:0] rb;                      // row index, row base address (b + ji * stride)
    logic [CW-1:0] ci;
    logic        iss_done, vph;               // VM: vph = 0 -> next issue is the weight a[ji]
    // stage 1 (data arrives)
    logic        v1, k1, f1, l1;              // valid, kind (VM: 1 = V chunk), first row, last chunk
    logic [CW-1:0] c1;
    logic [15:0] j1;
    // stage 2 (product registered)
    logic        v2, f2, l2;
    logic [CW-1:0] c2;
    logic [15:0] j2;
    logic [31:0] P [0:L-1];
    logic        m2 [0:L-1];
    logic [31:0] ACC [0:L-1];
    // tree (MV)
    logic [31:0] T [0:LW][0:L-1];
    logic        tv [0:LW];
    logic [15:0] tj [0:LW];
    logic        yv;
    logic [15:0] yj;
    logic [31:0] ys;
    logic [31:0] Preg;
    logic        pipe_busy;
    // MAC datapath (combinational; registered by the S_MV / S_VM stages): L multipliers and L adders shared by MV and VM,
    // the MV tree and the scale multiplier. One function call per lane / node outside the clocked loops (see TRS).
    logic [31:0] PP [0:L-1], AB [0:L-1], AS [0:L-1], TT [0:LW][0:L-1], YS;
    genvar gm, gk;
    generate
        for (gm = 0; gm < L; gm++) begin : g_mac
            assign PP[gm] = (st == S_VM) ? fp_mul(Preg, rotA[gm]) : fp_mul(rotA[gm], BUF[c1][gm]);
            assign AB[gm] = (st == S_VM) ? (f2 ? ZERO : BUF[c2][gm]) : ((c2 == '0) ? ZERO : ACC[gm]);
            assign AS[gm] = m2[gm] ? fp_add(AB[gm], P[gm]) : AB[gm];
            assign TT[0][gm] = '0;
        end
        for (gk = 1; gk <= LW; gk++) begin : g_tt
            for (gm = 0; gm < L; gm++) begin : g_n
                if (gm < (L >> gk)) begin : g_add
                    assign TT[gk][gm] = fp_add(T[gk-1][2*gm], T[gk-1][2*gm+1]);
                end else begin : g_zero
                    assign TT[gk][gm] = '0;
                end
            end
        end
    endgenerate
    assign YS = fp_mul(T[LW][0], Sreg);
    always_comb begin
        pipe_busy = v1 || v2 || yv;
        for (int k = 0; k <= LW; k++) pipe_busy = pipe_busy || tv[k];
    end
    logic [CW-1:0] cl;                        // last chunk index
    assign cl = CW'(nrow - 17'd1);

    // ================================================================ port control (combinational)
    logic [31:0] e0;
    assign e0 = 32'(r) << LW;
    always_comb begin
        p0_x = rd_addr; p1_x = wr_addr; p1_w = 1'b0; p1_cnt = 17'd1;
        for (int i = 0; i < L; i++) p1_wd[i] = wr_data;
        case (st)
            S_IDLE: begin
                p1_w = wr_en && (wr_addr < 32'(N));
                if (WW > 1) begin
                    p1_w = wr_en && (33'(wr_addr) + 33'(wr_cnt) <= 33'(N));
                    p1_cnt = 17'(wr_cnt);
                    for (int i = 0; i < L; i++) p1_wd[i] = (i < WW) ? wr_wide[32*(i % WW) +: 32] : 32'h0;
                end
            end
            S_SRD:  p0_x = s;
            S_RD:   begin p0_x = a + e0; p1_x = b + e0; end
            S_ST:   begin
                p1_x = d + e0; p1_w = 1'b1; p1_cnt = 17'(n) - 17'(e0[15:0]);
                for (int i = 0; i < L; i++) p1_wd[i] = R[i][3];
            end
            S_RED:  begin p1_x = d; p1_w = 1'b1; p1_cnt = 17'd1; p1_wd[0] = R[0][4]; end
            S_QRD:  p0_x = a + 32'(ci) * 32'(L);
            S_MV:   begin
                p0_x = rb + 32'(ci) * 32'(L);
                p1_x = d + 32'(yj); p1_w = yv; p1_cnt = 17'd1; p1_wd[0] = ys;
            end
            S_VM:   p0_x = vph ? rb + 32'(ci) * 32'(L) : a + 32'(ji);
            S_WB:   begin
                p1_x = d + 32'(ci) * 32'(L); p1_w = 1'b1; p1_cnt = 17'(n) - 17'(16'(ci) * 16'(L));
                for (int i = 0; i < L; i++) p1_wd[i] = BUF[ci][i];
            end
            default: ;
        endcase
    end

    // ================================================================ control
    assign cmd_ready = (st == S_IDLE) && en;
    assign busy      = (st != S_IDLE);
    logic nf_st, nf_wb;
    always_comb begin
        nf_st = 1'b0; nf_wb = 1'b0;
        for (int i = 0; i < L; i++) begin
            if (act[i] && R[i][3][30:23] == 8'hFF) nf_st = 1'b1;
            if (17'(16'(ci) * 16'(L)) + 17'(i) < 17'(n) && BUF[ci][i][30:23] == 8'hFF) nf_wb = 1'b1;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; op <= '0; n <= '0; a <= '0; b <= '0; d <= '0; s <= '0; rows <= '0; stride <= '0;
            red <= 1'b0; ub <= 1'b0; us <= 1'b0; nrow <= '0; r <= '0; upc <= '0; Sreg <= '0; fm_busy <= 1'b0;
            done <= 1'b0; done_err <= 1'b0; err_code <= '0; nonfinite <= 1'b0;
            cyc <= '0; last_cycles <= '0; total_cycles <= '0;
            ji <= '0; rb <= '0; ci <= '0; iss_done <= 1'b0; vph <= 1'b0;
            v1 <= 1'b0; k1 <= 1'b0; f1 <= 1'b0; l1 <= 1'b0; c1 <= '0; j1 <= '0;
            v2 <= 1'b0; f2 <= 1'b0; l2 <= 1'b0; c2 <= '0; j2 <= '0; yv <= 1'b0; yj <= '0; ys <= '0; Preg <= '0;
            for (int k = 0; k <= LW; k++) begin tv[k] <= 1'b0; tj[k] <= '0; end
            for (int i = 0; i < L; i++) begin
                act[i] <= 1'b0; P[i] <= '0; m2[i] <= 1'b0; ACC[i] <= '0;
                for (int k = 0; k < 16; k++) R[i][k] <= '0;
            end
        end else begin
            // err_clr acknowledges: a done / done_err held by a stall is cleared with the code (A-item formal found
            // done_err visible with err_code 0 otherwise). With stall = 0 (rtl/vz_engine2.sv) behaviour is unchanged.
            if (err_clr) begin err_code <= '0; nonfinite <= 1'b0; done <= 1'b0; done_err <= 1'b0; end
            if (wr_en && st != S_IDLE)                 err_code <= 4'd7;     // checked during stalls too
            else if (wr_en && wr_addr >= 32'(N))       err_code <= 4'd8;
            else if (WW > 1 && wr_en && 33'(wr_addr) + 33'(wr_cnt) > 33'(N)) err_code <= 4'd8;   // wide write past the end
            if (en) begin
            done <= 1'b0; done_err <= 1'b0;
            if (busy) begin cyc <= cyc + 32'd1; total_cycles <= total_cycles + 32'd1; end
            case (st)
                S_IDLE: if (cmd_valid) begin
                    if (chk != 4'd0) begin
                        err_code <= chk; done <= 1'b1; done_err <= 1'b1;
                    end else begin
                        op <= cmd_op; n <= cmd_len; a <= cmd_a; b <= cmd_b; d <= cmd_d; s <= cmd_s;
                        rows <= cmd_rows; stride <= cmd_stride;
                        red <= pr[2]; ub <= pr[1]; us <= pr[0]; r <= '0;
                        nrow <= (17'(cmd_len) + 17'(L - 1)) >> LW;
                        for (int i = 0; i < L; i++) R[i][4] <= ucon(uinit(cmd_op));
                        cyc <= 32'd1; total_cycles <= total_cycles + 32'd1;
                        ji <= '0; rb <= cmd_b; ci <= '0; iss_done <= 1'b0; vph <= 1'b0;
                        v1 <= 1'b0; v2 <= 1'b0; yv <= 1'b0;
                        for (int k = 0; k <= LW; k++) tv[k] <= 1'b0;
                        st <= pr[0] ? S_SRD : (cmd_op == 5'd17) ? S_VM : S_RD;
                    end
                end
                S_SRD: st <= S_SLD;
                S_SLD: begin
                    Sreg <= rotA[0];
                    for (int i = 0; i < L; i++) R[i][2] <= rotA[0];
                    st <= (op == 5'd16) ? S_QRD : S_RD;
                end
                // ------------------------------------------------ element-wise / reductions
                S_RD: st <= S_LD;
                S_LD: begin
                    for (int i = 0; i < L; i++) begin
                        R[i][0] <= rotA[i];
                        R[i][1] <= ub ? rotB[i] : 32'h0;
                        act[i]  <= (17'(e0[15:0]) + 17'(i)) < 17'(n);
                    end
                    upc <= uentry(op);
                    st  <= S_EX;
                end
                S_EX: begin
                    if (uop == 4'd15) begin
                        if (!red) st <= S_ST;
                        else begin
                            r  <= r + 16'd1;
                            st <= (17'(r) + 17'd1 == nrow) ? S_TREE : S_RD;
                        end
                    end else if (fm_mul && !fm_v[0]) begin
                        fm_busy <= 1'b1;                     // product in the pipeline: hold upc
                    end else begin
                        for (int i = 0; i < L; i++) if (act[i]) R[i][ud] <= fm_mul ? fm_y[i] : Y[i];
                        upc <= upc + 9'd1;
                        fm_busy <= 1'b0;
                    end
                    if (uop == 4'd15 && red) upc <= '0;    // tree level counter
                end
                S_ST: begin
                    if (nf_st) nonfinite <= 1'b1;
                    r  <= r + 16'd1;
                    st <= (17'(r) + 17'd1 == nrow) ? S_DONE : S_RD;
                end
                S_TREE: begin
                    for (int tq = 0; tq < L / 2; tq++) R[tq][4] <= TRS[tq];
                    upc <= upc + 9'd1;
                    if (upc == 9'(LW - 1)) st <= S_RED;
                end
                S_RED: begin
                    if (R[0][4][30:23] == 8'hFF) nonfinite <= 1'b1;
                    st <= S_DONE;
                end
                // ------------------------------------------------ MV: load q into BUF
                S_QRD: begin
                    v1 <= !iss_done; c1 <= ci;
                    if (!iss_done) begin
                        if (ci == cl) begin iss_done <= 1'b1; end
                        else ci <= ci + 1'b1;
                    end
                    if (v1)
                        for (int i = 0; i < L; i++)
                            BUF[c1][i] <= (17'(16'(c1) * 16'(L)) + 17'(i) < 17'(n)) ? rotA[i] : 32'h0;
                    if (iss_done && !v1) begin
                        iss_done <= 1'b0; ci <= '0; ji <= '0; rb <= b; st <= S_MV;
                    end
                end
                // ------------------------------------------------ MV streaming
                S_MV: begin
                    // issue
                    v1 <= !iss_done; c1 <= ci; j1 <= ji; l1 <= (ci == cl);
                    if (!iss_done) begin
                        if (ci == cl) begin
                            ci <= '0; ji <= ji + 16'd1; rb <= rb + 32'(stride);
                            if (ji + 16'd1 == rows) iss_done <= 1'b1;
                        end else ci <= ci + 1'b1;
                    end
                    // stage 1 -> products
                    v2 <= v1; c2 <= c1; j2 <= j1; l2 <= l1;
                    for (int i = 0; i < L; i++) begin
                        P[i]  <= PP[i];
                        m2[i] <= (17'(16'(c1) * 16'(L)) + 17'(i)) < 17'(n);
                    end
                    // stage 2 -> lane accumulators, tree input
                    tv[0] <= v2 && l2; tj[0] <= j2;
                    if (v2)
                        for (int i = 0; i < L; i++) begin
                            ACC[i]  <= AS[i];
                            T[0][i] <= AS[i];
                        end
                    // tree stages
                    for (int k = 1; k <= LW; k++) begin
                        tv[k] <= tv[k-1]; tj[k] <= tj[k-1];
                        for (int i = 0; i < (L >> k); i++) T[k][i] <= TT[k][i];
                    end
                    // scale, then write (P1, combinational port control above)
                    yv <= tv[LW]; yj <= tj[LW]; ys <= YS;
                    if (yv && ys[30:23] == 8'hFF) nonfinite <= 1'b1;
                    if (iss_done && !pipe_busy) st <= S_DONE;
                end
                // ------------------------------------------------ VM streaming
                S_VM: begin
                    v1 <= !iss_done; k1 <= vph; c1 <= ci; f1 <= (ji == 16'd0);
                    if (!iss_done) begin
                        if (!vph) vph <= 1'b1;
                        else if (ci == cl) begin
                            ci <= '0; vph <= 1'b0; ji <= ji + 16'd1; rb <= rb + 32'(stride);
                            if (ji + 16'd1 == rows) iss_done <= 1'b1;
                        end else ci <= ci + 1'b1;
                    end
                    if (v1 && !k1) Preg <= rotA[0];
                    v2 <= v1 && k1; c2 <= c1; f2 <= f1;
                    for (int i = 0; i < L; i++) begin
                        P[i]  <= PP[i];
                        m2[i] <= (17'(16'(c1) * 16'(L)) + 17'(i)) < 17'(n);
                    end
                    if (v2)
                        for (int i = 0; i < L; i++) BUF[c2][i] <= AS[i];
                    if (iss_done && !v1 && !v2) begin ci <= '0; st <= S_WB; end
                end
                S_WB: begin
                    if (nf_wb) nonfinite <= 1'b1;
                    if (ci == cl) st <= S_DONE;
                    else ci <= ci + 1'b1;
                end
                S_DONE: begin
                    done <= 1'b1; last_cycles <= cyc + 32'd1; st <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
            end
        end
    end
`ifdef FORMAL
    // A-item formal (rtl/formal/fv_vpu_simd.ys, small parameters): control properties of the SIMD VPU.
    logic f_past, f_busy, f_done;
    initial f_past = 1'b0;
    always_ff @(posedge clk) begin f_past <= 1'b1; f_busy <= busy; f_done <= done && !done_err; end
    always_comb begin
        assert (st <= S_DONE);                                          // legal state
        if (done_err) assert (done && err_code != 4'd0);                // contract used by rtl/vz_engine2.sv's proof
        if (done) assert (st == S_IDLE);                                // done only on return to idle
        if (f_past && rst_n && done && !done_err) assert (f_busy || f_done);  // ends an accepted command (held by stall)
        if (st != S_IDLE) assert (n != 16'd0);                          // an accepted command has a length
    end
`endif
endmodule
/* verilator lint_on UNUSEDSIGNAL */
