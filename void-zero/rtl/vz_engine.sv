// VOID ZERO RTL — H6 hardware sequencer ("VZX-H"): fetches 128-bit instructions from an instruction memory and runs
// them on the VPU (H3), the attention engine (H4) and the MoE engine (H5). Model: tools/vz_vpu.py seq_exec.
//
// Instruction [127:120] op [119:112] sub [111:96] len [95:80] a [79:64] b [63:48] d [47:32] s [31:16] x0 [15:0] x1
//   0 END
//   1 VPU   sub = VPU op, len, a, b, d, s                         (one VPU command)
//   2 ATT   a = q, b = K, x0 = V, d = out, len = n, x1 = D, s = scale       (scratch n + 2 words at out + D)
//   3 ROUTE a = logits, b = bias, len = E (<= 1024), sub = k (1..31) | mode << 6 | no_renorm << 7, d = weights, x0 = ids,
//           x1 = scratch (2E + 2 words), s = scale
//   4 COMB  a = Y, b = weights, sub = k (1..31), len = D, d = out
//   5 NORM  RMSNorm: a = x, b = weight, d = out, len = D, s = eps, x0 = 1/D (fp32 constants in memory), x1 = scratch
// tools/vz_vpu.py translates a supported subset of a real VZX program (MAP / NORM / SROUTE ...) into VZX-H.
// Errors (err_code, the program halts; host memory writes while running are dropped):
//   VPU codes 1..8, 9 illegal instruction, 10 bad ATT / ROUTE / COMB parameters, 11 pc beyond the instruction memory,
//   12 host memory write while running.
// Host: imem_we / imem_addr / imem_data load the program while idle; h_* is the data memory port (idle only); start.
module vz_engine #(
    parameter int AW  = 12,
    parameter int IAW = 8
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          imem_we,
    input  logic [15:0]   imem_addr,
    input  logic [127:0]  imem_data,
    input  logic          h_we,
    input  logic [15:0]   h_wa,
    input  logic [31:0]   h_wd,
    input  logic [15:0]   h_ra,
    output logic [31:0]   h_rd,
    input  logic          start,
    output logic          busy,
    output logic          done,
    output logic [3:0]    err_code,
    output logic [15:0]   pc,
    output logic [31:0]   n_exec,
    output logic [31:0]   cycles,
    output logic [31:0]   vpu_cycles,           // cycles the VPU was busy (utilisation = vpu_cycles / cycles)
    output logic          nonfinite
);
    localparam int IM = 1 << IAW;
    logic [127:0] imem [0:IM-1];
    always_ff @(posedge clk) if (imem_we && !busy && imem_addr < 16'(IM)) imem[imem_addr[IAW-1:0]] <= imem_data;

    // ---------------------------------------------------------------- VPU and its masters
    logic        v_valid, v_ready, v_done, v_derr, v_we, v_clr;
    /* verilator lint_off UNUSEDSIGNAL */
    logic        v_busy;
    logic [31:0] v_last;
    logic        e_nf;                 // vz_moe FSIG ports (FSIG = 0 here): tied off / not used
    /* verilator lint_on UNUSEDSIGNAL */
    logic [4:0]  v_op;
    logic [15:0] v_len, v_a, v_b, v_d, v_s, v_wa, v_ra;
    logic [31:0] v_wd, v_rd;
    logic [3:0]  v_err;
    vz_vpu #(.AW(AW)) vpu(.clk(clk), .rst_n(rst_n), .cmd_valid(v_valid), .cmd_ready(v_ready), .cmd_op(v_op),
        .cmd_len(v_len), .cmd_a(v_a), .cmd_b(v_b), .cmd_d(v_d), .cmd_s(v_s), .done(v_done), .done_err(v_derr),
        .busy(v_busy), .wr_en(v_we), .wr_addr(v_wa), .wr_data(v_wd), .rd_addr(v_ra), .rd_data(v_rd),
        .err_code(v_err), .err_clr(v_clr), .nonfinite(nonfinite), .last_cycles(v_last), .total_cycles(vpu_cycles));

    // sequencer-issued command (VPU / NORM)
    logic        s_valid;
    logic [4:0]  s_op;
    logic [15:0] s_len, s_a, s_b, s_d, s_s;
    // attention
    logic        a_start, a_busy, a_done, a_valid;
    logic [3:0]  a_err;
    logic [4:0]  a_op;
    logic [15:0] a_len, a_a, a_b, a_d, a_s;
    // MoE
    logic        e_route, e_comb, e_busy, e_done, e_valid, e_we;
    logic [3:0]  e_err;
    logic [4:0]  e_op;
    logic [15:0] e_len, e_a, e_b, e_d, e_s, e_wa, e_ra;
    logic [31:0] e_wd;

    logic [127:0] ins;
    logic [7:0]   f_op, f_sub;
    logic [15:0]  f_len, f_a, f_b, f_d, f_s, f_x0, f_x1;
    assign {f_op, f_sub, f_len, f_a, f_b, f_d, f_s, f_x0, f_x1} = ins;

    vz_attn attn(.clk(clk), .rst_n(rst_n), .start(a_start), .q(f_a), .k(f_b), .v(f_x0), .n(f_len), .dd(f_x1), .out(f_d),
        .scale(f_s), .busy(a_busy), .done(a_done), .err(a_err), .m_valid(a_valid), .m_ready(v_ready), .m_op(a_op),
        .m_len(a_len), .m_a(a_a), .m_b(a_b), .m_d(a_d), .m_s(a_s), .m_done(v_done), .m_err(v_derr), .m_code(v_err));
    vz_moe moe(.clk(clk), .rst_n(rst_n), .start_route(e_route), .start_comb(e_comb), .logits(f_a), .bias(f_b), .scale(f_s),
        .wout(f_d), .idout(f_x0), .scr(f_x1), .y(f_a), .wts(f_b), .out(f_d), .ne(f_len[10:0]), .kk(f_sub[4:0]),
        .mode(f_sub[6]), .no_renorm(f_sub[7]), .dd(f_len), .busy(e_busy), .done(e_done), .err(e_err),
        .m_valid(e_valid), .m_ready(v_ready), .m_op(e_op), .m_len(e_len), .m_a(e_a), .m_b(e_b), .m_d(e_d), .m_s(e_s),
        .m_done(v_done), .m_err(v_derr), .m_code(v_err), .mem_we(e_we), .mem_wa(e_wa), .mem_wd(e_wd), .mem_ra(e_ra),
        .mem_rd(v_rd), .mem_rd2(32'd0), .nonfinite(e_nf), .nf_clr(1'b0));

    // command / memory port multiplexing: one owner at a time
    always_comb begin
        v_valid = s_valid; v_op = s_op; v_len = s_len; v_a = s_a; v_b = s_b; v_d = s_d; v_s = s_s;
        if (a_busy) begin v_valid = a_valid; v_op = a_op; v_len = a_len; v_a = a_a; v_b = a_b; v_d = a_d; v_s = a_s; end
        if (e_busy) begin v_valid = e_valid; v_op = e_op; v_len = e_len; v_a = e_a; v_b = e_b; v_d = e_d; v_s = e_s; end
        v_we = e_busy ? e_we : (h_we && !busy);
        v_wa = e_busy ? e_wa : h_wa;
        v_wd = e_busy ? e_wd : h_wd;
        v_ra = e_busy ? e_ra : h_ra;
    end
    assign h_rd = v_rd;

    // ---------------------------------------------------------------- sequencer FSM
    localparam logic [2:0] I = 3'd0, FE = 3'd1, DE = 3'd2, ISS = 3'd3, WV = 3'd4, WE = 3'd5, HALT = 3'd6;
    logic [2:0] st;
    logic [2:0] nidx;                // NORM step
    logic       is_norm;
    assign busy = (st != I);

    always_comb begin                // sequencer command (VPU op or RMSNorm step)
        s_op = f_sub[4:0]; s_len = f_len; s_a = f_a; s_b = f_b; s_d = f_d; s_s = f_s;
        if (is_norm)
            case (nidx)
                3'd0: begin s_op = 5'd14; s_len = f_len; s_a = f_a; s_b = '0; s_d = f_x1; s_s = '0; end
                3'd1: begin s_op = 5'd2;  s_len = 16'd1; s_a = f_x1; s_b = '0; s_d = f_x1; s_s = f_x0; end
                3'd2: begin s_op = 5'd3;  s_len = 16'd1; s_a = f_x1; s_b = '0; s_d = f_x1; s_s = f_s; end
                3'd3: begin s_op = 5'd8;  s_len = 16'd1; s_a = f_x1; s_b = '0; s_d = f_x1; s_s = '0; end
                3'd4: begin s_op = 5'd2;  s_len = f_len; s_a = f_a; s_b = '0; s_d = f_d; s_s = f_x1; end
                default: begin s_op = 5'd1; s_len = f_len; s_a = f_d; s_b = f_b; s_d = f_d; s_s = '0; end
            endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= I; pc <= '0; ins <= '0; done <= 1'b0; err_code <= '0; n_exec <= '0; cycles <= '0;
            s_valid <= 1'b0; a_start <= 1'b0; e_route <= 1'b0; e_comb <= 1'b0; v_clr <= 1'b0; nidx <= '0; is_norm <= 1'b0;
        end else begin
            done <= 1'b0; a_start <= 1'b0; e_route <= 1'b0; e_comb <= 1'b0; v_clr <= 1'b0;
            if (busy) cycles <= cycles + 32'd1;
            if (h_we && busy && st != HALT) err_code <= 4'd12;
            case (st)
                I: if (start) begin
                    pc <= '0; err_code <= '0; n_exec <= '0; cycles <= '0; st <= FE;
                end
                FE: begin
                    if (pc >= 16'(IM)) begin err_code <= 4'd11; st <= HALT; end
                    else begin ins <= imem[pc[IAW-1:0]]; st <= DE; end
                end
                DE: begin
                    n_exec <= n_exec + 32'd1;
                    is_norm <= 1'b0; nidx <= '0;
                    case (f_op)
                        8'd0: st <= HALT;
                        8'd1: begin s_valid <= 1'b1; st <= ISS; end
                        8'd5: begin is_norm <= 1'b1; s_valid <= 1'b1; st <= ISS; end
                        8'd2: begin a_start <= 1'b1; st <= WE; end
                        8'd3: if (f_len == 16'd0 || f_len > 16'd1024 || f_sub[5]) begin err_code <= 4'd10; st <= HALT; end
                              else begin e_route <= 1'b1; st <= WE; end
                        8'd4: if (f_sub == 8'd0 || f_sub > 8'd31) begin err_code <= 4'd10; st <= HALT; end
                              else begin e_comb <= 1'b1; st <= WE; end
                        default: begin err_code <= 4'd9; st <= HALT; end
                    endcase
                end
                ISS: if (v_ready) begin s_valid <= 1'b0; st <= WV; end
                WV: if (v_done) begin
                    if (v_derr) begin err_code <= v_err; v_clr <= 1'b1; st <= HALT; end
                    else if (is_norm && nidx != 3'd5) begin nidx <= nidx + 3'd1; s_valid <= 1'b1; st <= ISS; end
                    else begin pc <= pc + 16'd1; st <= FE; end
                end
                WE: if ((a_done || e_done) && !a_start && !e_route && !e_comb) begin
                    if (a_done && a_err != 4'd0) begin err_code <= a_err; v_clr <= 1'b1; st <= HALT; end
                    else if (e_done && e_err != 4'd0) begin err_code <= e_err; v_clr <= 1'b1; st <= HALT; end
                    else begin pc <= pc + 16'd1; st <= FE; end
                end
                HALT: begin done <= 1'b1; st <= I; end
                default: st <= I;
            endcase
        end
    end
endmodule
