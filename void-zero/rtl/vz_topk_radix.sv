// VOID ZERO RTL — A6: exact top-k selection over n fp32 scores in the engine data memory (Kimi DSA indexer:
// index_topk = 2048 positions out of n > 2048 cached positions). Engine2 op 10 TOPKD (rtl/vz_engine2.sv).
//
// Descriptor (5 words at desc): 0 score address  1 n  2 k  3 output address  4 count address.
// Result: the k positions with the largest scores, written as uint32 indices in ASCENDING order at the output address
// (k words), and the count at the count address. Ties at the k-th value: the lowest indices are taken - exactly the
// selection of the C runtime (src/vz_ops2.c vz_dsa_select: repeated "first maximum", then ascending order). -0 == +0.
// k >= n: every position 0..n-1 (count n), as vz_dsa_select when cnt <= topk.
//
// Method (radix select, no sort, no buffer): fp32 -> order-preserving unsigned key; 32 counting passes build the k-th
// largest key T bit by bit from the MSB (T = max t with #{key >= t} >= k), one pass counts g = #{key > T}, one output
// pass takes every key > T and the first k - g keys == T. One memory read per cycle, read latency 1: about 34 n cycles.
// Errors (err, the engine reports 16 + err ... see rtl/vz_engine2.sv): 1 n == 0 or k == 0, 2 an address range beyond
// the memory, 3 a NaN score (the C selection is not defined for NaN).
/* verilator lint_off UNUSEDSIGNAL */
module vz_topk_radix #(
    parameter int AW = 18
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,
    input  logic [31:0] desc,
    output logic        busy,
    output logic        done,
    output logic [3:0]  err,
    output logic        mem_we,
    output logic [31:0] mem_wa,
    output logic [31:0] mem_wd,
    output logic [31:0] mem_ra,              // combinational; mem_rd = word at mem_ra one cycle later
    input  logic [31:0] mem_rd,
    output logic [31:0] n_passes
);
    localparam logic [32:0] NW = 33'(1) << AW;

    function automatic logic [31:0] key(input logic [31:0] f);
        logic [31:0] g;
        g = (f == 32'h8000_0000) ? 32'h0 : f;               // -0 == +0
        key = g[31] ? ~g : (g ^ 32'h8000_0000);
    endfunction

    typedef enum logic [2:0] {S_IDLE, S_DESC, S_CHK, S_ALL, S_PASS, S_OUT, S_CNT, S_FIN} st_t;
    st_t st;
    logic [31:0] D [0:4];
    logic [2:0]  di;
    logic        dv, pv;
    logic [31:0] ii, pi, cnt, T, cand, m, need;
    logic [5:0]  p;                                         // 0..31: bit passes (bit 31 - p), 32: count key > T

    assign busy = (st != S_IDLE);
    wire [31:0] kr    = key(mem_rd);
    wire        isnan = (mem_rd[30:23] == 8'hFF) && (mem_rd[22:0] != 23'd0);
    wire [31:0] kk    = (D[2] < D[1]) ? D[2] : D[1];
    wire        hit   = (p == 6'd32) ? (kr > T) : (kr >= cand);
    wire        last  = pv && (pi + 32'd1 == D[1]);
    wire        issue = (st == S_PASS || st == S_OUT) && (ii < D[1]) && !last;
    // read address: combinational (the memory returns the word the cycle after, as rtl/vz_qmv_unit.sv)
    assign mem_ra = (st == S_DESC) ? desc + 32'(di) : D[0] + ii;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; done <= 1'b0; err <= '0; mem_we <= 1'b0; mem_wa <= '0; mem_wd <= '0;
            di <= '0; dv <= 1'b0; ii <= '0; pi <= '0; cnt <= '0; T <= '0; cand <= '0; m <= '0; need <= '0; pv <= 1'b0;
            p <= '0; n_passes <= '0;
            for (int i = 0; i < 5; i++) D[i] <= '0;
        end else begin
            done <= 1'b0; mem_we <= 1'b0;
            pv <= issue; if (issue) begin pi <= ii; ii <= ii + 32'd1; end
            case (st)
                S_IDLE: if (start) begin
                    err <= '0; n_passes <= '0;
                    if (33'(desc) + 33'd5 > NW) begin err <= 4'd2; done <= 1'b1; end
                    else begin di <= '0; dv <= 1'b0; st <= S_DESC; end
                end
                S_DESC: begin                                // address desc + di this cycle, its word the next
                    if (dv) D[di - 3'd1] <= mem_rd;
                    if (di < 3'd5) begin dv <= 1'b1; di <= di + 3'd1; end
                    else st <= S_CHK;
                end
                S_CHK: begin
                    if (D[1] == 32'd0 || D[2] == 32'd0) begin err <= 4'd1; done <= 1'b1; st <= S_IDLE; end
                    else if (33'(D[0]) + 33'(D[1]) > NW || 33'(D[3]) + 33'(kk) > NW || 33'(D[4]) >= NW) begin
                        err <= 4'd2; done <= 1'b1; st <= S_IDLE;
                    end else if (D[2] >= D[1]) begin ii <= '0; st <= S_ALL; end
                    else begin T <= '0; p <= '0; cand <= 32'h8000_0000; cnt <= '0; ii <= '0; st <= S_PASS; end
                end
                S_ALL: begin                                 // k >= n: indices 0..n-1
                    mem_we <= 1'b1; mem_wa <= D[3] + ii; mem_wd <= ii; ii <= ii + 32'd1;
                    if (ii + 32'd1 == D[1]) begin m <= D[1]; st <= S_CNT; end
                end
                S_PASS: if (pv) begin                        // counting pass p; element pi is on mem_rd
                    if (p == 6'd0 && isnan) begin err <= 4'd3; done <= 1'b1; st <= S_IDLE; ii <= '0; end
                    else if (!last) begin if (hit) cnt <= cnt + 32'd1; end
                    else begin
                        n_passes <= n_passes + 32'd1; ii <= '0; cnt <= '0;
                        if (p == 6'd32) begin                // g = #{key > T}
                            need <= D[2] - (cnt + (hit ? 32'd1 : 32'd0)); m <= '0; st <= S_OUT;
                        end else if (cnt + (hit ? 32'd1 : 32'd0) >= D[2]) begin
                            T <= cand; cand <= (p == 6'd31) ? cand : (cand | (32'h4000_0000 >> p)); p <= p + 6'd1;
                        end else begin
                            cand <= (p == 6'd31) ? T : (T | (32'h4000_0000 >> p)); p <= p + 6'd1;
                        end
                    end
                end
                S_OUT: if (pv) begin                         // output pass: ascending indices
                    if (kr > T || (kr == T && cnt < need)) begin
                        mem_we <= 1'b1; mem_wa <= D[3] + m; mem_wd <= pi; m <= m + 32'd1;
                        if (kr == T) cnt <= cnt + 32'd1;
                    end
                    if (last) begin n_passes <= n_passes + 32'd1; ii <= '0; st <= S_CNT; end
                end
                S_CNT: begin mem_we <= 1'b1; mem_wa <= D[4]; mem_wd <= m; st <= S_FIN; end
                S_FIN: begin done <= 1'b1; st <= S_IDLE; end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
