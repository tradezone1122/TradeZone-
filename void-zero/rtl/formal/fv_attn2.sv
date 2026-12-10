// F8: rtl/vz_attn2.sv (ATTD) command sequencer == tools/vz_simd.py attn2_cmds, for EVERY descriptor and ANY VPU
// behaviour (ready / done / error free, contract: an error carries a nonzero code). k-induction (fv_attn2.ys).
// The descriptor is an arbitrary constant (D0..D11) served by the memory read port. Checked on every issued command:
// op / len / a / b / d / s / rows / stride == the model's command (head hr, index cr); per head the order MV MAX SUBS
// EXP SUM RECIP SCALE VM; done without error only after exactly 8 G commands; an invalid descriptor -> err 10 and no
// command; a VPU error -> done with that code and no further command. The arithmetic inside each command is the VPU's
// (verified bit-exact in HDL-SIM, fp32 units proven separately) - not part of this proof.
module fv_attn2 (input logic clk, input logic start, input logic m_ready, input logic m_done, input logic m_err,
                 input logic [3:0] m_code);
    (* anyconst *) logic [31:0] desc;
    (* anyconst *) logic [31:0] D0, D1, D2, D3, D4, D5, D6, D7, D8, D9, D10, D11;
    logic rst_n = 1'b0;
    always_ff @(posedge clk) rst_n <= 1'b1;
    logic [31:0] mem_rd, a, b, d, s;
    logic [31:0] ra;
    logic busy, done, valid;
    logic [3:0] err;
    logic [4:0] op;
    logic [15:0] len, rows, stride;
    always_ff @(posedge clk)
        case (ra - desc)
            0: mem_rd <= D0; 1: mem_rd <= D1; 2: mem_rd <= D2; 3: mem_rd <= D3; 4: mem_rd <= D4; 5: mem_rd <= D5;
            6: mem_rd <= D6; 7: mem_rd <= D7; 8: mem_rd <= D8; 9: mem_rd <= D9; 10: mem_rd <= D10; default: mem_rd <= D11;
        endcase
    vz_attn2 dut(.clk(clk), .rst_n(rst_n), .start(start), .desc(desc), .busy(busy), .done(done), .err(err),
        .mem_ra(ra), .mem_rd(mem_rd), .m_valid(valid), .m_ready(m_ready), .m_op(op), .m_len(len), .m_rows(rows),
        .m_stride(stride), .m_a(a), .m_b(b), .m_d(d), .m_s(s), .m_done(m_done), .m_err(m_err), .m_code(m_code), .f_st(f_st), .f_h(f_h), .f_c(f_c),
        .f_G(f_G), .f_ri(f_ri), .f_rv(f_rv), .f_P(f_P));
    logic [2:0] f_st; logic [8:0] f_h; logic [3:0] f_c; logic [8:0] f_G; logic [3:0] f_ri; logic f_rv; logic [383:0] f_P;
    wire [383:0] Dv = {D11, D10, D9, D8, D7, D6, D5, D4, D3, D2, D1, D0};
    // reference position: head hr, command cr; issued commands since start
    logic [8:0] hr; logic [3:0] cr; logic [12:0] cnt; logic out, aborted;   // aborted: a VPU error ended the run   // out: a command issued, done not yet seen
    wire  [8:0] G   = (D8 == 0) ? 9'd1 : D8[8:0];
    wire        bad = D3 == 0 || D4 == 0 || D3 > 32'hFFFF || D4 > 32'hFFFF || D8 > 256;
    wire        hs  = valid && m_ready;
    always_ff @(posedge clk)
        if (!rst_n || (!busy && start)) begin hr <= 0; cr <= 0; cnt <= 0; out <= 0; aborted <= 0; end
        else begin
            if (hs) begin cnt <= cnt + 1; out <= 1; end
            if (out && m_done && !m_err) begin out <= 0; if (cr == 7) begin cr <= 0; hr <= hr + 1; end else cr <= cr + 1; end
            if (out && m_done && m_err) begin out <= 0; aborted <= 1; end
        end
    always_comb begin
        assume (!(m_done && m_err) || m_code != 0);
        assume (!m_done || out);                          // the VPU answers only a command it was given
        assume (!(hs && out));
        if (rst_n) begin
            assert (cnt == 13'(hr) * 8 + 13'(cr) + ((out || aborted) ? 1 : 0));
            if (aborted) assert (!busy && !out);
            // inductive invariants on the DUT's internal state (descriptor copy, head count, read pointer)
            assert (f_st <= 4);
            assert (valid == (f_st == 3));
            assert (cr <= 7);
            if (!busy) assert (!out);
            if (busy) assert (!aborted);
            if (busy && f_st >= 2) assert (f_P == Dv);
            if (busy && f_st >= 3) assert (f_G == G);
            if (f_st == 1) begin
                assert (f_ri <= 12);
                if (f_rv) assert (f_ri >= 1 && mem_rd == Dv[32*(f_ri - 4'd1) +: 32]);
                for (int k = 0; k < 12; k++)
                    if (k < (f_rv ? 32'(f_ri) - 1 : 32'(f_ri))) assert (f_P[32*k +: 32] == Dv[32*k +: 32]);
            end
            if (busy && f_st >= 3) assert (f_h == hr && f_c == cr && !bad && hr < G);
            if (f_st == 4) assert (out);
            if (f_st == 3) assert (!out);
            if (busy && f_st < 3) assert (!out && hr == 0 && cr == 0);
            if (hs) begin
                logic [31:0] q, o, scr, n;
                // split: fields from the DUT's descriptor copy and head counter; f_P == D and f_h == hr are proven above
                q = f_P[0 +: 32] + 32'(f_h) * f_P[320 +: 32]; o = f_P[160 +: 32] + 32'(f_h) * f_P[352 +: 32];
                scr = f_P[224 +: 32]; n = f_P[96 +: 32];
                case (cr)
                    0: assert (op == 16 && len == f_P[128 +: 16] && a == q && b == f_P[32 +: 32] && d == scr && s == f_P[192 +: 32] && rows == n[15:0] && stride == f_P[288 +: 16]);
                    1: assert (op == 12 && len == n[15:0] && a == scr && d == scr + n);
                    2: assert (op == 15 && len == n[15:0] && a == scr && d == scr && s == scr + n);
                    3: assert (op == 4 && len == n[15:0] && a == scr && d == scr);
                    4: assert (op == 11 && len == n[15:0] && a == scr && d == scr + n);
                    5: assert (op == 9 && len == 1 && a == scr + n && d == scr + n + 1);
                    6: assert (op == 2 && len == n[15:0] && a == scr && d == scr && s == scr + n + 1);
                    default: assert (op == 17 && len == f_P[128 +: 16] && a == scr && b == f_P[64 +: 32] && d == o && rows == n[15:0] && stride == f_P[288 +: 16]);
                endcase
            end
            if (done && err == 0) assert (!bad && cnt == 13'(G) * 8 && !out);
            if (done && err == 10 && cnt == 0) assert (bad);
            if (done) assert (!busy);
        end
    end
    // a VPU error ends the run with its code
    logic perr; logic [3:0] pcode;
    always_ff @(posedge clk) begin perr <= rst_n && out && m_done && m_err && busy; pcode <= m_code; end
    always_comb if (rst_n && perr) assert (done && err == pcode);
endmodule
