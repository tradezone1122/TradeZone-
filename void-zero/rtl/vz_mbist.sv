// VOID ZERO RTL — C4: memory BIST controller, March C- (van de Goor): {⇕(w0); ⇑(r0,w1); ⇑(r1,w0); ⇓(r0,w1); ⇓(r1,w0);
// ⇕(r0)} = 10 n operations on an n = 2**AW word memory, word-wide backgrounds all-0 / all-1 (bit-parallel March: detects
// stuck-at, transition, address-decoder and inter-word coupling faults; intra-word coupling needs extra backgrounds -
// stated, not covered). One operation per cycle, read latency 1 (the read is compared the next cycle). Results: fail
// (any mismatch), fail_addr (first failing address), n_fail (mismatching reads). done pulses one cycle at the end.
// Drives the BIST port of rtl/vz_sram_wrap.sv. No PDK needed; the real SRAM macro behind the wrapper does.
module vz_mbist #(
    parameter int AW = 8,
    parameter int DW = 32
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          start,
    output logic          busy,
    output logic          done,
    output logic          fail,
    output logic [AW-1:0] fail_addr,
    output logic [31:0]   n_fail,
    output logic          mem_we,
    output logic          mem_re,
    output logic [AW-1:0] mem_addr,
    output logic [DW-1:0] mem_wd,
    input  logic [DW-1:0] mem_rd
);
    logic          run, fin, o, pv;
    logic [2:0]    e;
    logic [AW-1:0] a, paddr;
    logic [DW-1:0] pexp;
    logic          rd, val, last_op;
    // element table: e0 w0 | e1 r0 w1 | e2 r1 w0 | e3 r0 w1 (down) | e4 r1 w0 (down) | e5 r0
    always_comb begin
        rd = 1'b0; val = 1'b0; last_op = 1'b1;
        case (e)
            3'd0: begin rd = 1'b0; val = 1'b0; end
            3'd1, 3'd3: begin rd = !o; val = o;  last_op = o; end
            3'd2, 3'd4: begin rd = !o; val = !o; last_op = o; end
            default: begin rd = 1'b1; val = 1'b0; end
        endcase
    end
    assign busy     = run || fin;
    assign mem_addr = (e == 3'd3 || e == 3'd4) ? ~a : a;
    assign mem_we   = run && !rd;
    assign mem_re   = run && rd;
    assign mem_wd   = {DW{val}};
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            run <= 1'b0; fin <= 1'b0; o <= 1'b0; e <= '0; a <= '0; pv <= 1'b0; done <= 1'b0;
            fail <= 1'b0; fail_addr <= '0; n_fail <= '0; paddr <= '0; pexp <= '0;
        end else begin
            done <= 1'b0;
            pv <= run && rd; paddr <= mem_addr; pexp <= {DW{val}};
            if (pv && mem_rd !== pexp) begin
                if (!fail) fail_addr <= paddr;
                fail <= 1'b1; n_fail <= n_fail + 32'd1;
            end
            if (!run && !fin && start) begin
                run <= 1'b1; e <= '0; a <= '0; o <= 1'b0; fail <= 1'b0; n_fail <= '0; fail_addr <= '0;
            end else if (run) begin
                if (!last_op) o <= 1'b1;
                else begin
                    o <= 1'b0;
                    a <= a + 1'b1;
                    if (&a) begin
                        if (e == 3'd5) begin run <= 1'b0; fin <= 1'b1; end
                        else e <= e + 3'd1;
                    end
                end
            end else if (fin && !pv) begin fin <= 1'b0; done <= 1'b1; end
        end
endmodule
