// VZP-1 — memory BIST for every SRAM macro of the chip. The March C- controller is the EXISTING rtl/vz_mbist.sv
// (unchanged; 10 n operations, word-wide backgrounds all-0 / all-1, detects stuck-at, transition, address-decoder
// and inter-word coupling faults; intra-word coupling not covered - stated). This adapter runs it with AW = 11
// (2048 rows, the deepest macro array) and DW = 1 on the macros' own BIST ports through the vz_sram_1p test bus
// tst = {-, addr[10:0], bg, re, we, en}: all macros of the enabled groups are tested in parallel with the same
// address sequence (a macro ignores rows beyond its array), and every macro compares its whole read word with the
// background itself (tst_o), so the 1-bit controller sees "read value = expected XOR any mismatch".
// Groups: bit 0 = engine (program memory + QMV tile memories: activations, codes per lane, metadata, results),
//         bit 1 = CPU data RAM (vzp1_ram_ecc, raw 39-bit codewords incl. padding columns).
// A failing run says which address and how many reads failed, not which macro; rerun with one group to narrow it.
// The memories' contents are destroyed. While a group is under test its functional ports are ignored: run the engine
// group with the engine idle, the RAM group only from code that does not use the RAM (boot ROM, registers only) or
// from JTAG with the CPU halted / held in reset.
// Registers (bus 0x4000_6000 and JTAG debug register 0x05 / 0x06):
//   0x00 CTRL  W [0] start (ignored while busy)  [5:4] group mask  - reads back the last value written
//   0x04 STATUS RO [0] busy [1] done (since the last start) [2] fail [5:4] groups of the last run [26:16] fail_addr
//   0x08 N_FAIL RO   0x0C CYCLES RO (cycles of the last run)
module vzp1_mbist #(
    parameter int NG = 2
) (
    input  logic          clk,
    input  logic          rst_n,
    // bus slave (one-cycle request, ack next cycle)
    input  logic          req,
    input  logic [11:0]   addr,
    input  logic          we,
    input  logic [31:0]   wdata,
    output logic          ack,
    output logic [31:0]   rdata,
    output logic          err,
    // JTAG debug module port
    input  logic [31:0]   j_ctrl,
    input  logic          j_we,
    output logic [31:0]   status,
    // test buses
    output logic [NG*16-1:0] tst,
    input  logic [NG-1:0]    tst_fail,
    output logic             busy
);
    logic start, done, fail, mwe, mre, mrd, bg_q, sdone;
    logic [10:0] maddr, faddr;
    logic [0:0]  mwd;
    logic [31:0] nfail, cyc, ctrl;
    logic [NG-1:0] gsel, gq;
    vz_mbist #(.AW(11), .DW(1)) u_m(.clk, .rst_n, .start, .busy, .done, .fail, .fail_addr(faddr), .n_fail(nfail),
        .mem_we(mwe), .mem_re(mre), .mem_addr(maddr), .mem_wd(mwd), .mem_rd(mrd));
    // expected value of the read issued last cycle; mismatch flags arrive in the cycle after the read
    always_ff @(posedge clk) bg_q <= mwd[0];
    assign mrd = bg_q ^ (|(tst_fail & gq));
    genvar g;
    for (g = 0; g < NG; g++) begin : g_t
        assign tst[16*g +: 16] = {1'b0, maddr, mwd[0], mre, mwe, busy && gq[g]};
    end
    logic wr_bus, wr_j;
    assign wr_bus = req && we && addr[11:0] == 12'h000;
    assign wr_j   = j_we;
    logic [31:0] cw;
    assign cw   = wr_bus ? wdata : j_ctrl;
    assign gsel = NG'(cw >> 4);
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            ctrl <= '0; gq <= '0; start <= 1'b0; sdone <= 1'b0; cyc <= '0; ack <= 1'b0; err <= 1'b0; rdata <= '0;
        end else begin
            start <= 1'b0;
            if ((wr_bus || wr_j) && !busy) begin
                ctrl <= cw;
                if (cw[0] && gsel != '0) begin
                    gq <= gsel; start <= 1'b1; sdone <= 1'b0; cyc <= '0;
                end
            end
            if (busy) cyc <= cyc + 32'd1;
            if (done) sdone <= 1'b1;
            ack <= req; err <= 1'b0; rdata <= '0;
            if (req) case (addr[11:0])
                12'h000: rdata <= ctrl;
                12'h004: begin rdata <= status; err <= we; end
                12'h008: begin rdata <= nfail; err <= we; end
                12'h00C: begin rdata <= cyc; err <= we; end
                default: err <= 1'b1;
            endcase
        end
    assign status = {5'd0, faddr, 10'd0, 2'(gq), 1'b0, fail, sdone, busy};
endmodule
