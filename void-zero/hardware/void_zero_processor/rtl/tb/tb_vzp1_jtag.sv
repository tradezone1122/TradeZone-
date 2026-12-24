// Self-checking testbench for rtl/vzp1_jtag.sv: bit-banged JTAG driver (TCK period +tck, core clock +clk, ns).
// IDCODE after TRST and after TMS reset, IR capture value, BYPASS and unknown-instruction bypass, DBG register access
// (ID, CTRL halt / cpu_reset / system-reset pulse, SBADDR / SBDATA bus write and read with auto-increment against a test
// memory with random wait states, bus error -> sticky error -> clear, op while busy -> error), MBIST control / status,
// reset cause, and 200 random TMS walks each followed by five TMS=1 cycles -> Test-Logic-Reset.
// Prints FAIL lines and "DONE errors=N".
`timescale 1ns/1ps
module tb_vzp1_jtag;
    real TCKP = 100.0, CLKP = 10.0;
    initial begin if ($value$plusargs("tck=%f", TCKP)) ; if ($value$plusargs("clk=%f", CLKP)) ; end
    logic clk = 0, rst_n = 1, tck = 0, tms = 1, tdi = 0, trst_n = 1;    // resets asserted at #1 (a real edge)
    initial begin #0.001; forever #(CLKP / 2) clk = ~clk; end
    int errors = 0;
    logic tdo, tdo_oe, halt, cpu_rst, sys_rst_req, b_req, b_we, b_ack, b_err, mb_we;
    logic [31:0] b_addr, b_wdata, b_rdata, mb_ctrl, mb_status;
    logic [7:0] rst_cause = 8'h5C;
    logic halted;
    vzp1_jtag dut(.tck, .tms, .tdi, .trst_n, .tdo, .tdo_oe, .clk, .rst_n, .halt, .cpu_rst, .sys_rst_req, .halted,
        .rst_cause, .b_req, .b_we, .b_addr, .b_wdata, .b_ack, .b_rdata, .b_err, .mb_ctrl, .mb_we, .mb_status);
    assign halted = halt;
    assign mb_status = ~mb_ctrl;
    // bus slave: 256 words at 0x1000_0000, error elsewhere, 0..7 wait cycles
    logic [31:0] mem [256];
    int n_sysrst = 0, n_mbwe = 0, wait_max = 7;
    always @(posedge clk) begin
        if (sys_rst_req) n_sysrst++;
        if (mb_we) n_mbwe++;
    end
    initial begin
        b_ack = 0; b_err = 0; b_rdata = 0;
        forever begin
            @(posedge clk);
            if (b_req && !b_ack) begin
                repeat ($urandom % (wait_max + 1)) @(posedge clk);
                #0.1;
                b_err = b_addr[31:10] != 22'h040000;
                if (!b_err) begin if (b_we) mem[b_addr[9:2]] = b_wdata; else b_rdata = mem[b_addr[9:2]]; end
                b_ack = 1; @(posedge clk); #0.1 b_ack = 0;
            end
        end
    end
    // ------------------------------------------------ JTAG driver (TMS/TDI change on falling TCK, sampled on rising)
    task automatic clk1(input logic m, input logic d, output logic o);
        tms = m; tdi = d; #(TCKP / 2); tck = 1; o = tdo; #(TCKP / 2); tck = 0;
    endtask
    task automatic tmsseq(input logic [15:0] bits, input int n);
        logic o;
        for (int i = 0; i < n; i++) clk1(bits[i], 0, o);
    endtask
    task automatic go_rti(); tmsseq(16'b011111, 6); endtask      // 5 x TMS=1 (TLR) then 0 (RTI)
    // from RTI: shift n bits of din through IR (ir=1) or DR, return what came out, end in RTI
    task automatic shift(input bit isir, input int n, input logic [63:0] din, output logic [63:0] dout);
        logic o;
        dout = '0;
        tmsseq(isir ? 16'b0011 : 16'b001, isir ? 4 : 3);          // RTI->SDS(->SIS)->CXR->SXR
        for (int i = 0; i < n; i++) begin
            clk1(i == n - 1, din[i], o);                          // last bit with TMS=1 -> Exit1
            dout[i] = o;
        end
        tmsseq(16'b01, 2);                                        // Exit1 -> Update -> RTI
    endtask
    // NB: TDO is driven on the falling edge, so the bit sampled at rising edge i is bit i of the shift register
    logic [63:0] q;
    task automatic dbg(input logic [1:0] op, input logic [5:0] r, input logic [31:0] d, output logic [39:0] cap);
        logic [63:0] o;
        shift(0, 40, {24'd0, d, r, op}, o);
        // poll until not busy
        for (int k = 0; k < 200; k++) begin
            shift(0, 40, 64'd0, o);
            if (!o[0]) break;
        end
        cap = o[39:0];
        if (cap[0]) begin errors++; $display("FAIL dbg still busy"); end
    endtask
    task automatic chk(input string what, input logic [63:0] got, input logic [63:0] want);
        if (got !== want) begin errors++; $display("FAIL %s: got %h want %h", what, got, want); end
    endtask

    initial begin
        logic [39:0] c; logic [63:0] o; int lim;
        #1 rst_n = 0; trst_n = 0;
        #(CLKP * 5) rst_n = 1;
        #(TCKP) trst_n = 1;
        // 1. IDCODE selected by reset
        tmsseq(16'b0, 1);                                         // TLR -> RTI
        shift(0, 32, 64'd0, o); chk("idcode after trst", o[31:0], 32'h15A01001);
        // 2. IR capture = 00001; select BYPASS
        shift(1, 5, 64'h1F, o); chk("ir capture", o[4:0], 5'b00001);
        shift(0, 8, 64'hA5, o); chk("bypass", o[7:0], 8'h4A);     // one-bit delay, first bit out = 0
        shift(1, 5, 64'h05, o); shift(0, 8, 64'h3C, o); chk("unknown ir = bypass", o[7:0], 8'h78);
        // 3. TMS reset restores IDCODE
        go_rti(); shift(0, 32, 64'd0, o); chk("idcode after tms reset", o[31:0], 32'h15A01001);
        // 4. DBG
        shift(1, 5, 64'h10, o);
        dbg(1, 6'h00, 0, c); chk("dm id", c[39:8], 32'h565A4447); chk("dm id err", c[1], 0);
        dbg(1, 6'h02, 0, c); chk("reset cause", c[23:16], 8'h5C);
        dbg(2, 6'h01, 32'h3, c); #(CLKP * 4); chk("halt", halt, 1); chk("cpu_rst", cpu_rst, 1);
        dbg(1, 6'h02, 0, c); chk("halted", c[8], 1);
        dbg(2, 6'h01, 32'h104, c); #(CLKP * 4);                   // autoinc, system reset pulse, release halt / rst
        chk("halt released", halt, 0); chk("cpu_rst released", cpu_rst, 0); chk("sys reset pulses", n_sysrst, 1);
        dbg(2, 6'h03, 32'h1000_0010, c);
        for (int i = 0; i < 8; i++) dbg(2, 6'h04, 32'hC0DE0000 + i, c);
        for (int i = 0; i < 8; i++) chk("bus write", mem[4 + i], 32'hC0DE0000 + i);
        dbg(1, 6'h03, 0, c); chk("sbaddr autoinc", c[39:8], 32'h1000_0030);
        dbg(2, 6'h03, 32'h1000_0014, c);
        for (int i = 1; i < 8; i++) begin dbg(1, 6'h04, 0, c); chk("bus read", c[39:8], 32'hC0DE0000 + i); chk("bus read err", c[1], 0); end
        // bus error -> sticky error, survives a good op, cleared by op 3
        dbg(2, 6'h03, 32'h2000_0000, c); dbg(1, 6'h04, 0, c); chk("bus err", c[1], 1);
        dbg(1, 6'h00, 0, c); chk("err sticky", c[1], 1);
        dbg(3, 6'h00, 0, c); dbg(1, 6'h00, 0, c); chk("err cleared", c[1], 0);
        dbg(1, 6'h3F, 0, c); chk("unknown reg err", c[1], 1); dbg(3, 0, 0, c);
        // op while busy: slow bus, issue two ops back to back without polling
        wait_max = 400;
        shift(0, 40, {24'd0, 32'd0, 6'h04, 2'd1}, o);             // read, bus will take a while
        shift(0, 40, {24'd0, 32'd0, 6'h00, 2'd1}, o);             // second op while busy -> error
        lim = 0; do begin shift(0, 40, 64'd0, o); lim++; end while (o[0] && lim < 400);
        chk("op while busy -> err", o[1], 1);
        wait_max = 7; dbg(3, 0, 0, c);
        // MBIST pass-through
        dbg(2, 6'h05, 32'h0000_00A5, c); dbg(1, 6'h06, 0, c); chk("mbist status", c[39:8], 32'(~32'hA5));
        chk("mbist ctrl", mb_ctrl, 32'hA5); chk("mb_we pulses", n_mbwe, 1);
        // 5. random TMS walks, then 5 x TMS=1 -> TLR
        for (int w = 0; w < 200; w++) begin
            tmsseq(16'($urandom), 1 + $urandom % 16);
            tmsseq(16'h1F, 5);
            if (dut.st !== dut.TLR) begin errors++; $display("FAIL walk %0d not in TLR", w); end
            if (dut.ir !== 5'h01) begin errors++; $display("FAIL walk %0d IR not IDCODE", w); end
        end
        // 6. TRST in the middle of a DR shift
        tmsseq(16'b0, 1); tmsseq(16'b001, 3); tmsseq(16'h0, 7); #1 trst_n = 0; #(TCKP) trst_n = 1;
        if (dut.st !== dut.TLR) begin errors++; $display("FAIL trst"); end
        $display("DONE errors=%0d", errors);
        $finish;
    end
    initial begin #(TCKP * 400000); $display("FAIL timeout"); $display("DONE errors=999"); $finish; end
endmodule
