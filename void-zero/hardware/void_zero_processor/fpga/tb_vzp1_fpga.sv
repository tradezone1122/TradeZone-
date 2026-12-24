// Simulation of the FPGA prototype top (fpga/vzp1_fpga_top.sv with the FPGA SRAM stand-ins): board clocks 25 MHz
// (core) and 33 MHz (link), reset button, wait for led[0]. Plusargs: +ROM= (boot ROM, read by vzp1_top in
// simulation), +DUMP= +DUMPA= +DUMPN= (companion memory words after the run), +MAXCYC=. The memory image is the
// parameter MEM_HEX of the top (-G). Prints "FPGAEND led=.. link_err=.. cyc=..".
`timescale 1ns/1ps
module tb_vzp1_fpga #(parameter MEM_HEX = "mem.hex");
    logic clk = 0, lk_clk = 0, rst_btn_n = 0, tck = 0, tms = 1, tdi = 0, trst_n = 0, tdo, uart_txd, link_err;
    logic [7:0] led;
    always #20 clk = ~clk;
    always #15 lk_clk = ~lk_clk;
    vzp1_fpga_top #(.MAW(16), .MEM_HEX(MEM_HEX)) dut(.clk, .lk_clk, .rst_btn_n, .uart_txd, .uart_rxd(1'b1), .tck, .tms,
        .tdi, .trst_n, .tdo, .led, .link_err);
    longint cyc = 0, maxcyc = 3000000;
    initial begin
        int s;
        if ($value$plusargs("MAXCYC=%d", s)) maxcyc = s;
        #1; rst_btn_n = 0; #200; rst_btn_n = 1; trst_n = 1;
    end
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (led[0] || cyc >= maxcyc) begin
            string f; int a = 0, n = 0, fd;
            if ($value$plusargs("DUMP=%s", f)) begin
                void'($value$plusargs("DUMPA=%d", a)); void'($value$plusargs("DUMPN=%d", n));
                fd = $fopen(f, "w");
                for (int i = 0; i < n; i++) $fdisplay(fd, "%08x", dut.mem[a + i]);
                $fclose(fd);
            end
            $display("FPGAEND led=%02x link_err=%0d cyc=%0d", led, link_err, cyc);
            $finish;
        end
    end
endmodule
