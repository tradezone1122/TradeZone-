// Testbench of rtl/vz_rv32_core.sv alone: 64 KiB memory at 0 (+MEM word hex), random request / response wait states
// (+SEED, +WAIT max), access-fault region 0xE000_0000 .. 0xEFFF_FFFF, MMIO 0xF000_0000 (store: irq level = bit 0),
// 0xF000_0004 (store: end of test). Every retired instruction / trap is logged to +LOG: "pc insn trap cause rd wdata".
module tb_rv32_core;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic bus_valid, bus_we, bus_ready, bus_rvalid, bus_err, irq = 0;
    logic [31:0] bus_addr, bus_wdata, bus_rdata; logic [3:0] bus_be;
    logic rvfi_valid, rvfi_trap; logic [31:0] rvfi_pc, rvfi_insn, rvfi_rd_wdata, rvfi_cause; logic [4:0] rvfi_rd;
    vz_rv32_core dut(.*);
    logic [31:0] mem [0:16383];
    integer lf, seed = 1, wmax = 0, n = 0, cyc = 0, ecnt = 0; logic ending = 0;
    string fn;
    // one outstanding request: accept after a random delay, answer after another
    logic busy = 0; logic [31:0] q_addr, q_wdata; logic q_we; logic [3:0] q_be; integer dly = 0;
    function automatic integer rnd(); seed = seed * 1103515245 + 12345; return (seed >>> 16) & 32'h7fff; endfunction
    always_comb bus_ready = bus_valid && !busy && dly == 0;
    always @(posedge clk) if (rst_n) begin
        cyc <= cyc + 1;
        bus_rvalid <= 0; bus_err <= 0;
        if (!busy && bus_valid) begin
            if (dly == 0) begin
                busy <= 1; q_addr <= bus_addr; q_we <= bus_we; q_wdata <= bus_wdata; q_be <= bus_be;
                dly <= (wmax > 0) ? rnd() % (wmax + 1) : 0;
            end else dly <= dly - 1;
        end else if (busy) begin
            if (dly > 0) dly <= dly - 1;
            else begin
                busy <= 0; bus_rvalid <= 1;
                dly <= (wmax > 0) ? rnd() % (wmax + 1) : 0;
                if (q_addr[31:28] == 4'hE) bus_err <= 1;
                else if (q_addr[31:28] == 4'hF) begin
                    if (q_we && q_addr[3:0] == 4'h0) irq <= q_wdata[0];
                    if (q_we && q_addr[3:0] == 4'h4) ending <= 1;
                    bus_rdata <= 0;
                end else if (q_we) begin
                    for (int k = 0; k < 4; k++) if (q_be[k]) mem[q_addr[15:2]][8*k +: 8] <= q_wdata[8*k +: 8];
                end else bus_rdata <= mem[q_addr[15:2]];
            end
        end
    end
    // end of test a few cycles after the END store is answered (its retirement is still logged)
    always @(posedge clk) if (ending) begin
        ecnt <= ecnt + 1;
        if (ecnt == 3) begin $display("END n=%0d cycles=%0d", n, cyc); $fclose(lf); $finish; end
    end
    always @(posedge clk) if (rvfi_valid) begin
        $fdisplay(lf, "%08h %08h %0d %08h %0d %08h", rvfi_pc, rvfi_insn, rvfi_trap, rvfi_cause, rvfi_rd, rvfi_rd_wdata);
        n <= n + 1;
        if (n > 200000) begin $display("END n=%0d cycles=%0d LIMIT", n, cyc); $fclose(lf); $finish; end
    end
    initial begin
        if (!$value$plusargs("MEM=%s", fn)) $fatal(1, "+MEM");
        for (int i = 0; i < 16384; i++) mem[i] = 0;
        $readmemh(fn, mem);
        if (!$value$plusargs("LOG=%s", fn)) $fatal(1, "+LOG");
        lf = $fopen(fn, "w");
        void'($value$plusargs("SEED=%d", seed)); void'($value$plusargs("WAIT=%d", wmax));
        repeat (3) @(posedge clk); rst_n = 1;
    end
endmodule
