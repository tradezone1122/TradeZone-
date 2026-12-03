// H3 testbench: memory image + command list from files, runs every command, logs err / cycles, dumps the memory.
//   +MEM=<hex, one 32-bit word per line>  +CMDS=<hex lines: op len a b d s>  +NCMD=<n>  +OUT=<memory dump>
module tb_vpu;
    localparam int AW = 12, N = 1 << AW;
    logic clk = 0, rst_n = 0;
    logic cmd_valid = 0, cmd_ready, done, done_err, busy, wr_en = 0, err_clr = 0, nonfinite;
    logic [4:0] cmd_op; logic [15:0] cmd_len, cmd_a, cmd_b, cmd_d, cmd_s, wr_addr, rd_addr;
    logic [31:0] wr_data, rd_data, last_cycles, total_cycles; logic [3:0] err_code;
    vz_vpu #(.AW(AW)) dut(.*);
    always #5 clk = ~clk;
    logic [31:0] img [0:N-1];
    logic [111:0] cmds [0:4095];
    integer ncmd, c, f, j;
    string memf, cmdf, outf;
    initial begin
        if (!$value$plusargs("MEM=%s", memf) || !$value$plusargs("CMDS=%s", cmdf) || !$value$plusargs("OUT=%s", outf) ||
            !$value$plusargs("NCMD=%d", ncmd)) $fatal(1, "args");
        $readmemh(memf, img);
        $readmemh(cmdf, cmds);
        #12 rst_n = 1;
        for (j = 0; j < N; j++) begin
            @(negedge clk); wr_en = 1; wr_addr = 16'(j); wr_data = img[j];
        end
        @(negedge clk); wr_en = 0;
        for (c = 0; c < ncmd; c++) begin
            @(negedge clk);
            {cmd_op, cmd_len, cmd_a, cmd_b, cmd_d, cmd_s} = cmds[c][84:0];
            cmd_valid = 1;
            @(negedge clk); cmd_valid = 0;
            while (!done) @(negedge clk);
            $display("CMD %0d op=%0d err=%0d cycles=%0d", c, cmd_op, done_err ? err_code : 4'd0, done_err ? 0 : last_cycles);
            if (done_err) begin @(negedge clk); err_clr = 1; @(negedge clk); err_clr = 0; end
        end
        // error checks: write while busy (7), write address (8)
        @(negedge clk); cmd_op = 5'd4; cmd_len = 16'd4; cmd_a = 0; cmd_b = 0; cmd_d = 16'(N - 4); cmd_s = 0; cmd_valid = 1;
        @(negedge clk); cmd_valid = 0; wr_en = 1; wr_addr = 0; wr_data = 32'hDEAD; @(negedge clk); wr_en = 0;
        while (!done) @(negedge clk);
        $display("ERRCHK busywrite=%0d", err_code);
        @(negedge clk); err_clr = 1; @(negedge clk); err_clr = 0; wr_en = 1; wr_addr = 16'(N); @(negedge clk); wr_en = 0;
        @(negedge clk);
        $display("ERRCHK addr=%0d nonfinite=%0d", err_code, nonfinite);
        f = $fopen(outf, "w");
        for (j = 0; j < N; j++) begin
            @(negedge clk); rd_addr = 16'(j); @(negedge clk); $fdisplay(f, "%08h", rd_data);
        end
        $fclose(f);
        $display("RESULT total_cycles=%0d", total_cycles);
        $finish;
    end
endmodule
