// A1 testbench: memory image + command list, runs every command (optional pseudo-random `stall`), logs err / cycles,
// dumps the memory.  +MEM +CMDS (hex: op[5] len[16] a b d s [32 each] rows[16] stride[16]) +NCMD +OUT +STALL=<percent> +SEED
module tb_vpu_simd;
    parameter int L = 16, AW = 12, DMAX = 256, FP = 0;
    localparam int N = 1 << AW;
    logic clk = 0, rst_n = 0;
    logic cmd_valid = 0, cmd_ready, done, done_err, busy, wr_en = 0, err_clr = 0, nonfinite, stall = 0;
    logic [4:0] cmd_op; logic [15:0] cmd_len, cmd_rows, cmd_stride; logic [31:0] cmd_a, cmd_b, cmd_d, cmd_s, wr_addr, rd_addr;
    logic [31:0] wr_data, rd_data, rd2_data, last_cycles, total_cycles; logic [3:0] err_code;
    logic [4:0] wr_cnt = 5'd1; logic [31:0] wr_wide = 32'd0, rd_wide;   // wide host port (WW = 1: unused)
    vz_vpu_simd #(.L(L), .AW(AW), .DMAX(DMAX), .FP(FP)) dut(.*);
    always #5 clk = ~clk;
    logic [31:0] img [0:N-1];
    logic [192:0] cmds [0:4095];
    integer ncmd, c, f, j, sp, seed, nst;
    string memf, cmdf, outf;
    always @(negedge clk) if (sp > 0 && busy) stall = ($urandom(seed) % 100) < sp; else stall = 0;
    initial begin
        if (!$value$plusargs("MEM=%s", memf) || !$value$plusargs("CMDS=%s", cmdf) || !$value$plusargs("OUT=%s", outf) ||
            !$value$plusargs("NCMD=%d", ncmd)) $fatal(1, "args");
        if (!$value$plusargs("STALL=%d", sp)) sp = 0;
        if (!$value$plusargs("SEED=%d", seed)) seed = 1;
        $readmemh(memf, img);
        $readmemh(cmdf, cmds);
        #12 rst_n = 1;
        for (j = 0; j < N; j++) begin @(negedge clk); wr_en = 1; wr_addr = 32'(j); wr_data = img[j]; end
        @(negedge clk); wr_en = 0;
        for (c = 0; c < ncmd; c++) begin
            @(negedge clk);
            {cmd_op, cmd_len, cmd_a, cmd_b, cmd_d, cmd_s, cmd_rows, cmd_stride} = cmds[c][180:0];
            cmd_valid = 1;
            @(posedge clk); while (!cmd_ready) @(posedge clk);      // backpressure: hold valid until accepted
            @(negedge clk); cmd_valid = 0;
            while (!done) @(negedge clk);
            $display("CMD %0d op=%0d err=%0d cycles=%0d", c, cmd_op, done_err ? err_code : 4'd0, done_err ? 0 : last_cycles);
            if (done_err) begin @(negedge clk); err_clr = 1; @(negedge clk); err_clr = 0; end
        end
        @(negedge clk); cmd_op = 5'd4; cmd_len = 16'd4; cmd_a = 0; cmd_b = 0; cmd_d = 32'(N - 4); cmd_s = 0;
        cmd_rows = 0; cmd_stride = 0; cmd_valid = 1;
        @(posedge clk); while (!cmd_ready) @(posedge clk);
        @(negedge clk); cmd_valid = 0; wr_en = 1; wr_addr = 0; wr_data = 32'hDEAD; @(negedge clk); wr_en = 0;
        while (!done) @(negedge clk);
        $display("ERRCHK busywrite=%0d", err_code);
        @(negedge clk); err_clr = 1; @(negedge clk); err_clr = 0; wr_en = 1; wr_addr = 32'(N); @(negedge clk); wr_en = 0;
        @(negedge clk);
        $display("ERRCHK addr=%0d nonfinite=%0d", err_code, nonfinite);
        f = $fopen(outf, "w");
        for (j = 0; j < N; j++) begin @(negedge clk); rd_addr = 32'(j); @(negedge clk); $fdisplay(f, "%08h", rd_data); end
        $fclose(f);
        $display("RESULT total_cycles=%0d", total_cycles);
        $finish;
    end
endmodule
