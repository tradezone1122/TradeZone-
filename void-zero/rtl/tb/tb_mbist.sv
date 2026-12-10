// C4: testbench of rtl/vz_sram_wrap.sv + rtl/vz_mbist.sv. Fault-free: BIST passes, cycles = 10 n + overhead, functional
// port reads back what it wrote. Then TRIALS random faults of each kind (stuck-at, transition, coupling rising /
// falling, address decoder): count how many the March C- run detects; fail_addr must be one of the fault's addresses.
module tb_mbist;
    localparam int AW = 6, DW = 16, TRIALS = 60;
    logic clk = 0, rst_n = 0, we = 0, re = 0, bm = 0, bs = 0, busy, done, fail, f_val = 0;
    logic [AW-1:0] addr, fa, f_a1 = 0, f_a2 = 0;
    logic [DW-1:0] wd, rd;
    logic [31:0] nf;
    logic [2:0] f_kind = 0;
    logic [$clog2(DW)-1:0] f_bit = 0;
    vz_sram_wrap #(.AW(AW), .DW(DW)) dut(.clk(clk), .rst_n(rst_n), .we(we), .re(re), .addr(addr), .wd(wd), .rd(rd),
        .bist_mode(bm), .bist_start(bs), .bist_busy(busy), .bist_done(done), .bist_fail(fail), .bist_fail_addr(fa),
        .bist_n_fail(nf), .f_kind(f_kind), .f_a1(f_a1), .f_a2(f_a2), .f_bit(f_bit), .f_val(f_val));
    always #1 clk = ~clk;
    int cyc, det [1:5], bad_addr = 0, k, t, i, func_bad = 0, clean_fail = 0, clean_cycles = 0;
    logic [DW-1:0] g [0:(1 << AW) - 1];
    task automatic run_bist(output int cycles);
        @(negedge clk); bm = 1; bs = 1; @(negedge clk); bs = 0; cycles = 1;
        while (!done) begin @(negedge clk); cycles++; end
        @(negedge clk); bm = 0;
    endtask
    initial begin
        for (k = 1; k <= 5; k++) det[k] = 0;
        #3 rst_n = 1;
        run_bist(clean_cycles); if (fail) clean_fail++;
        for (i = 0; i < (1 << AW); i++) begin @(negedge clk); we = 1; addr = i; wd = $urandom; g[i] = wd; end
        @(negedge clk); we = 0;
        for (i = 0; i < (1 << AW); i++) begin @(negedge clk); re = 1; addr = i; @(negedge clk); re = 0; if (rd !== g[i]) func_bad++; end
        for (k = 1; k <= 5; k++)
            for (t = 0; t < TRIALS; t++) begin
                f_a1 = $urandom; do f_a2 = $urandom; while (f_a2 == f_a1); f_bit = $urandom % DW; f_val = $urandom;
                f_kind = k[2:0];
                run_bist(cyc);
                if (fail) begin det[k]++; if (fa != f_a1 && fa != f_a2) bad_addr++; end
                f_kind = 0;
                run_bist(cyc); if (fail) clean_fail++;      // fault removed: clean again
            end
        $display("RESULT n=%0d cycles=%0d clean_fail=%0d func_bad=%0d trials=%0d saf=%0d tf=%0d cfr=%0d af=%0d cff=%0d bad_addr=%0d",
                 1 << AW, clean_cycles, clean_fail, func_bad, TRIALS, det[1], det[2], det[3], det[4], det[5], bad_addr);
        $finish;
    end
endmodule
