// H4-H6 testbench: loads a VZX-H program and a data memory image, runs the sequencer, dumps the memory.
//   +MEM=<hex words> +PROG=<hex 128-bit instructions> +NPROG=<n> +OUT=<dump>
module tb_engine;
    localparam int AW = 12, N = 1 << AW;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic imem_we = 0, h_we = 0, start = 0, busy, done, nonfinite;
    logic [15:0] imem_addr, h_wa, h_ra = 0, pc; logic [127:0] imem_data; logic [31:0] h_wd, h_rd, n_exec, cycles, vpu_cycles;
    logic [3:0] err_code;
    vz_engine #(.AW(AW), .IAW(8)) dut(.*);
    logic [31:0] img [0:N-1];
    logic [127:0] prog [0:255];
    integer np, j, f;
    string memf, progf, outf;
    initial begin
        if (!$value$plusargs("MEM=%s", memf) || !$value$plusargs("PROG=%s", progf) || !$value$plusargs("NPROG=%d", np) ||
            !$value$plusargs("OUT=%s", outf)) $fatal(1, "args");
        $readmemh(memf, img); $readmemh(progf, prog);
        #12 rst_n = 1;
        for (j = 0; j < N; j++) begin @(negedge clk); h_we = 1; h_wa = 16'(j); h_wd = img[j]; end
        @(negedge clk); h_we = 0;
        for (j = 0; j < np; j++) begin @(negedge clk); imem_we = 1; imem_addr = 16'(j); imem_data = prog[j]; end
        @(negedge clk); imem_we = 0; start = 1; @(negedge clk); start = 0;
        while (!done) @(negedge clk);
        $display("RESULT err=%0d pc=%0d exec=%0d cycles=%0d vpu_cycles=%0d nonfinite=%0d", err_code, pc, n_exec, cycles,
                 vpu_cycles, nonfinite);
        f = $fopen(outf, "w");
        for (j = 0; j < N; j++) begin @(negedge clk); h_ra = 16'(j); @(negedge clk); $fdisplay(f, "%08h", h_rd); end
        $fclose(f);
        $finish;
    end
endmodule
