// Testbench for rtl/vz_fmul_pipe.sv: +IN=<hex {a,b} per line> +N=<n> +OUT=<hex: pipe result, fp_mul result>
// +STALL=<percent of cycles with en = 0>. Results are collected in issue order from vout.
module tb_fmul_pipe;
    `include "vz_fp32.svh"
    logic clk = 0, rst_n = 0, en = 0, vin = 0, vout; logic [31:0] a, b, y;
    always #5 clk = ~clk;
    vz_fmul_pipe dut(.*);
    logic [63:0] v [0:1999999];
    logic [31:0] res [0:1999999];
    integer n, i = 0, k = 0, f, stall, seed = 5; string fi, fo;
    always @(posedge clk) if (en && vout) begin res[k] = y; k = k + 1; end
    initial begin
        if (!$value$plusargs("IN=%s", fi) || !$value$plusargs("N=%d", n) || !$value$plusargs("OUT=%s", fo)) $fatal(1, "args");
        if (!$value$plusargs("STALL=%d", stall)) stall = 0;
        $readmemh(fi, v, 0, n - 1);
        #12 rst_n = 1;
        while (k < n) begin
            @(negedge clk);
            en = ($urandom(seed) % 100) >= stall;
            if (en) begin vin = (i < n); {a, b} = (i < n) ? v[i] : 64'd0; if (i < n) i = i + 1; end
        end
        f = $fopen(fo, "w");
        for (i = 0; i < n; i++) $fdisplay(f, "%08h %08h", res[i], fp_mul(v[i][63:32], v[i][31:0]));
        $fclose(f); $finish;
    end
endmodule
