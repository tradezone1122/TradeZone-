// Exhaustive testbench for rtl/vz_fmt_dec.sv: +IN=<hex lines {fmt[1:0], scale[7:0], code[15:0]}> +N=<n> +OUT=<hex fp32>
module tb_fmt_dec;
    logic [1:0] fmt; logic [15:0] code; logic [7:0] scale; logic [31:0] y;
    vz_fmt_dec dut(.*);
    logic [25:0] v [0:400000];
    integer n, j, f; string fi, fo;
    initial begin
        if (!$value$plusargs("IN=%s", fi) || !$value$plusargs("N=%d", n) || !$value$plusargs("OUT=%s", fo)) $fatal(1, "args");
        $readmemh(fi, v, 0, n - 1);
        f = $fopen(fo, "w");
        for (j = 0; j < n; j++) begin {fmt, scale, code} = v[j]; #1 $fdisplay(f, "%08h", y); end
        $fclose(f); $finish;
    end
endmodule
