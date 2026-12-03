// A5: fp_div / f2i_rne vectors from +IN (hex: a b x per line) -> "R <div> <f2i>"
module tb_fpdiv;
`include "vz_fp32.svh"
`include "vz_fpdiv.svh"
    logic [95:0] v [0:65535];
    integer n, i;
    string inf;
    initial begin
        if (!$value$plusargs("IN=%s", inf) || !$value$plusargs("N=%d", n)) $fatal(1, "args");
        $readmemh(inf, v);
        for (i = 0; i < n; i++) $display("R %08h %0d", fp_div(v[i][95:64], v[i][63:32]), f2i_rne(v[i][31:0]));
        $finish;
    end
endmodule
