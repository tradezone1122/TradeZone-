// testbench: vectors from +IN (codes 64 hex, act 128 hex per line), one per cycle, dots to +OUT
module tb_mx_lane;
    logic clk = 0, rst_n = 0, iv = 0;
    logic [255:0] codes; logic [511:0] act;
    logic ov; logic signed [31:0] lo, hi;
    vz_mx_lane dut(.clk(clk), .rst_n(rst_n), .en(1'b1), .in_valid(iv), .codes(codes), .act(act), .out_valid(ov),
                   .dot_lo(lo), .dot_hi(hi));
    always #5 clk = ~clk;
    logic [255:0] C [0:4095]; logic [511:0] X [0:4095];
    string fin, fc, fo; integer n, i, fd, got;
    initial begin
        void'($value$plusargs("C=%s", fc)); void'($value$plusargs("X=%s", fin));
        void'($value$plusargs("OUT=%s", fo)); void'($value$plusargs("N=%d", n));
        $readmemh(fc, C); $readmemh(fin, X);
        fd = $fopen(fo, "w"); got = 0;
        @(negedge clk); rst_n = 1;
        for (i = 0; i < n + 3; i++) begin
            @(negedge clk);
            if (ov) begin $fdisplay(fd, "%0d %0d", lo, hi); got++; end
            iv = (i < n); if (i < n) begin codes = C[i]; act = X[i]; end
        end
        $fclose(fd); $finish;
    end
endmodule
