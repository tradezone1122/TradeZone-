// Testbench for rtl/vz_fp32.svh: reads +IN=<file> lines "op a b" (hex) and prints "R <hex>" per line.
// op 0 fp_mul, 1 fp_add, 2 f16_to_f32(a[15:0]), 3 i2f(a), 4 fpa_s3(fpa_s2(fpa_s1(a, b))) (3-stage adder, H1.1). Compared bit-exactly by tools/vz_hdl.py fp.
module tb_fp;
    `include "vz_fp32.svh"
    integer fd, n, op;
    logic [31:0] a, b, r;
    string fn;
    initial begin
        if (!$value$plusargs("IN=%s", fn)) fn = "fp_in.txt";
        fd = $fopen(fn, "r");
        while (!$feof(fd)) begin
            n = $fscanf(fd, "%d %h %h\n", op, a, b);
            if (n == 3) begin
                case (op)
                    0: r = fp_mul(a, b);
                    1: r = fp_add(a, b);
                    2: r = f16_to_f32(a[15:0]);
                    3: r = i2f(a);
                    default: r = fpa_s3(fpa_s2(fpa_s1(a, b)));
                endcase
                $display("R %h", r);
            end
        end
        $finish;
    end
endmodule
