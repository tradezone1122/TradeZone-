// H2 testbench: streams vectors from files through vz_q8_lane (one group per cycle, back-to-back) and vz_fp32_lane
// (rows of BEATS beats, back-to-back) and prints every result.  +Q8=<hex: 512-bit codes, 512-bit act> +NQ8=<n>
// +F32=<hex: 128-bit w, 128-bit x per beat> +NROW=<rows> +BEATS=<beats per row>
module tb_lanes;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic iv8 = 0, ov8; logic [511:0] c8, a8; logic signed [31:0] d8;
    vz_q8_lane q8(.clk(clk), .rst_n(rst_n), .en(1'b1), .in_valid(iv8), .codes(c8), .act(a8), .out_valid(ov8), .dot(d8));
    logic ivf = 0, ff = 0, lf = 0, ovf; logic [127:0] wf, xf; logic [31:0] yf;
    vz_fp32_lane #(.NE(4)) f32(.clk(clk), .rst_n(rst_n), .en(1'b1), .in_valid(ivf), .first(ff), .last(lf), .wv(wf), .xv(xf),
                               .out_valid(ovf), .y(yf));
    logic [1023:0] qv [0:4095];
    logic [255:0]  fv [0:65535];
    integer nq, nrow, beats, i, j, nout8 = 0, noutf = 0;
    string qf, f32f;
    always @(posedge clk) if (ov8) begin $display("Q8 %0d %0d", nout8, d8); nout8 <= nout8 + 1; end
    always @(posedge clk) if (ovf) begin $display("F32 %0d %08h", noutf, yf); noutf <= noutf + 1; end
    initial begin
        void'($value$plusargs("Q8=%s", qf)); void'($value$plusargs("NQ8=%d", nq));
        void'($value$plusargs("F32=%s", f32f)); void'($value$plusargs("NROW=%d", nrow)); void'($value$plusargs("BEATS=%d", beats));
        $readmemh(qf, qv); $readmemh(f32f, fv);
        #12 rst_n = 1;
        for (i = 0; i < nq; i++) begin
            @(negedge clk); iv8 = 1; {c8, a8} = qv[i];
        end
        @(negedge clk); iv8 = 0;
        for (i = 0; i < nrow; i++)
            for (j = 0; j < beats; j++) begin
                @(negedge clk); ivf = 1; ff = (j == 0); lf = (j == beats - 1); {wf, xf} = fv[i * beats + j];
            end
        @(negedge clk); ivf = 0; ff = 0; lf = 0;
        repeat (4) @(negedge clk);
        $display("RESULT q8=%0d f32=%0d", nout8, noutf);
        $finish;
    end
endmodule
