module tb_lane;
    logic clk = 0, rst_n = 0, iv = 0; logic [255:0] c; logic [511:0] a; logic ov; logic signed [31:0] d;
    vz_qmv_lane dut(.clk(clk), .rst_n(rst_n), .en(1'b1), .in_valid(iv), .codes(c), .act(a), .out_valid(ov), .dot(d));
    always #5 clk = ~clk;
    initial begin
        c = {32{8'hFF}}; a = {64{8'h81}};      // 15 * -127 * 64 = -121920
        #12 rst_n = 1; @(negedge clk) iv = 1; @(negedge clk) iv = 0;
        @(negedge clk); @(negedge clk);
        $display("dot=%0d (expect -121920)", d);
        $finish;
    end
endmodule
