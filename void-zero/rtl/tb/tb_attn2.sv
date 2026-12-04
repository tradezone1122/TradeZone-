// A2 testbench: SIMD VPU + descriptor attention engine. Loads a memory image, starts the engine on +DESC, dumps memory.
module tb_attn2;
    parameter int L = 16, AW = 12, DMAX = 256;
    localparam int N = 1 << AW;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic cmd_valid, cmd_ready, done, done_err, busy, wr_en = 0, err_clr = 0, nonfinite, stall = 0;
    logic [4:0] cmd_op; logic [15:0] cmd_len, cmd_rows, cmd_stride; logic [31:0] cmd_a, cmd_b, cmd_d, cmd_s, wr_addr, rd_addr, h_ra = 0;
    logic [31:0] wr_data, rd_data, rd2_data, last_cycles, total_cycles; logic [3:0] err_code;
    logic start = 0, a_busy, a_done; logic [3:0] a_err; logic [31:0] desc, a_ra;
    logic [4:0] wr_cnt = 5'd1; logic [31:0] wr_wide = 32'd0, rd_wide;   // wide host port (WW = 1: unused)
    vz_vpu_simd #(.L(L), .AW(AW), .DMAX(DMAX)) vpu(.*);
    vz_attn2 at(.clk(clk), .rst_n(rst_n), .start(start), .desc(desc), .busy(a_busy), .done(a_done), .err(a_err),
        .mem_ra(a_ra), .mem_rd(rd_data), .m_valid(cmd_valid), .m_ready(cmd_ready), .m_op(cmd_op), .m_len(cmd_len),
        .m_rows(cmd_rows), .m_stride(cmd_stride), .m_a(cmd_a), .m_b(cmd_b), .m_d(cmd_d), .m_s(cmd_s), .m_done(done),
        .m_err(done_err), .m_code(err_code));
    assign rd_addr = a_busy ? a_ra : h_ra;
    integer sp, seed, j, f, cyc;
    always @(negedge clk) if (sp > 0 && busy) stall = ($urandom(seed) % 100) < sp; else stall = 0;
    always @(posedge clk) if (a_busy) cyc <= cyc + 1;
    logic [31:0] img [0:N-1];
    string memf, outf;
    initial begin
        if (!$value$plusargs("MEM=%s", memf) || !$value$plusargs("OUT=%s", outf) || !$value$plusargs("DESC=%d", desc))
            $fatal(1, "args");
        if (!$value$plusargs("STALL=%d", sp)) sp = 0;
        if (!$value$plusargs("SEED=%d", seed)) seed = 1;
        $readmemh(memf, img);
        #12 rst_n = 1;
        for (j = 0; j < N; j++) begin @(negedge clk); wr_en = 1; wr_addr = 32'(j); wr_data = img[j]; end
        @(negedge clk); wr_en = 0; cyc = 0;
        start = 1; @(negedge clk); start = 0;
        while (!a_done) @(negedge clk);
        $display("RESULT err=%0d cycles=%0d vpu_cycles=%0d nonfinite=%0d", a_err, cyc, total_cycles, nonfinite);
        f = $fopen(outf, "w");
        for (j = 0; j < N; j++) begin @(negedge clk); h_ra = 32'(j); @(negedge clk); $fdisplay(f, "%08h", rd_data); end
        $fclose(f);
        $finish;
    end
endmodule
