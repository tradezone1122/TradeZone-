// A5 testbench: VZX-H v2 engine (rtl/vz_engine2.sv) with a file-backed 256-bit AXI weight memory, a file-backed 32-bit
// AXI memory for DMA reads and an AXI write sink for DMA writes (logged, not visible to later reads: the model
// tools/vz_a5.py seq2_exec is used with programs that never read back what they wrote to external memory).
//   +MEM=<data memory hex> +NLOAD=<words to load> +PROG=<hex 128-bit> +NPROG=<n> +OUT=<dump> +NDUMP=<words>
//   +WOUT=<DMA write log> +EXT=<binary external image> [+GAP=%] [+HWE_AT=<cycle>: host write while running]
//   [+MAXCYC=<n>: watchdog, RESULT timeout=1]
module tb_engine2;
    parameter int AW = 18, L = 16, DMAX = 2048, IAW = 9, QACT_AW = 5, QMW = 1, QWDW = 256, MFS = 0, QOUTS = 4, VFP = 0, DDW = 32, QMX = 0,
                 QLANES = 16, QBANK_AW = 12, QMEM = 0, IMEM = 0, XU = 1;
    localparam int N = 1 << AW;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic imem_we = 0, h_we = 0, start = 0, busy, done, nonfinite;
    logic h_w2 = 0; logic [31:0] h_wd2 = 0, h_rd2; logic [15:0] start_pc = 0;
    logic [15:0] imem_addr, pc; logic [127:0] imem_data;
    logic [31:0] h_wa, h_wd, h_ra = 0, h_rd, n_exec, cycles, vpu_cycles, qmv_cycles, dma_cycles, att_cycles, qmv_beats,
                 qmv_max_outstanding;
    logic [3:0] err_code, qmv_err; logic [2:0] dma_err;
    logic [31:0] w_araddr; logic [7:0] w_arlen; logic [2:0] w_arsize; logic [1:0] w_arburst, w_rresp;
    logic w_arvalid, w_arready, w_rlast, w_rvalid, w_rready; logic [QWDW-1:0] w_rdata;
    logic [31:0] d_araddr, d_awaddr; logic [DDW-1:0] d_rdata, d_wdata; logic [7:0] d_arlen, d_awlen; logic [2:0] d_arsize, d_awsize;
    logic [1:0] d_arburst, d_awburst, d_rresp, d_bresp; logic d_arvalid, d_arready, d_rlast, d_rvalid, d_rready;
    logic d_awvalid, d_awready, d_wlast, d_wvalid, d_wready, d_bvalid, d_bready; logic [DDW/8-1:0] d_wstrb;
    vz_engine2 #(.L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QMW(QMW), .QWDW(QWDW), .MFS(MFS), .QOUTS(QOUTS), .VFP(VFP), .DDW(DDW), .QMX(QMX), .QLANES(QLANES), .QBANK_AW(QBANK_AW), .QMEM(QMEM), .IMEM(IMEM), .XU(XU)) dut(.*, .tst_i(16'd0), .tst_o());
    axi_mem_file #(.DW(QWDW), .DEPTH(QOUTS > 8 ? QOUTS : 8)) wext(.clk(clk), .rst_n(rst_n), .araddr(w_araddr), .arlen(w_arlen), .arvalid(w_arvalid),
        .arready(w_arready), .rdata(w_rdata), .rresp(w_rresp), .rlast(w_rlast), .rvalid(w_rvalid), .rready(w_rready));
    axi_mem_file #(.DW(DDW), .FILE_ARG("DEXT"), .SIZE_ARG("DEXTSIZE")) dext(.clk(clk), .rst_n(rst_n), .araddr(d_araddr), .arlen(d_arlen), .arvalid(d_arvalid),
        .arready(d_arready), .rdata(d_rdata), .rresp(d_rresp), .rlast(d_rlast), .rvalid(d_rvalid), .rready(d_rready));
    // ---------------- DMA write sink
    logic [31:0] wa; logic [8:0] wleft; logic wbusy = 0, bpend = 0;
    integer wf, nw = 0;
    always @(negedge clk) begin
        d_awready <= !wbusy && !bpend;
        d_wready  <= wbusy;
        d_bvalid  <= bpend;
        d_bresp   <= 2'b00;
    end
    always @(posedge clk) begin
        if (d_awvalid && d_awready) begin wa <= d_awaddr; wleft <= {1'b0, d_awlen} + 9'd1; wbusy <= 1; end
        if (d_wvalid && d_wready && wbusy) begin
            for (int k = 0; k < DDW / 32; k++)                   // one line per strobed word (DDW = 32: every beat)
                if (d_wstrb[4*k +: 4] == 4'hF) begin $fdisplay(wf, "%08h %08h", wa + 32'(4 * k), d_wdata[32*k +: 32]); nw = nw + 1; end
            wa <= wa + 32'(DDW / 8); wleft <= wleft - 9'd1;
            if (wleft == 1) begin wbusy <= 0; bpend <= 1; end
        end
        if (d_bvalid && d_bready) bpend <= 0;
    end
    // ---------------- driver
    logic [31:0] img [0:N-1];
    logic [127:0] prog [0:(1<<IAW)-1];
    integer np, j, f, nload, ndump, hwe_at, cyc, maxcyc, tout;
    string memf, progf, outf, woutf;
    initial begin
        if (!$value$plusargs("MEM=%s", memf) || !$value$plusargs("PROG=%s", progf) || !$value$plusargs("NPROG=%d", np) ||
            !$value$plusargs("OUT=%s", outf) || !$value$plusargs("WOUT=%s", woutf)) $fatal(1, "args");
        if (!$value$plusargs("NLOAD=%d", nload)) nload = N;
        if (!$value$plusargs("NDUMP=%d", ndump)) ndump = N;
        if (!$value$plusargs("HWE_AT=%d", hwe_at)) hwe_at = -1;
        if (!$value$plusargs("MAXCYC=%d", maxcyc)) maxcyc = 200000000;
        wf = $fopen(woutf, "w");
        $readmemh(memf, img, 0, nload - 1); $readmemh(progf, prog, 0, np - 1);
        #12 rst_n = 1;
        for (j = 0; j < nload; j++) begin @(negedge clk); h_we = 1; h_wa = 32'(j); h_wd = img[j]; end
        @(negedge clk); h_we = 0;
        for (j = 0; j < np; j++) begin @(negedge clk); imem_we = 1; imem_addr = 16'(j); imem_data = prog[j]; end
        @(negedge clk); imem_we = 0; start = 1; @(negedge clk); start = 0;
        cyc = 0; tout = 0;
        while (!done && !tout) begin
            @(negedge clk); cyc = cyc + 1;
            h_we = (cyc == hwe_at); h_wa = 32'd0; h_wd = 32'd0;
            if (cyc >= maxcyc) tout = 1;          // watchdog: reported, never hidden
        end
        h_we = 0;
        $display("RESULT timeout=%0d err=%0d qmv_err=%0d dma_err=%0d pc=%0d exec=%0d cycles=%0d vpu_cycles=%0d qmv_cycles=%0d dma_cycles=%0d att_cycles=%0d qmv_beats=%0d max_outstanding=%0d nonfinite=%0d dma_writes=%0d",
                 tout, err_code, qmv_err, dma_err, pc, n_exec, cycles, vpu_cycles, qmv_cycles, dma_cycles, att_cycles, qmv_beats,
                 qmv_max_outstanding, nonfinite, nw);
        $fclose(wf);
        f = $fopen(outf, "w");
        for (j = 0; j < ndump; j++) begin @(negedge clk); h_ra = 32'(j); @(negedge clk); $fdisplay(f, "%08h", h_rd); end
        $fclose(f);
        $finish;
    end
endmodule
