// A-item testbench: DMA READ throughput under memory latency. rtl/vz_dma.sv (define absent) or rtl/vz_dma_mo.sv
// (+define DMA_MO) reading from rtl/tb/axi_mem_file.sv (multiple outstanding accepted, +LAT=<cycles> first-beat latency,
// DECERR beyond the file). Reads only (writes are covered by rtl/tb/tb_dma.sv).
//   +EXT=<binary image> +DESC=<hex: ext loc len per line> +NDESC=<n> +OLOC=<local dump> [+LAT=] [+GAP=]
module tb_dma_lat;
    localparam int LAW = 12;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic start = 0, dir = 0, busy, done; logic [31:0] ext; logic [15:0] loc, len, moved; logic [2:0] err;
    logic [31:0] n_bursts;
    logic l_we; logic [15:0] l_wa, l_ra; logic [31:0] l_wd, l_rd;
    logic [31:0] m_araddr, m_rdata, m_awaddr, m_wdata; logic [7:0] m_arlen, m_awlen; logic [2:0] m_arsize, m_awsize;
    logic [1:0] m_arburst, m_awburst, m_rresp, m_bresp = 0; logic m_arvalid, m_arready, m_rlast, m_rvalid, m_rready;
    logic m_awvalid, m_awready = 0, m_wlast, m_wvalid, m_wready = 0, m_bvalid = 0, m_bready; logic [3:0] m_wstrb;
`ifdef DMA_MO
    vz_dma_mo #(.OUTS(4), .MAXB(16), .LAW(LAW)) dut(.*);
`else
    vz_dma #(.MAXB(16), .LAW(LAW)) dut(.*);
`endif
    axi_mem_file #(.DW(32)) mem(.clk(clk), .rst_n(rst_n), .araddr(m_araddr), .arlen(m_arlen), .arvalid(m_arvalid),
        .arready(m_arready), .rdata(m_rdata), .rresp(m_rresp), .rlast(m_rlast), .rvalid(m_rvalid), .rready(m_rready));
    logic [31:0] lmem [0:(1<<LAW)-1];
    always_ff @(posedge clk) begin
        l_rd <= lmem[l_ra[LAW-1:0]];
        if (l_we) lmem[l_wa[LAW-1:0]] <= l_wd;
    end
    integer maxo = 0;                       // bursts accepted and not completed, from the DUT's own counter
`ifdef DMA_MO
    always @(negedge clk) if (32'(dut.outst) > maxo) maxo = 32'(dut.outst);
`else
    always @(negedge clk) if (dut.st == 3'd2 && maxo < 1) maxo = 1;      // vz_dma: one burst at a time (RD state)
`endif
    logic [63:0] desc [0:255];
    integer nd, d, cyc, j, f;
    string df, ol;
    initial begin
        if (!$value$plusargs("DESC=%s", df) || !$value$plusargs("NDESC=%d", nd) || !$value$plusargs("OLOC=%s", ol))
            $fatal(1, "args");
        $readmemh(df, desc);
        for (j = 0; j < (1 << LAW); j++) lmem[j] = 32'hDEADBEEF;
        #12 rst_n = 1;
        for (d = 0; d < nd; d++) begin
            @(negedge clk); {ext, loc, len} = desc[d]; maxo = 0;
            start = 1; @(negedge clk); start = 0; cyc = 1;
            while (!done) begin @(negedge clk); cyc++; end
            $display("DESC %0d err=%0d moved=%0d bursts=%0d cycles=%0d max_outstanding=%0d", d, err, moved, n_bursts, cyc, maxo);
            repeat (3) @(negedge clk);
        end
        f = $fopen(ol, "w"); for (j = 0; j < (1 << LAW); j++) $fdisplay(f, "%08h", lmem[j]); $fclose(f);
        $finish;
    end
endmodule
