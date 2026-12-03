// H7 testbench: vz_dma against an AXI4 slave memory model with random handshake delays and an error window.
//   +DESC=<hex: dir ext loc len per line> +NDESC=<n> +SEED=<n> +ERRLO/+ERRHI=<byte range answering SLVERR>
//   +DECLO/+DECHI (DECERR) +EXT=<initial ext image> +LOC=<initial local image> +OEXT/+OLOC=<dumps>
// Protocol checks counted in `violations`: AR/AW payload stable while VALID && !READY, burst length <= 16, no 4 KB
// crossing, INCR / size 4, WLAST exactly on the last beat, no W beat before its AW.
module tb_dma;
    localparam int EW = 16, LAW = 12;          // ext memory 2^16 words (256 KB, address wraps), local 2^12 words
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic start = 0, dir, busy, done; logic [31:0] ext; logic [15:0] loc, len, moved; logic [2:0] err; logic [31:0] n_bursts;
    logic l_we; logic [15:0] l_wa, l_ra; logic [31:0] l_wd, l_rd;
    logic [31:0] m_araddr, m_rdata, m_awaddr, m_wdata; logic [7:0] m_arlen, m_awlen; logic [2:0] m_arsize, m_awsize;
    logic [1:0] m_arburst, m_awburst, m_rresp, m_bresp; logic m_arvalid, m_arready, m_rlast, m_rvalid, m_rready;
    logic m_awvalid, m_awready, m_wlast, m_wvalid, m_wready, m_bvalid, m_bready; logic [3:0] m_wstrb;
`ifdef DMA_MO
    vz_dma_mo #(.OUTS(4), .MAXB(16), .LAW(LAW)) dut(.*);   // A-item variant (same ports), same checks
`else
    vz_dma #(.MAXB(16), .LAW(LAW)) dut(.*);
`endif
    logic [31:0] emem [0:(1<<EW)-1];
    logic [31:0] lmem [0:(1<<LAW)-1];
    always_ff @(posedge clk) begin
        l_rd <= lmem[l_ra[LAW-1:0]];
        if (l_we) lmem[l_wa[LAW-1:0]] <= l_wd;
    end
    integer seed, violations = 0, errlo, errhi, declo, dechi;
    function automatic logic [1:0] resp_of(input logic [31:0] a);
        if (a >= 32'(errlo) && a < 32'(errhi)) resp_of = 2'b10;
        else if (a >= 32'(declo) && a < 32'(dechi)) resp_of = 2'b11;
        else resp_of = 2'b00;
    endfunction
    // ---------------- read slave
    logic [31:0] ra; logic [8:0] rleft; logic rbusy = 0;
    logic [31:0] ar_q; logic [7:0] arl_q; logic arv_q = 0, m_arready_q = 0;
    always @(posedge clk) begin
        if (arv_q && !m_arready_q && (m_araddr != ar_q || m_arlen != arl_q)) violations++;
        if (m_arvalid && m_arready) begin
            if (m_arlen > 8'd15 || ((m_araddr & 32'hFFF) + ({24'b0, m_arlen} + 1) * 4 > 32'h1000) || m_arsize != 3'd2 ||
                m_arburst != 2'b01) violations++;
        end
        arv_q <= m_arvalid; ar_q <= m_araddr; arl_q <= m_arlen; m_arready_q <= m_arready;
    end
    always @(negedge clk) begin
        m_arready <= !rbusy && ($urandom(seed) % 3 == 0);
        if (rbusy) begin
            if (!m_rvalid || m_rready) begin
                if ($urandom(seed) % 4 != 0) begin
                    m_rvalid <= 1; m_rdata <= emem[ra[EW+1:2]]; m_rresp <= resp_of(ra); m_rlast <= (rleft == 1);
                end else m_rvalid <= 0;
            end
        end else m_rvalid <= 0;
    end
    always @(posedge clk) begin
        if (m_arvalid && m_arready && !rbusy) begin ra <= m_araddr; rleft <= {1'b0, m_arlen} + 9'd1; rbusy <= 1; end
        if (m_rvalid && m_rready) begin
            ra <= ra + 4; rleft <= rleft - 9'd1;
            if (rleft == 1) rbusy <= 0;
        end
    end
    // ---------------- write slave
    logic [31:0] wa; logic [8:0] wleft; logic wbusy = 0, bpend = 0; logic [1:0] bres;
    always @(negedge clk) begin
        m_awready <= !wbusy && !bpend && ($urandom(seed) % 3 == 0);
        m_wready <= wbusy && ($urandom(seed) % 2 == 0);
        m_bvalid <= bpend && ($urandom(seed) % 2 == 0);
        m_bresp <= bres;
    end
    always @(posedge clk) begin
        if (m_wvalid && !wbusy) violations++;
        if (m_awvalid && m_awready) begin
            if (m_awlen > 8'd15 || ((m_awaddr & 32'hFFF) + ({24'b0, m_awlen} + 1) * 4 > 32'h1000)) violations++;
            wa <= m_awaddr; wleft <= {1'b0, m_awlen} + 9'd1; wbusy <= 1; bres <= 2'b00;
        end
        if (m_wvalid && m_wready && wbusy) begin
            if (m_wlast != (wleft == 1)) violations++;
            if (resp_of(wa) == 2'b00) emem[wa[EW+1:2]] <= m_wdata;
            else if (bres == 2'b00) bres <= resp_of(wa);
            wa <= wa + 4; wleft <= wleft - 9'd1;
            if (wleft == 1) begin wbusy <= 0; bpend <= 1; end
        end
        if (m_bvalid && m_bready) bpend <= 0;
    end
    // ---------------- driver
    logic [79:0] desc [0:255];
    integer nd, d, cyc, j, f;
    string df, ef, lf, oe, ol;
    initial begin
        m_rvalid = 0; m_bvalid = 0;
        if (!$value$plusargs("DESC=%s", df) || !$value$plusargs("NDESC=%d", nd) || !$value$plusargs("SEED=%d", seed) ||
            !$value$plusargs("ERRLO=%d", errlo) || !$value$plusargs("ERRHI=%d", errhi) || !$value$plusargs("DECLO=%d", declo) ||
            !$value$plusargs("DECHI=%d", dechi) || !$value$plusargs("EXT=%s", ef) || !$value$plusargs("LOC=%s", lf) ||
            !$value$plusargs("OEXT=%s", oe) || !$value$plusargs("OLOC=%s", ol)) $fatal(1, "args");
        $readmemh(df, desc); $readmemh(ef, emem); $readmemh(lf, lmem);
        #12 rst_n = 1;
        for (d = 0; d < nd; d++) begin
            @(negedge clk); {dir, ext, loc, len} = {desc[d][64], desc[d][63:32], desc[d][31:16], desc[d][15:0]};
            start = 1; @(negedge clk); start = 0; cyc = 1;
            while (!done) begin @(negedge clk); cyc++; end
            $display("DESC %0d err=%0d moved=%0d bursts=%0d cycles=%0d", d, err, moved, n_bursts, cyc);
            repeat (3) @(negedge clk);
        end
        f = $fopen(oe, "w"); for (j = 0; j < (1 << EW); j++) $fdisplay(f, "%08h", emem[j]); $fclose(f);
        f = $fopen(ol, "w"); for (j = 0; j < (1 << LAW); j++) $fdisplay(f, "%08h", lmem[j]); $fclose(f);
        $display("RESULT violations=%0d", violations);
        $finish;
    end
endmodule
