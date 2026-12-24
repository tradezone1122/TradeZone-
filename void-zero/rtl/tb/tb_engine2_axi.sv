// Q4 testbench: the board wrapper rtl/vz_engine2_axi.sv driven ONLY through its AXI4-Lite port, as a host would:
// data memory loaded through MEM_ADDR / MEM_DATA, program through IMEM_*, 64-bit port bases set, START, STATUS polled
// (and the interrupt checked), counters and the whole result memory read back through MEM_DATA. Same plusargs and the
// same RESULT line as rtl/tb/tb_engine2.sv, so tools/vz_a5.py run_tb_engine2 runs the same bit-exact tests on it.
// The AXI memory models see the engine address (wrapper address - base); the bench checks the upper bits.
//   +MEM +NLOAD +PROG +NPROG +OUT +NDUMP +WOUT +EXT [+DEXT] [+GAP] [+LAT] [+MAXCYC] [+BUSYW: try a refused write]
//   [+PBASE=n: R2 resident programs — the program is loaded at instruction n, instructions 0..n-1 are filled with an
//    illegal opcode, and START_PC (0x070) = n; a wrapper that ignored START_PC would stop with err 9]
module tb_engine2_axi;
    parameter int AW = 18, L = 16, DMAX = 2048, IAW = 9, QACT_AW = 5, QMW = 1, QWDW = 256, MFS = 0, QOUTS = 4, VFP = 0,
                  DDW = 32, QMX = 0, QLANES = 16, QBANK_AW = 12, QMEM = 0, IMEM = 0, XU = 1;
    localparam int N = 1 << AW;
    localparam logic [63:0] WB = 64'h0000_0008_0000_0000, DB = 64'h0000_000C_0000_0000;   // board memory windows
    logic aclk = 0, aresetn = 0;
    always #5 aclk = ~aclk;
    // AXI-Lite
    logic [11:0] s_awaddr = 0, s_araddr = 0; logic s_awvalid = 0, s_wvalid = 0, s_bready = 0, s_arvalid = 0, s_rready = 0;
    logic [31:0] s_wdata = 0, s_rdata; logic [3:0] s_wstrb = 4'hF; logic s_awready, s_wready, s_bvalid, s_arready, s_rvalid;
    logic [1:0] s_bresp, s_rresp;
    // masters
    logic [63:0] mw_araddr, md_araddr, md_awaddr; logic [7:0] mw_arlen, md_arlen, md_awlen;
    logic [2:0] mw_arsize, md_arsize, md_awsize; logic [1:0] mw_arburst, md_arburst, md_awburst, mw_rresp, md_rresp, md_bresp;
    logic mw_arvalid, mw_arready, mw_rlast, mw_rvalid, mw_rready, md_arvalid, md_arready, md_rlast, md_rvalid, md_rready;
    logic md_awvalid, md_awready, md_wlast, md_wvalid, md_wready, md_bvalid, md_bready, irq;
    logic [QWDW-1:0] mw_rdata; logic [DDW-1:0] md_rdata, md_wdata; logic [DDW/8-1:0] md_wstrb;
    vz_engine2_axi #(.L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QMW(QMW), .QWDW(QWDW), .QOUTS(QOUTS),
                     .VFP(VFP), .DDW(DDW), .MFS(MFS), .QMX(QMX), .QLANES(QLANES), .QBANK_AW(QBANK_AW), .QMEM(QMEM),
                     .IMEM(IMEM), .XU(XU)) dut(.*, .tst_i(16'd0), .tst_o());
    logic [31:0] w_a32, d_a32;
    assign w_a32 = 32'(mw_araddr - WB);
    assign d_a32 = 32'(md_araddr - DB);
    integer bad_base = 0;
    always @(posedge aclk) begin
        if (mw_arvalid && (mw_araddr - WB) >> 32 != 0) bad_base = bad_base + 1;
        if (md_arvalid && (md_araddr - DB) >> 32 != 0) bad_base = bad_base + 1;
        if (md_awvalid && (md_awaddr - DB) >> 32 != 0) bad_base = bad_base + 1;
    end
    axi_mem_file #(.DW(QWDW), .DEPTH(QOUTS > 8 ? QOUTS : 8)) wext(.clk(aclk), .rst_n(aresetn), .araddr(w_a32),
        .arlen(mw_arlen), .arvalid(mw_arvalid), .arready(mw_arready), .rdata(mw_rdata), .rresp(mw_rresp),
        .rlast(mw_rlast), .rvalid(mw_rvalid), .rready(mw_rready));
    axi_mem_file #(.DW(DDW), .FILE_ARG("DEXT"), .SIZE_ARG("DEXTSIZE")) dext(.clk(aclk), .rst_n(aresetn), .araddr(d_a32),
        .arlen(md_arlen), .arvalid(md_arvalid), .arready(md_arready), .rdata(md_rdata), .rresp(md_rresp),
        .rlast(md_rlast), .rvalid(md_rvalid), .rready(md_rready));
    // DMA write sink (as tb_engine2)
    logic [31:0] wa; logic [8:0] wleft; logic wbusy = 0, bpend = 0;
    integer wf, nw = 0;
    always @(negedge aclk) begin
        md_awready <= !wbusy && !bpend; md_wready <= wbusy; md_bvalid <= bpend; md_bresp <= 2'b00;
    end
    always @(posedge aclk) begin
        if (md_awvalid && md_awready) begin wa <= 32'(md_awaddr - DB); wleft <= {1'b0, md_awlen} + 9'd1; wbusy <= 1; end
        if (md_wvalid && md_wready && wbusy) begin
            for (int k = 0; k < DDW / 32; k++)
                if (md_wstrb[4*k +: 4] == 4'hF) begin $fdisplay(wf, "%08h %08h", wa + 32'(4 * k), md_wdata[32*k +: 32]); nw = nw + 1; end
            wa <= wa + 32'(DDW / 8); wleft <= wleft - 9'd1;
            if (wleft == 1) begin wbusy <= 0; bpend <= 1; end
        end
        if (md_bvalid && md_bready) bpend <= 0;
    end
    // ---------------- AXI-Lite host BFM
    integer nslv = 0;
    task automatic lw(input logic [11:0] a, input logic [31:0] d);
        @(negedge aclk); s_awaddr = a; s_wdata = d; s_awvalid = 1; s_wvalid = 1;
        do @(posedge aclk); while (!(s_awready && s_wready));
        @(negedge aclk); s_awvalid = 0; s_wvalid = 0; s_bready = 1;
        while (!s_bvalid) @(negedge aclk);
        if (s_bresp != 2'b00) nslv = nslv + 1;
        @(negedge aclk); s_bready = 0;
    endtask
    task automatic lr(input logic [11:0] a, output logic [31:0] d);
        @(negedge aclk); s_araddr = a; s_arvalid = 1;
        do @(posedge aclk); while (!s_arready);
        @(negedge aclk); s_arvalid = 0; s_rready = 1;
        while (!s_rvalid) @(negedge aclk);
        d = s_rdata; if (s_rresp != 2'b00) nslv = nslv + 1;
        @(negedge aclk); s_rready = 0;
    endtask
    // ---------------- driver
    logic [31:0] img [0:N-1];
    logic [127:0] prog [0:(1<<IAW)-1];
    logic [31:0] st, v, c [0:8];
    integer np, j, f, nload, ndump, maxcyc, tout, cyc, irq_seen, slv_busy, pbase, spc_busy, spc_rb;
    string memf, progf, outf, woutf;
    initial begin
        if (!$value$plusargs("MEM=%s", memf) || !$value$plusargs("PROG=%s", progf) || !$value$plusargs("NPROG=%d", np) ||
            !$value$plusargs("OUT=%s", outf) || !$value$plusargs("WOUT=%s", woutf)) $fatal(1, "args");
        if (!$value$plusargs("NLOAD=%d", nload)) nload = N;
        if (!$value$plusargs("NDUMP=%d", ndump)) ndump = N;
        if (!$value$plusargs("MAXCYC=%d", maxcyc)) maxcyc = 200000000;
        wf = $fopen(woutf, "w");
        $readmemh(memf, img, 0, nload - 1); $readmemh(progf, prog, 0, np - 1);
        #12 aresetn = 1;
        lr(12'h000, v); if (v != 32'h565A_0003) $fatal(1, "ID %h", v);
        if (!$value$plusargs("PBASE=%d", pbase)) pbase = 0;
        lr(12'h070, v); if (v != 32'd0) $fatal(1, "START_PC reset value %h", v);
        lw(12'h060, WB[31:0]); lw(12'h064, WB[63:32]); lw(12'h068, DB[31:0]); lw(12'h06C, DB[63:32]);
        lw(12'h040, 32'd0);
        for (j = 0; j < nload; j++) lw(12'h044, img[j]);
        lw(12'h048, 32'd0);
        for (j = 0; j < pbase; j++) begin                     // poison below the resident program: illegal opcode 10
            lw(12'h04C, 32'd0); lw(12'h050, 32'd0); lw(12'h054, 32'd0); lw(12'h058, 32'h0A00_0000);
        end
        for (j = 0; j < np; j++) begin
            lw(12'h04C, prog[j][31:0]); lw(12'h050, prog[j][63:32]); lw(12'h054, prog[j][95:64]); lw(12'h058, prog[j][127:96]);
        end
        lw(12'h070, 32'(pbase)); lr(12'h070, v); spc_rb = int'(v);
        if (nslv != 0) $fatal(1, "SLVERR during load");
        lw(12'h034, 32'd3);                                   // interrupts on
        lw(12'h008, 32'd1);                                   // START
        // a host data write while running must be refused (SLVERR), never reach the engine
        // (+BUSYW=1: only for programs that run longer than a few cycles, else the write would land after the end)
        slv_busy = -1;
        if ($test$plusargs("BUSYW")) begin
            lw(12'h040, 32'd0); slv_busy = nslv; lw(12'h044, 32'hDEAD_BEEF); slv_busy = nslv - slv_busy;
        end
        spc_busy = -1;                                        // a START_PC write while running must be refused too
        if ($test$plusargs("BUSYW")) begin
            spc_busy = nslv; lw(12'h070, 32'd7); spc_busy = nslv - spc_busy;
        end
        cyc = 0; tout = 0; irq_seen = 0;
        st = 0;
        while (!st[1] && !tout) begin
            repeat (64) begin @(negedge aclk); cyc = cyc + 1; if (irq) irq_seen = 1; end
            lr(12'h00C, st);
            if (cyc >= maxcyc) tout = 1;
        end
        if (irq) irq_seen = 1;
        for (j = 0; j < 9; j++) lr(12'(12'h010 + 4 * j), c[j]);
        lr(12'h070, v);                                       // START_PC after the run (unchanged by a refused write)
        $display("RESULT timeout=%0d err=%0d qmv_err=%0d dma_err=%0d pc=%0d exec=%0d cycles=%0d vpu_cycles=%0d qmv_cycles=%0d dma_cycles=%0d att_cycles=%0d qmv_beats=%0d max_outstanding=%0d nonfinite=%0d dma_writes=%0d irq=%0d busy_write_refused=%0d werr=%0d bad_base=%0d start_pc=%0d start_pc_busy_refused=%0d start_pc_after=%0d",
                 tout, st[5:2], st[9:6], st[12:10], c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], st[13], nw,
                 irq_seen, slv_busy, st[15], bad_base, spc_rb, spc_busy, v);
        $fclose(wf);
        lw(12'h008, 32'd2);                                   // CLR
        lw(12'h040, 32'd0);
        f = $fopen(outf, "w");
        for (j = 0; j < ndump; j++) begin lr(12'h044, v); $fdisplay(f, "%08h", v); end
        $fclose(f);
        $finish;
    end
endmodule
