// Testbench of the VOID ZERO PROCESSOR SoC v0 (rtl/vz_soc_top.sv): boot ROM image (+ROM), boot flash image (+FLASH,
// +FLWAIT read latency), per-engine AXI memory models from the existing rtl/tb/axi_mem_file.sv clocked by the
// cluster's mem_clk (+EXT / +EXTSIZE, +LAT / +GAP), a thermal sensor schedule (+TEMP0, +TEMP1 from cycle +TEMPAT, back to
// +TEMP0 at cycle +TEMPBACK), ECC fault injection into the SRAM (+ECCAT cycle, +ECCADDR word, +ECCMASK). Logs every
// flit the firmware copies to the trace port to +LOG ("<cycle> <flit>"), echoes the console, and ends on the firmware's
// END write (+MAXCYC guard).
module tb_soc;
    parameter int X = 2, Y = 2, AW = 16, L = 16, DMAX = 256, IAW = 9, QACT_AW = 5, QWDW = 256, DDW = 32;
    localparam int NE = X * Y - 1;
    logic clk = 0, por_n = 0;
    always #5 clk = ~clk;
    logic [7:0] temp_c = 8'd40; logic ext_irq = 0; logic therm_trip; logic [7:0] vid;
    logic fl_req, fl_ack = 0; logic [21:0] fl_addr; logic [31:0] fl_rdata = 0;
    logic con_valid, trace_valid, dbg_end; logic [7:0] con_data; logic [127:0] trace_flit; logic [31:0] dbg_code;
    logic ecc_f_we = 0; logic [13:0] ecc_f_addr = 0; logic [38:0] ecc_f_mask = 0;
    logic mem_clk, mem_rst_n;
    logic [NE*32-1:0] w_araddr, d_araddr, d_awaddr, e_cycles, e_refused; logic [NE*8-1:0] w_arlen, d_arlen, d_awlen;
    logic [NE-1:0] w_arvalid, w_arready, w_rlast, w_rvalid, w_rready, d_arvalid, d_arready, d_rlast, d_rvalid, d_rready;
    logic [NE-1:0] d_awvalid, d_awready, d_wlast, d_wvalid, d_wready, d_bvalid, d_bready, e_busy;
    logic [NE*QWDW-1:0] w_rdata; logic [NE*DDW-1:0] d_rdata, d_wdata; logic [NE*DDW/8-1:0] d_wstrb;
    logic [NE*2-1:0] w_rresp, d_rresp, d_bresp; logic [31:0] mesh_dropped;
    logic rvfi_valid, rvfi_trap; logic [31:0] rvfi_pc, rvfi_cause;
    vz_soc_top #(.X(X), .Y(Y), .L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QWDW(QWDW), .DDW(DDW)) dut(.*);
    genvar g;
    generate
        for (g = 0; g < NE; g++) begin : mem
            axi_mem_file #(.DW(QWDW)) wext(.clk(mem_clk), .rst_n(mem_rst_n), .araddr(w_araddr[g*32 +: 32]),
                .arlen(w_arlen[g*8 +: 8]), .arvalid(w_arvalid[g]), .arready(w_arready[g]), .rdata(w_rdata[g*QWDW +: QWDW]),
                .rresp(w_rresp[g*2 +: 2]), .rlast(w_rlast[g]), .rvalid(w_rvalid[g]), .rready(w_rready[g]));
            axi_mem_file #(.DW(DDW), .FILE_ARG("DEXT"), .SIZE_ARG("DEXTSIZE")) dext(.clk(mem_clk), .rst_n(mem_rst_n),
                .araddr(d_araddr[g*32 +: 32]), .arlen(d_arlen[g*8 +: 8]), .arvalid(d_arvalid[g]), .arready(d_arready[g]),
                .rdata(d_rdata[g*DDW +: DDW]), .rresp(d_rresp[g*2 +: 2]), .rlast(d_rlast[g]), .rvalid(d_rvalid[g]),
                .rready(d_rready[g]));
            logic [8:0] wleft; logic wbusy = 0, bpend = 0;
            always @(negedge mem_clk) begin
                d_awready[g] <= !wbusy && !bpend; d_wready[g] <= wbusy; d_bvalid[g] <= bpend; d_bresp[g*2 +: 2] <= 2'b00;
            end
            always @(posedge mem_clk) begin
                if (d_awvalid[g] && d_awready[g]) begin wleft <= {1'b0, d_awlen[g*8 +: 8]} + 9'd1; wbusy <= 1; end
                if (d_wvalid[g] && d_wready[g] && wbusy) begin
                    wleft <= wleft - 9'd1;
                    if (wleft == 1) begin wbusy <= 0; bpend <= 1; end
                end
                if (d_bvalid[g] && d_bready[g]) bpend <= 0;
            end
        end
    endgenerate
    // boot flash model
    logic [31:0] flash [0:65535]; integer flwait = 2, fcnt = -1; logic [21:0] fa;
    always @(posedge clk) begin
        fl_ack <= 0;
        if (fl_req) begin fcnt <= flwait; fa <= fl_addr; end
        else if (fcnt > 0) fcnt <= fcnt - 1;
        else if (fcnt == 0) begin fl_ack <= 1; fl_rdata <= flash[fa[15:0]]; fcnt <= -1; end
    end
    integer lf, cyc = 0, maxcyc = 20000000, t0 = 40, t1 = 40, tat = -1, tback = -1, eat = -1, ntrap = 0, nirq = 0, trip_cyc = -1;
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (cyc == tat) temp_c <= t1[7:0];
        if (cyc == tback) temp_c <= t0[7:0];
        ecc_f_we <= (cyc == eat);
        if (therm_trip && trip_cyc < 0) trip_cyc <= cyc;
        if (rvfi_valid && rvfi_trap) begin ntrap <= ntrap + 1; if (rvfi_cause[31]) nirq <= nirq + 1; end
        if (con_valid) $write("%c", con_data);
        if (trace_valid) $fdisplay(lf, "%0d %032h", cyc, trace_flit);
        if (dbg_end || cyc >= maxcyc) begin
            $display("SOCEND code=%0d cycles=%0d maxcyc_hit=%0d traps=%0d interrupts=%0d trip_cycle=%0d mesh_dropped=%0d vid=%0d",
                     dbg_code, cyc, cyc >= maxcyc, ntrap, nirq, trip_cyc, mesh_dropped, vid);
            for (int e = 0; e < NE; e++) $display("ENGINE %0d refused=%0d cycles=%0d busy=%0d", e, e_refused[e*32 +: 32],
                                                 e_cycles[e*32 +: 32], e_busy[e]);
            $fclose(lf); $finish;
        end
    end
    initial begin
        string f; integer ea, em_lo, em_hi;
        for (int i = 0; i < 65536; i++) flash[i] = 0;
        if (!$value$plusargs("FLASH=%s", f)) $fatal(1, "+FLASH"); $readmemh(f, flash);
        if (!$value$plusargs("LOG=%s", f)) $fatal(1, "+LOG"); lf = $fopen(f, "w");
        void'($value$plusargs("FLWAIT=%d", flwait)); void'($value$plusargs("MAXCYC=%d", maxcyc));
        void'($value$plusargs("TEMP0=%d", t0)); void'($value$plusargs("TEMP1=%d", t1));
        void'($value$plusargs("TEMPAT=%d", tat)); void'($value$plusargs("TEMPBACK=%d", tback));
        temp_c = t0[7:0];
        if ($value$plusargs("ECCAT=%d", eat)) begin
            void'($value$plusargs("ECCADDR=%d", ea)); ecc_f_addr = ea[13:0];
            em_lo = 0; em_hi = 0; void'($value$plusargs("ECCMLO=%d", em_lo)); void'($value$plusargs("ECCMHI=%d", em_hi));
            ecc_f_mask = {em_hi[6:0], em_lo[31:0]};
        end
        #22 por_n = 1;
    end
endmodule
