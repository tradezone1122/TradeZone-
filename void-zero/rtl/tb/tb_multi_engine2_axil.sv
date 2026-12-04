// R2 testbench: rtl/vz_multi_engine2.sv behind the AXI4-Lite host bridge rtl/vz_mesh_host_axil.sv, driven ONLY through
// AXI4-Lite as a driver would (docs/VOID_ZERO_FPGA_DEPLOYMENT.md describes the same procedure): TX_W0..3 to send, RX_COUNT /
// RX_W0..3 to receive, response credits (at most RXD responses outstanding), TX_FREE polling, the DONE interrupt.
// Same script / log / RESULT format as rtl/tb/tb_multi_engine2.sv (tools/vz_multi.py run_multi).
// Script (+SCRIPT, one command per line: "<op> <128-bit hex>"):
//   1 F  send flit F (waits for the VC's inj_ready)
//   2 F  wait until F[31:0] responses of command F[35:32] have arrived (any cmd if F[36] = 1)
//   3 F  poll: send STAT to (F[127:124], F[123:120]) until its STATR reports rx_words >= F[31:0]
// Every flit the host receives is written to +LOG as "<cycle> <flit>"; the host always accepts (both VCs).
// Each engine has its own AXI memory models over the same +EXT image (and a write sink logged to +WOUT).
module tb_multi_engine2_axil;
    parameter int RXD = 64, TXD = 16;
    parameter int X = 2, Y = 2, AW = 16, L = 16, DMAX = 256, IAW = 9, QACT_AW = 5, QWDW = 256, DDW = 32;
    localparam int N = X * Y, NE = N - 1;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic h_inj_valid; logic [127:0] h_inj_flit; logic [1:0] h_inj_ready, h_ej_ready;
    logic h_ej_valid; logic [127:0] h_ej_flit;
    logic [NE*32-1:0] w_araddr, d_araddr, d_awaddr, e_cycles, e_refused; logic [NE*8-1:0] w_arlen, d_arlen, d_awlen;
    logic [NE-1:0] w_arvalid, w_arready, w_rlast, w_rvalid, w_rready, d_arvalid, d_arready, d_rlast, d_rvalid, d_rready;
    logic [NE-1:0] d_awvalid, d_awready, d_wlast, d_wvalid, d_wready, d_bvalid, d_bready, e_busy;
    logic [NE*QWDW-1:0] w_rdata; logic [NE*DDW-1:0] d_rdata, d_wdata; logic [NE*DDW/8-1:0] d_wstrb;
    logic [NE*2-1:0] w_rresp, d_rresp, d_bresp; logic [31:0] mesh_dropped;
    // AXI-Lite host side
    logic [11:0] s_awaddr = 0, s_araddr = 0; logic s_awvalid = 0, s_wvalid = 0, s_bready = 0, s_arvalid = 0, s_rready = 0;
    logic [31:0] s_wdata = 0, s_rdata; logic [3:0] s_wstrb = 4'hF; logic s_awready, s_wready, s_bvalid, s_arready, s_rvalid;
    logic [1:0] s_bresp, s_rresp; logic irq;
    vz_mesh_host_axil #(.X(X), .Y(Y), .TXD(TXD), .RXD(RXD)) br(.aclk(clk), .aresetn(rst_n), .*);
    vz_multi_engine2 #(.X(X), .Y(Y), .L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QWDW(QWDW),
                       .DDW(DDW)) dut(.*);
    integer wf;
    genvar g;
    generate
        for (g = 0; g < NE; g++) begin : mem
            axi_mem_file #(.DW(QWDW)) wext(.clk(clk), .rst_n(rst_n), .araddr(w_araddr[g*32 +: 32]),
                .arlen(w_arlen[g*8 +: 8]), .arvalid(w_arvalid[g]), .arready(w_arready[g]), .rdata(w_rdata[g*QWDW +: QWDW]),
                .rresp(w_rresp[g*2 +: 2]), .rlast(w_rlast[g]), .rvalid(w_rvalid[g]), .rready(w_rready[g]));
            axi_mem_file #(.DW(DDW), .FILE_ARG("DEXT"), .SIZE_ARG("DEXTSIZE")) dext(.clk(clk), .rst_n(rst_n),
                .araddr(d_araddr[g*32 +: 32]), .arlen(d_arlen[g*8 +: 8]), .arvalid(d_arvalid[g]), .arready(d_arready[g]),
                .rdata(d_rdata[g*DDW +: DDW]), .rresp(d_rresp[g*2 +: 2]), .rlast(d_rlast[g]), .rvalid(d_rvalid[g]),
                .rready(d_rready[g]));
            logic [31:0] wa; logic [8:0] wleft; logic wbusy = 0, bpend = 0;
            always @(negedge clk) begin
                d_awready[g] <= !wbusy && !bpend; d_wready[g] <= wbusy; d_bvalid[g] <= bpend; d_bresp[g*2 +: 2] <= 2'b00;
            end
            always @(posedge clk) begin
                if (d_awvalid[g] && d_awready[g]) begin wa <= d_awaddr[g*32 +: 32]; wleft <= {1'b0, d_awlen[g*8 +: 8]} + 9'd1; wbusy <= 1; end
                if (d_wvalid[g] && d_wready[g] && wbusy) begin
                    for (int k = 0; k < DDW / 32; k++)
                        if (d_wstrb[g*DDW/8 + 4*k +: 4] == 4'hF) $fdisplay(wf, "%0d %08h %08h", g, wa + 32'(4 * k), d_wdata[g*DDW + 32*k +: 32]);
                    wa <= wa + 32'(DDW / 8); wleft <= wleft - 9'd1;
                    if (wleft == 1) begin wbusy <= 0; bpend <= 1; end
                end
                if (d_bvalid[g] && d_bready[g]) bpend <= 0;
            end
        end
    endgenerate
    // ---------------- AXI-Lite driver
    integer lf, cyc = 0, nrx = 0, dbg, nw = 0, nr = 0, outst = 0, irq_seen = 0, maxout = 0;
    integer cnt [0:15];
    logic [31:0] stat_rx [0:15];
    integer stat_cnt [0:15];
    always @(posedge clk) begin cyc <= cyc + 1; if (irq) irq_seen <= irq_seen + 1; end
    task automatic axw(input logic [11:0] a, input logic [31:0] d, output logic [1:0] resp);
        @(negedge clk); s_awaddr = a; s_wdata = d; s_awvalid = 1; s_wvalid = 1; s_bready = 1;
        do @(posedge clk); while (!(s_awready && s_wready));
        @(negedge clk); s_awvalid = 0; s_wvalid = 0;
        while (!s_bvalid) @(posedge clk);
        resp = s_bresp;
        @(negedge clk); s_bready = 0; nw = nw + 1;
    endtask
    task automatic axr(input logic [11:0] a, output logic [31:0] d, output logic [1:0] resp);
        @(negedge clk); s_araddr = a; s_arvalid = 1; s_rready = 1;
        do @(posedge clk); while (!s_arready);
        @(negedge clk); s_arvalid = 0;
        while (!s_rvalid) @(posedge clk);
        d = s_rdata; resp = s_rresp;
        @(negedge clk); s_rready = 0; nr = nr + 1;
    endtask
    task automatic drain();
        logic [31:0] n, w0, w1, w2, w3; logic [1:0] r; logic [127:0] f; integer nd;
        axr(12'h040, n, r);
        for (int k = 0; k < int'(n); k++) begin
            axr(12'h030, w0, r); axr(12'h034, w1, r); axr(12'h038, w2, r); axr(12'h03C, w3, r);
            f = {w3, w2, w1, w0};
            $fdisplay(lf, "%0d %032h", cyc, f);
            nrx = nrx + 1;
            cnt[f[118:115]] = cnt[f[118:115]] + 1;
            if (f[118:115] >= 4'd9 && f[118:115] <= 4'd12) outst = outst - 1;
            if (f[118:115] == 4'd10) begin
                nd = {f[110:107], 2'b00} + {2'b00, f[114:111]};
                stat_rx[nd] = f[31:0]; stat_cnt[nd] = stat_cnt[nd] + 1;
            end
        end
    endtask
    task automatic send(input logic [127:0] f);
        logic [31:0] fr; logic [1:0] r; logic resp_cmd;
        resp_cmd = f[118:115] == 4'd4 || f[118:115] == 4'd5 || f[118:115] == 4'd6 || f[118:115] == 4'd7 ||
                   f[118:115] == 4'd13;
        if (resp_cmd) while (outst >= RXD) drain();                    // response credits
        fr = 0;
        while (fr == 0) begin axr(12'h020, fr, r); if (fr == 0) drain(); end
        axw(12'h010, f[31:0], r); axw(12'h014, f[63:32], r); axw(12'h018, f[95:64], r); axw(12'h01C, f[127:96], r);
        if (r != 2'b00) $fatal(1, "TX refused");
        if (resp_cmd) begin outst = outst + 1; if (outst > maxout) maxout = outst; end
    endtask
    // ---------------- script
    string sf, lfn, wfn;
    integer fd, op, maxcyc, tout, nops, pn0, pdone;
    logic [5:0] pnode;
    logic [127:0] a;
    logic [31:0] v; logic [1:0] rr;
    initial begin
        for (int i = 0; i < 16; i++) begin cnt[i] = 0; stat_cnt[i] = 0; stat_rx[i] = 0; end
        dbg = $test$plusargs("DBG");
        if (!$value$plusargs("SCRIPT=%s", sf) || !$value$plusargs("LOG=%s", lfn) || !$value$plusargs("WOUT=%s", wfn))
            $fatal(1, "args");
        if (!$value$plusargs("MAXCYC=%d", maxcyc)) maxcyc = 50000000;
        lf = $fopen(lfn, "w"); wf = $fopen(wfn, "w");
        fd = $fopen(sf, "r");
        tout = 0; nops = 0;
        #12 rst_n = 1;
        axr(12'h000, v, rr); if (v != 32'h565A_0101) $fatal(1, "bridge ID %h", v);
        axw(12'h044, 32'd2, rr);                                        // IRQ on DONE
        while (!tout && $fscanf(fd, "%d %h\n", op, a) == 2) begin
            nops = nops + 1;
            if (op == 1) send(a);
            else if (op == 2) begin
                while (!tout && (a[36] ? nrx : cnt[a[35:32]]) < a[31:0]) begin
                    drain(); if (cyc >= maxcyc) tout = 1;
                end
            end else if (op == 3) begin
                pnode = {a[123:120], 2'b00} + {2'b00, a[127:124]};
                pdone = 0;
                while (!tout && !pdone) begin
                    pn0 = stat_cnt[pnode];
                    send({a[127:120], 1'b1, 4'd6, 4'd0, 4'd0, 11'd0, 32'd0, 32'd0, 32'd0});
                    while (stat_cnt[pnode] == pn0 && !tout) begin drain(); if (cyc >= maxcyc) tout = 1; end
                    pdone = stat_rx[pnode] >= a[31:0];
                end
            end
            if (cyc >= maxcyc) tout = 1;
        end
        repeat (50) @(posedge clk);
        drain();
        axr(12'h04C, v, rr);
        $display("BRIDGE rx_dropped=%0d axil_writes=%0d axil_reads=%0d max_outstanding=%0d irq_cycles=%0d", v, nw, nr,
                 maxout, irq_seen);
        $display("RESULT timeout=%0d cycles=%0d ops=%0d received=%0d dropped=%0d", tout, cyc, nops, nrx, mesh_dropped + v);
        for (int e = 0; e < NE; e++) $display("ENGINE %0d refused=%0d cycles=%0d busy=%0d", e, e_refused[e*32 +: 32],
                                             e_cycles[e*32 +: 32], e_busy[e]);
        $fclose(lf); $fclose(wf);
        $finish;
    end
endmodule
