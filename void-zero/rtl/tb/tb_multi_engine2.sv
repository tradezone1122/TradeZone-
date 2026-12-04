// Q6 testbench: rtl/vz_multi_engine2.sv driven as a host would, through the mesh port of node 0 only.
// Script (+SCRIPT, one command per line: "<op> <128-bit hex>"):
//   1 F  send flit F (waits for the VC's inj_ready)
//   2 F  wait until F[31:0] responses of command F[35:32] have arrived (any cmd if F[36] = 1)
//   3 F  poll: send STAT to (F[127:124], F[123:120]) until its STATR reports rx_words >= F[31:0]
// Every flit the host receives is written to +LOG as "<cycle> <flit>"; the host always accepts (both VCs).
// Each engine has its own AXI memory models over the same +EXT image (and a write sink logged to +WOUT).
module tb_multi_engine2;
    parameter int X = 2, Y = 2, AW = 16, L = 16, DMAX = 256, IAW = 9, QACT_AW = 5, QWDW = 256, DDW = 32;
    localparam int N = X * Y, NE = N - 1;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic h_inj_valid = 0; logic [127:0] h_inj_flit = 0; logic [1:0] h_inj_ready, h_ej_ready;
    logic h_ej_valid; logic [127:0] h_ej_flit;
    logic [NE*32-1:0] w_araddr, d_araddr, d_awaddr, e_cycles, e_refused; logic [NE*8-1:0] w_arlen, d_arlen, d_awlen;
    logic [NE-1:0] w_arvalid, w_arready, w_rlast, w_rvalid, w_rready, d_arvalid, d_arready, d_rlast, d_rvalid, d_rready;
    logic [NE-1:0] d_awvalid, d_awready, d_wlast, d_wvalid, d_wready, d_bvalid, d_bready, e_busy;
    logic [NE*QWDW-1:0] w_rdata; logic [NE*DDW-1:0] d_rdata, d_wdata; logic [NE*DDW/8-1:0] d_wstrb;
    logic [NE*2-1:0] w_rresp, d_rresp, d_bresp; logic [31:0] mesh_dropped;
    assign h_ej_ready = 2'b11;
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
    // ---------------- received flits
    integer lf, cyc = 0, nrx = 0, dbg;
    integer cnt [0:15];
    logic [31:0] stat_rx [0:15];          // last STATR rx_words per node (written only here)
    integer stat_cnt [0:15];
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (h_ej_valid && rst_n) begin
            $fdisplay(lf, "%0d %032h", cyc, h_ej_flit);
            nrx = nrx + 1;
            cnt[h_ej_flit[118:115]] = cnt[h_ej_flit[118:115]] + 1;
            if (h_ej_flit[118:115] == 4'd10) begin
                stat_rx[{h_ej_flit[110:107], 2'b00} + {2'b00, h_ej_flit[114:111]}] = h_ej_flit[31:0];
                stat_cnt[{h_ej_flit[110:107], 2'b00} + {2'b00, h_ej_flit[114:111]}] =
                    stat_cnt[{h_ej_flit[110:107], 2'b00} + {2'b00, h_ej_flit[114:111]}] + 1;
            end
        end
    end
    task automatic send(input logic [127:0] f);
        @(negedge clk); h_inj_flit = f; h_inj_valid = 1;
        do @(posedge clk); while (!h_inj_ready[f[119]]);
        @(negedge clk); h_inj_valid = 0;
    endtask
    // ---------------- script
    string sf, lfn, wfn;
    integer fd, op, r, maxcyc, tout, nops, pn0, pdone;
    logic [5:0] pnode;
    logic [127:0] a;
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
        while (!tout && $fscanf(fd, "%d %h\n", op, a) == 2) begin
            nops = nops + 1;
            if (op == 1) send(a);
            else if (op == 2) begin
                while (!tout && (a[36] ? nrx : cnt[a[35:32]]) < a[31:0]) begin
                    @(posedge clk); if (cyc >= maxcyc) tout = 1;
                end
            end else if (op == 3) begin
                // node index y * 4 + x (X <= 4 in this bench)
                pnode = {a[123:120], 2'b00} + {2'b00, a[127:124]};
                pdone = 0;
                while (!tout && !pdone) begin
                    pn0 = stat_cnt[pnode];
                    send({a[127:120], 1'b1, 4'd6, 4'd0, 4'd0, 11'd0, 32'd0, 32'd0, 32'd0});
                    while (stat_cnt[pnode] == pn0 && !tout) begin @(posedge clk); if (cyc >= maxcyc) tout = 1; end
                    pdone = stat_rx[pnode] >= a[31:0];
                    if (dbg) $display("POLL node %0d rx_words=%0d want=%0d cycle=%0d", pnode, stat_rx[pnode], a[31:0], cyc);
                    if (!pdone) repeat (20) @(posedge clk);
                end
            end
            if (cyc >= maxcyc) tout = 1;
        end
        repeat (50) @(posedge clk);
        $display("RESULT timeout=%0d cycles=%0d ops=%0d received=%0d dropped=%0d", tout, cyc, nops, nrx, mesh_dropped);
        for (int e = 0; e < NE; e++) $display("ENGINE %0d refused=%0d cycles=%0d busy=%0d", e, e_refused[e*32 +: 32],
                                             e_cycles[e*32 +: 32], e_busy[e]);
        $fclose(lf); $fclose(wf);
        $finish;
    end
endmodule
