// VOID ZERO RTL — Q6: multi-engine top. An X x Y virtual-channel mesh (rtl/vz_mesh_vc.sv, V = 2, FW = 128, XY routing)
// with the host port at node 0 (x 0, y 0) and one engine2 (rtl/vz_engine2.sv) + node agent (rtl/vz_engine2_node.sv) at
// every other node (NE = X*Y - 1 engines). Every engine has its own AXI weight / data masters (exposed per engine, so a
// board can give each engine its own memory channel or share one through an interconnect).
// The host drives the mesh local port of node 0 directly (inj_* / ej_*): load data / programs, start, read back,
// and peer-to-peer COPY between engines (engine memory -> engine memory over the mesh, no host copy).
// Message classes and the deadlock-freedom argument: rtl/vz_engine2_node.sv, docs/VOID_ZERO_MULTI_ENGINE.md.
// R2: data flits carry WN = 2 words when DDW >= 64 (the engines' 2-word host port), else 1; COPYM multicast; WR2;
// START carries the start instruction (resident programs).
// HDL simulation only (tests/test_rtl_multi_engine.py); no frequency or bandwidth claim.
module vz_multi_engine2 #(
    parameter int X = 2, parameter int Y = 2,
    parameter int L = 16, parameter int AW = 16, parameter int DMAX = 256, parameter int IAW = 9,
    parameter int QACT_AW = 5, parameter int QMW = 1, parameter int QWDW = 256, parameter int QOUTS = 4,
    parameter int VFP = 0, parameter int DDW = 32, parameter int MFS = 0,
    parameter int DA = 2
) (
    input  logic                    clk,
    input  logic                    rst_n,
    // host port (node 0)
    input  logic                    h_inj_valid,
    input  logic [127:0]            h_inj_flit,
    output logic [1:0]              h_inj_ready,
    output logic                    h_ej_valid,
    output logic [127:0]            h_ej_flit,
    input  logic [1:0]              h_ej_ready,
    // per-engine AXI masters, engine e at index e (node e + 1)
    output logic [(X*Y-1)*32-1:0]   w_araddr,
    output logic [(X*Y-1)*8-1:0]    w_arlen,
    output logic [X*Y-2:0]          w_arvalid,
    input  logic [X*Y-2:0]          w_arready,
    input  logic [(X*Y-1)*QWDW-1:0] w_rdata,
    input  logic [(X*Y-1)*2-1:0]    w_rresp,
    input  logic [X*Y-2:0]          w_rlast,
    input  logic [X*Y-2:0]          w_rvalid,
    output logic [X*Y-2:0]          w_rready,
    output logic [(X*Y-1)*32-1:0]   d_araddr,
    output logic [(X*Y-1)*8-1:0]    d_arlen,
    output logic [X*Y-2:0]          d_arvalid,
    input  logic [X*Y-2:0]          d_arready,
    input  logic [(X*Y-1)*DDW-1:0]  d_rdata,
    input  logic [(X*Y-1)*2-1:0]    d_rresp,
    input  logic [X*Y-2:0]          d_rlast,
    input  logic [X*Y-2:0]          d_rvalid,
    output logic [X*Y-2:0]          d_rready,
    output logic [(X*Y-1)*32-1:0]   d_awaddr,
    output logic [(X*Y-1)*8-1:0]    d_awlen,
    output logic [X*Y-2:0]          d_awvalid,
    input  logic [X*Y-2:0]          d_awready,
    output logic [(X*Y-1)*DDW-1:0]  d_wdata,
    output logic [(X*Y-1)*DDW/8-1:0] d_wstrb,
    output logic [X*Y-2:0]          d_wlast,
    output logic [X*Y-2:0]          d_wvalid,
    input  logic [X*Y-2:0]          d_wready,
    input  logic [(X*Y-1)*2-1:0]    d_bresp,
    input  logic [X*Y-2:0]          d_bvalid,
    output logic [X*Y-2:0]          d_bready,
    // status
    output logic [X*Y-2:0]          e_busy,
    output logic [(X*Y-1)*32-1:0]   e_cycles,
    output logic [(X*Y-1)*32-1:0]   e_refused,
    output logic [31:0]             mesh_dropped
);
    localparam int N = X * Y, NE = N - 1, FW = 128, V = 2, WN = (DDW >= 64) ? 2 : 1;
    logic [N-1:0]      inj_valid, ej_valid;
    logic [N*FW-1:0]   inj_flit, ej_flit;
    logic [N*V-1:0]    inj_ready, ej_ready;
    vz_mesh_vc #(.X(X), .Y(Y), .FW(FW), .DA(DA), .V(V)) mesh(.clk(clk), .rst_n(rst_n), .inj_valid(inj_valid),
        .inj_flit(inj_flit), .inj_ready(inj_ready), .ej_valid(ej_valid), .ej_flit(ej_flit), .ej_ready(ej_ready),
        .dropped(mesh_dropped));
    assign inj_valid[0] = h_inj_valid;
    assign inj_flit[0 +: FW] = h_inj_flit;
    assign h_inj_ready = inj_ready[0 +: V];
    assign h_ej_valid = ej_valid[0];
    assign h_ej_flit = ej_flit[0 +: FW];
    assign ej_ready[0 +: V] = h_ej_ready;

    genvar g;
    generate
        for (g = 1; g < N; g++) begin : eng
            localparam int e = g - 1;
            logic         imem_we, h_we, start, busy, done, nonfinite, h_w2;
            logic [15:0]  imem_addr, pc, start_pc;
            logic [127:0] imem_data;
            logic [31:0]  h_wa, h_wd, h_ra, h_rd, h_wd2, h_rd2, bad, n_exec, cycles, vc, qc, dc, ac, qb, qmo, rxw, nreq;
            logic [3:0]   err_code, qmv_err;
            logic [2:0]   dma_err, w_arsize, d_arsize, d_awsize;
            logic [1:0]   w_arburst, d_arburst, d_awburst;
            vz_engine2_node #(.FW(FW), .MX(g % X), .MY(g / X), .X(X), .WN(WN)) na(.clk(clk), .rst_n(rst_n),
                .ej_valid(ej_valid[g]), .ej_flit(ej_flit[g*FW +: FW]), .ej_ready(ej_ready[g*V +: V]),
                .inj_valid(inj_valid[g]), .inj_flit(inj_flit[g*FW +: FW]), .inj_ready(inj_ready[g*V +: V]),
                .imem_we(imem_we), .imem_addr(imem_addr), .imem_data(imem_data), .h_we(h_we), .h_wa(h_wa), .h_wd(h_wd),
                .h_w2(h_w2), .h_wd2(h_wd2), .h_ra(h_ra), .h_rd(h_rd), .h_rd2(h_rd2), .start(start),
                .start_pc(start_pc), .busy(busy), .done(done), .err_code(err_code),
                .qmv_err(qmv_err), .dma_err(dma_err), .nonfinite(nonfinite), .cycles(cycles), .rx_words(rxw),
                .refused(e_refused[e*32 +: 32]), .n_req(nreq), .bad(bad));
            /* verilator lint_off UNUSEDSIGNAL */
            logic tst_unused;                       // memory test bus not used here
            /* verilator lint_on UNUSEDSIGNAL */
            vz_engine2 #(.L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QMW(QMW), .QWDW(QWDW),
                         .QOUTS(QOUTS), .VFP(VFP), .DDW(DDW), .MFS(MFS)) en(.clk(clk), .rst_n(rst_n),
                .imem_we(imem_we), .imem_addr(imem_addr), .imem_data(imem_data), .h_we(h_we), .h_wa(h_wa),
                .h_wd(h_wd), .h_ra(h_ra), .h_rd(h_rd), .h_w2(h_w2), .h_wd2(h_wd2), .h_rd2(h_rd2), .start(start),
                .start_pc(start_pc), .busy(busy), .done(done), .err_code(err_code),
                .qmv_err(qmv_err), .dma_err(dma_err), .pc(pc), .n_exec(n_exec), .cycles(cycles), .vpu_cycles(vc),
                .qmv_cycles(qc), .dma_cycles(dc), .att_cycles(ac), .qmv_beats(qb), .qmv_max_outstanding(qmo),
                .nonfinite(nonfinite),
                .w_araddr(w_araddr[e*32 +: 32]), .w_arlen(w_arlen[e*8 +: 8]), .w_arsize(w_arsize),
                .w_arburst(w_arburst), .w_arvalid(w_arvalid[e]), .w_arready(w_arready[e]),
                .w_rdata(w_rdata[e*QWDW +: QWDW]), .w_rresp(w_rresp[e*2 +: 2]), .w_rlast(w_rlast[e]),
                .w_rvalid(w_rvalid[e]), .w_rready(w_rready[e]),
                .d_araddr(d_araddr[e*32 +: 32]), .d_arlen(d_arlen[e*8 +: 8]), .d_arsize(d_arsize),
                .d_arburst(d_arburst), .d_arvalid(d_arvalid[e]), .d_arready(d_arready[e]),
                .d_rdata(d_rdata[e*DDW +: DDW]), .d_rresp(d_rresp[e*2 +: 2]), .d_rlast(d_rlast[e]),
                .d_rvalid(d_rvalid[e]), .d_rready(d_rready[e]),
                .d_awaddr(d_awaddr[e*32 +: 32]), .d_awlen(d_awlen[e*8 +: 8]), .d_awsize(d_awsize),
                .d_awburst(d_awburst), .d_awvalid(d_awvalid[e]), .d_awready(d_awready[e]),
                .d_wdata(d_wdata[e*DDW +: DDW]), .d_wstrb(d_wstrb[e*DDW/8 +: DDW/8]), .d_wlast(d_wlast[e]),
                .d_wvalid(d_wvalid[e]), .d_wready(d_wready[e]), .d_bresp(d_bresp[e*2 +: 2]),
                .d_bvalid(d_bvalid[e]), .d_bready(d_bready[e]), .tst_i(16'd0), .tst_o(tst_unused));
            assign e_busy[e] = busy;
            assign e_cycles[e*32 +: 32] = cycles;
        end
    endgenerate
endmodule
