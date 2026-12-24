// VOID ZERO PROCESSOR — SoC top v0 (HDL simulation). Puts the control CPU (vz_rv32_core) in front of the EXISTING VOID
// compute cluster: the multi-engine mesh rtl/vz_multi_engine2.sv (engine2 per node, VC mesh) behind the EXISTING
// AXI4-Lite host bridge rtl/vz_mesh_host_axil.sv. Nothing in rtl/ is modified; this file only instantiates it.
//
// CPU address map (one bus, one outstanding request):
//   0x0000_0000  boot ROM 64 KiB (mask ROM in silicon; $readmemh +ROM= in simulation)        read-only
//   0x1000_0000  SRAM 64 KiB, SECDED ECC (EXISTING rtl/vz_mem_ecc.sv); sub-word stores = read-modify-write;
//                an uncorrectable word gives a load access fault; corrected / uncorrectable reads raise interrupts
//   0x2000_0000  boot flash window 16 MiB (external read-only request / acknowledge port; QSPI controller = future)
//   0x3000_0000  mesh host bridge registers (rtl/vz_mesh_host_axil.sv map), through vz_soc_axil_m
//   0x4000_0000  interrupt controller   0x4000_1000 system / power / thermal controller   0x4000_2000 debug port
//   anything else: bus error (access fault)
// Interrupt sources: 0 bridge irq (level), 1 sysctl events (level), 2 ECC corrected (edge), 3 ECC uncorrectable (edge),
//   4 external board pin (level), 5..7 unused.
// Clocks / resets: one input clock. The cluster (bridge + mesh + engines + the engines' memory ports) runs on a gated copy
//   (vz_clk_gate, enable from vz_sysctl: software on/off, thermal throttling, critical trip) with its own reset
//   (software-released, synchronised). mem_clk / mem_rst_n are given to the memory side (memory controller + PHY are
//   external IP; the testbench puts memory models there).
// Debug port (0x4000_2000): 0x00 CONSOLE [7:0] -> con_valid / con_data; 0x10..0x1C TRACE word 0..3 (writing word 3 emits
//   trace_valid / trace_flit); 0x20 END -> dbg_end / dbg_code; 0x24 SCRATCH RW;
//   0x28 / 0x2C / 0x30 SRAM ECC counters RO: corrected reads, uncorrectable reads, words repaired by the scrubber. In silicon: UART / JTAG debug (future).
module vz_soc_top #(
    parameter int X = 2, parameter int Y = 2,
    parameter int L = 16, parameter int AW = 16, parameter int DMAX = 256, parameter int IAW = 9,
    parameter int QACT_AW = 5, parameter int QWDW = 256, parameter int DDW = 32,
    parameter int RXD = 64, parameter int TXD = 16,
    parameter int ROM_AW = 14, parameter int RAM_AW = 14        // words
) (
    input  logic                    clk,
    input  logic                    por_n,           // power-on / board reset, asynchronous
    input  logic [7:0]              temp_c,          // on-die thermal sensor (hard IP) reading
    input  logic                    ext_irq,
    output logic                    therm_trip,
    output logic [7:0]              vid,
    // boot flash (external, read-only, word address)
    output logic                    fl_req,
    output logic [21:0]             fl_addr,
    input  logic                    fl_ack,
    input  logic [31:0]             fl_rdata,
    // debug
    output logic                    con_valid,
    output logic [7:0]              con_data,
    output logic                    trace_valid,
    output logic [127:0]            trace_flit,
    output logic                    dbg_end,
    output logic [31:0]             dbg_code,
    // ECC fault injection (verification only; tie 0 in a design)
    input  logic                    ecc_f_we,
    input  logic [RAM_AW-1:0]       ecc_f_addr,
    input  logic [38:0]             ecc_f_mask,
    // cluster memory side (per engine AXI masters of rtl/vz_multi_engine2.sv, in the mem_clk domain)
    output logic                    mem_clk,
    output logic                    mem_rst_n,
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
    output logic [X*Y-2:0]          e_busy,
    output logic [(X*Y-1)*32-1:0]   e_cycles,
    output logic [(X*Y-1)*32-1:0]   e_refused,
    output logic [31:0]             mesh_dropped,
    // CPU retirement trace (verification)
    output logic                    rvfi_valid,
    output logic [31:0]             rvfi_pc,
    output logic                    rvfi_trap,
    output logic [31:0]             rvfi_cause
);
    logic rst_n;
    vz_rst_sync u_rs(.clk(clk), .arst_n(por_n), .rst_n(rst_n));

    // ---------------- CPU
    logic bus_valid, bus_we, bus_ready, bus_rvalid, bus_err, cpu_irq;
    logic [31:0] bus_addr, bus_wdata, bus_rdata; logic [3:0] bus_be;
    logic [31:0] rvfi_insn, rvfi_rd_wdata; logic [4:0] rvfi_rd;
    vz_rv32_core u_cpu(.clk(clk), .rst_n(rst_n), .bus_valid(bus_valid), .bus_addr(bus_addr), .bus_we(bus_we),
        .bus_be(bus_be), .bus_wdata(bus_wdata), .bus_ready(bus_ready), .bus_rvalid(bus_rvalid), .bus_rdata(bus_rdata),
        .bus_err(bus_err), .irq(cpu_irq), .rvfi_valid(rvfi_valid), .rvfi_pc(rvfi_pc), .rvfi_insn(rvfi_insn),
        .rvfi_rd(rvfi_rd), .rvfi_rd_wdata(rvfi_rd_wdata), .rvfi_trap(rvfi_trap), .rvfi_cause(rvfi_cause));

    // ---------------- interconnect: one request at a time
    localparam int S_ROM = 0, S_RAM = 1, S_FL = 2, S_BR = 3, S_IC = 4, S_SC = 5, S_DB = 6, S_NONE = 7;
    logic busy, issue; logic [2:0] tgt; logic [31:0] q_addr, q_wdata; logic q_we; logic [3:0] q_be;
    logic s_ack [0:7]; logic s_err [0:7]; logic [31:0] s_rdata [0:7];
    function automatic logic [2:0] decode(input logic [31:0] a);
        case (a[31:28])
            4'h0: decode = (a[27:ROM_AW + 2] == '0) ? 3'(S_ROM) : 3'(S_NONE);
            4'h1: decode = (a[27:RAM_AW + 2] == '0) ? 3'(S_RAM) : 3'(S_NONE);
            4'h2: decode = (a[27:24] == 4'd0) ? 3'(S_FL) : 3'(S_NONE);
            4'h3: decode = (a[27:12] == 16'd0) ? 3'(S_BR) : 3'(S_NONE);
            4'h4: decode = (a[27:14] == 14'd0 && a[13:12] != 2'd3) ? 3'(3'(S_IC) + 3'(a[13:12])) : 3'(S_NONE);
            default: decode = 3'(S_NONE);
        endcase
    endfunction
    assign bus_ready = bus_valid && !busy;
    assign bus_rvalid = busy && !issue && s_ack[tgt];
    assign bus_rdata = s_rdata[tgt];
    assign bus_err = s_err[tgt];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin busy <= 1'b0; issue <= 1'b0; tgt <= 3'd0; q_addr <= 0; q_wdata <= 0; q_we <= 0; q_be <= 0; end
        else begin
            issue <= 1'b0;
            if (bus_ready) begin
                busy <= 1'b1; issue <= 1'b1; tgt <= decode(bus_addr);
                q_addr <= bus_addr; q_wdata <= bus_wdata; q_we <= bus_we; q_be <= bus_be;
            end else if (bus_rvalid) busy <= 1'b0;
        end
    end
    wire [7:0] req = issue ? (8'd1 << tgt) : 8'd0;

    // no-target slave: error
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin s_ack[S_NONE] <= 1'b0; s_err[S_NONE] <= 1'b0; end
        else begin s_ack[S_NONE] <= req[S_NONE]; s_err[S_NONE] <= req[S_NONE]; end
    assign s_rdata[S_NONE] = 32'd0;

    // ---------------- boot ROM
    logic [31:0] rom [0:(1 << ROM_AW) - 1];
`ifndef SYNTHESIS
    initial begin
        string f;
        for (int i = 0; i < (1 << ROM_AW); i++) rom[i] = 32'h0000_0013;
        if ($value$plusargs("ROM=%s", f)) $readmemh(f, rom);
    end
`endif
    always_ff @(posedge clk) begin
        s_ack[S_ROM] <= req[S_ROM] && rst_n; s_err[S_ROM] <= req[S_ROM] && q_we;
        if (req[S_ROM]) s_rdata[S_ROM] <= rom[q_addr[ROM_AW + 1:2]];
    end

    // ---------------- SRAM with SECDED (existing rtl/vz_mem_ecc.sv); sub-word store = read, merge, write
    logic r_we, r_re; logic [RAM_AW-1:0] r_wa, r_ra; logic [31:0] r_wd, r_rd; logic r_cor, r_unc;
    logic [31:0] n_cor, n_unc, n_scr;
    vz_mem_ecc #(.K(32), .AW(RAM_AW), .SCRUB(1)) u_ram(.clk(clk), .rst_n(rst_n), .we(r_we), .wa(r_wa), .wd(r_wd),
        .re(r_re), .ra(r_ra), .rd(r_rd), .corrected(r_cor), .uncorrectable(r_unc), .n_corrected(n_cor),
        .n_uncorrectable(n_unc), .f_we(ecc_f_we), .f_addr(ecc_f_addr), .f_mask(ecc_f_mask), .n_scrubbed(n_scr));
    typedef enum logic [1:0] {R_IDLE, R_RD, R_MERGE} rst_t;
    rst_t rs; logic ecc_cor_ev, ecc_unc_ev;
    wire [RAM_AW-1:0] ram_word = q_addr[RAM_AW + 1:2];
    always_comb begin
        r_re = 1'b0; r_ra = ram_word; r_we = 1'b0; r_wa = ram_word; r_wd = q_wdata;
        if (req[S_RAM]) begin
            if (q_we && q_be == 4'hF) r_we = 1'b1;
            else r_re = 1'b1;
        end
        if (rs == R_MERGE) begin
            r_we = !r_unc;
            for (int k = 0; k < 4; k++) r_wd[8*k +: 8] = q_be[k] ? q_wdata[8*k +: 8] : r_rd[8*k +: 8];
        end
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rs <= R_IDLE; s_ack[S_RAM] <= 1'b0; s_err[S_RAM] <= 1'b0; s_rdata[S_RAM] <= 0;
                          ecc_cor_ev <= 1'b0; ecc_unc_ev <= 1'b0; end
        else begin
            s_ack[S_RAM] <= 1'b0; s_err[S_RAM] <= 1'b0; ecc_cor_ev <= 1'b0; ecc_unc_ev <= 1'b0;
            case (rs)
                R_IDLE: if (req[S_RAM]) begin
                    if (q_we && q_be == 4'hF) s_ack[S_RAM] <= 1'b1;
                    else rs <= q_we ? R_MERGE : R_RD;
                end
                R_RD: begin
                    rs <= R_IDLE; s_ack[S_RAM] <= 1'b1; s_rdata[S_RAM] <= r_rd; s_err[S_RAM] <= r_unc;
                    ecc_cor_ev <= r_cor; ecc_unc_ev <= r_unc;
                end
                default: begin            // R_MERGE: the read word is on r_rd now; written this cycle
                    rs <= R_IDLE; s_ack[S_RAM] <= 1'b1; s_err[S_RAM] <= r_unc;
                    ecc_cor_ev <= r_cor; ecc_unc_ev <= r_unc;
                end
            endcase
        end
    end

    // ---------------- boot flash port
    assign fl_req = req[S_FL] && !q_we;
    assign fl_addr = q_addr[23:2];
    logic fl_wr_err;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) fl_wr_err <= 1'b0; else fl_wr_err <= req[S_FL] && q_we;
    assign s_ack[S_FL] = fl_ack || fl_wr_err;
    assign s_err[S_FL] = fl_wr_err;
    assign s_rdata[S_FL] = fl_rdata;

    // ---------------- system controller, cluster clock and reset
    logic sc_irq, cl_en, cl_rst_req_n, cl_rst_n, gclk;
    vz_sysctl u_sc(.clk(clk), .rst_n(rst_n), .temp_c(temp_c), .req(req[S_SC]), .addr(q_addr[11:0]), .we(q_we),
        .wdata(q_wdata), .ack(s_ack[S_SC]), .rdata(s_rdata[S_SC]), .err(s_err[S_SC]), .irq(sc_irq), .cl_en(cl_en),
        .cl_rst_req_n(cl_rst_req_n), .therm_trip(therm_trip), .vid(vid));
    vz_clk_gate u_cg(.clk(clk), .en(cl_en), .test_en(1'b0), .gclk(gclk));
    vz_rst_sync u_crs(.clk(clk), .arst_n(rst_n && cl_rst_req_n), .rst_n(cl_rst_n));
    assign mem_clk = gclk;
    assign mem_rst_n = cl_rst_n;

    // ---------------- bridge (existing) + multi-engine cluster (existing)
    logic [11:0] awaddr, araddr; logic awvalid, awready, wvalid, wready, bvalid, bready, arvalid, arready, rvalid, rready;
    logic [31:0] wdata, rdata; logic [3:0] wstrb; logic [1:0] bresp, rresp; logic br_irq;
    logic h_inj_valid, h_ej_valid; logic [127:0] h_inj_flit, h_ej_flit; logic [1:0] h_inj_ready, h_ej_ready;
    vz_soc_axil_m u_axm(.clk(clk), .rst_n(rst_n), .en(cl_en), .req(req[S_BR]), .addr(q_addr[11:0]), .we(q_we),
        .wdata(q_wdata), .ack(s_ack[S_BR]), .rdata(s_rdata[S_BR]), .err(s_err[S_BR]),
        .m_awaddr(awaddr), .m_awvalid(awvalid), .m_awready(awready), .m_wdata(wdata), .m_wstrb(wstrb),
        .m_wvalid(wvalid), .m_wready(wready), .m_bresp(bresp), .m_bvalid(bvalid), .m_bready(bready),
        .m_araddr(araddr), .m_arvalid(arvalid), .m_arready(arready), .m_rdata(rdata), .m_rresp(rresp),
        .m_rvalid(rvalid), .m_rready(rready));
    vz_mesh_host_axil #(.X(X), .Y(Y), .TXD(TXD), .RXD(RXD)) u_br(.aclk(gclk), .aresetn(cl_rst_n),
        .s_awaddr(awaddr), .s_awvalid(awvalid), .s_awready(awready), .s_wdata(wdata), .s_wstrb(wstrb),
        .s_wvalid(wvalid), .s_wready(wready), .s_bresp(bresp), .s_bvalid(bvalid), .s_bready(bready),
        .s_araddr(araddr), .s_arvalid(arvalid), .s_arready(arready), .s_rdata(rdata), .s_rresp(rresp),
        .s_rvalid(rvalid), .s_rready(rready), .irq(br_irq), .h_inj_valid(h_inj_valid), .h_inj_flit(h_inj_flit),
        .h_inj_ready(h_inj_ready), .h_ej_valid(h_ej_valid), .h_ej_flit(h_ej_flit), .h_ej_ready(h_ej_ready));
    vz_multi_engine2 #(.X(X), .Y(Y), .L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QWDW(QWDW),
        .DDW(DDW)) u_cl(.clk(gclk), .rst_n(cl_rst_n), .h_inj_valid(h_inj_valid), .h_inj_flit(h_inj_flit),
        .h_inj_ready(h_inj_ready), .h_ej_valid(h_ej_valid), .h_ej_flit(h_ej_flit), .h_ej_ready(h_ej_ready), .*);

    // ---------------- interrupt controller
    vz_irq_ctrl #(.NSRC(8), .EDGE(8'b0000_1100)) u_ic(.clk(clk), .rst_n(rst_n),
        .src({3'd0, ext_irq, ecc_unc_ev, ecc_cor_ev, sc_irq, br_irq && cl_rst_n}), .req(req[S_IC]),
        .addr(q_addr[11:0]), .we(q_we), .wdata(q_wdata), .ack(s_ack[S_IC]), .rdata(s_rdata[S_IC]), .err(s_err[S_IC]),
        .irq(cpu_irq));

    // ---------------- debug port
    logic [31:0] tw [0:2]; logic [31:0] scratch;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_ack[S_DB] <= 1'b0; s_err[S_DB] <= 1'b0; s_rdata[S_DB] <= 0; con_valid <= 1'b0; con_data <= 8'd0;
            trace_valid <= 1'b0; trace_flit <= '0; dbg_end <= 1'b0; dbg_code <= 32'd0; scratch <= 32'd0;
            tw[0] <= 0; tw[1] <= 0; tw[2] <= 0;
        end else begin
            s_ack[S_DB] <= req[S_DB]; s_err[S_DB] <= 1'b0; s_rdata[S_DB] <= 32'd0;
            con_valid <= 1'b0; trace_valid <= 1'b0; dbg_end <= 1'b0;
            if (req[S_DB]) case (q_addr[11:0])
                12'h000: if (q_we) begin con_valid <= 1'b1; con_data <= q_wdata[7:0]; end
                12'h010: if (q_we) tw[0] <= q_wdata;
                12'h014: if (q_we) tw[1] <= q_wdata;
                12'h018: if (q_we) tw[2] <= q_wdata;
                12'h01C: if (q_we) begin trace_valid <= 1'b1; trace_flit <= {q_wdata, tw[2], tw[1], tw[0]}; end
                12'h020: if (q_we) begin dbg_end <= 1'b1; dbg_code <= q_wdata; end
                12'h024: if (q_we) scratch <= q_wdata; else s_rdata[S_DB] <= scratch;
                12'h028: if (!q_we) s_rdata[S_DB] <= n_cor; else s_err[S_DB] <= 1'b1;
                12'h02C: if (!q_we) s_rdata[S_DB] <= n_unc; else s_err[S_DB] <= 1'b1;
                12'h030: if (!q_we) s_rdata[S_DB] <= n_scr; else s_err[S_DB] <= 1'b1;
                default: s_err[S_DB] <= 1'b1;
            endcase
        end
    end
endmodule
