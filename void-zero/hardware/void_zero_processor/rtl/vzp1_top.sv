// VZP-1 — chip core (everything inside the pad ring; the pad ring is hardware/void_zero_processor/rtl/vzp1_chip.sv).
// One VOID engine (EXISTING rtl/vz_engine2.sv through rtl/vz_engine2_axi.sv, VZP-1 parameters: QMV 2 lanes, reduced
// banks, no attention / MoE / top-k units, program memory and QMV memories in IHP SRAM macros), the EXISTING control
// CPU (vz_rv32_core), boot ROM, 4 KiB SECDED data RAM in a macro, the off-chip memory link to the FPGA companion
// (weights and data images live there), JTAG debug, UART, timer + watchdog, reset controller, MBIST for every macro.
// No VZP-2 features (no mesh, no multi-engine, no DDR / PCIe).
//
// CPU address map (one bus, one request at a time; masters: CPU and the JTAG debug module, debug first):
//   0x0000_0000 boot ROM (2**ROM_AW words, read-only; logic ROM from fw image at synthesis, $readmemh +ROM= in sim)
//   0x1000_0000 data RAM 4 KiB, SECDED (vzp1_ram_ecc); sub-word stores = read-modify-write
//   0x2000_0000 external window, 256 MiB: FPGA companion memory at address (a - 0x2000_0000) through the link;
//               32-bit accesses only for stores (sub-word store -> bus error), any load size
//   0x3000_0000 engine registers (rtl/vz_engine2_axi.sv map) through vz_soc_axil_m
//   0x4000_0000 interrupt controller (vz_irq_ctrl)   0x4000_1000 system controller (vz_sysctl: engine reset bit)
//   0x4000_2000 debug port (simulation console / end / scratch / ECC counters)   0x4000_3000 UART
//   0x4000_4000 timer / watchdog / reset cause      0x4000_5000 link registers   0x4000_6000 MBIST
//   anything else, and the engine registers while the engine is held in reset: bus error
// Interrupt sources: 0 engine, 1 sysctl, 2 ECC corrected (edge), 3 ECC uncorrectable (edge), 4 UART, 5 timer,
//   6 link error, 7 external pin.
// Clocks: clk (core: CPU, engine, link core side, peripherals; one domain), lk_clk (from the FPGA, link pins only),
//   tck (JTAG). The engine is not clock-gated in VZP-1 (sysctl CTRL[0] has no effect; CTRL[1] still holds / releases
//   the engine reset).
// Resets: por_n pin -> vzp1_rstctl: por_rst_n (JTAG debug module, reset controller) and sys_rst_n (everything else;
//   also asserted by the watchdog, the debugger and software). The debugger can also hold only the CPU in reset.
module vzp1_top #(
    parameter int ROM_AW = 9,                        // 2 KiB boot ROM
    parameter int RAM_AW = 10,                       // 4 KiB data RAM
    // engine (rtl/vz_engine2.sv), VZP-1 configuration
    parameter int L = 2, parameter int AW = 8, parameter int DMAX = 16, parameter int IAW = 6,
    parameter int QACT_AW = 5, parameter int QLANES = 2, parameter int QBANK_AW = 6,
    parameter int QMEM = 1, parameter int IMEM = 1, parameter int XU = 0,
    parameter int QDIVW = 4          // QMV divider multicycle: 5-cycle path mx -> inv / sxv (physical/vzp1.sdc)
) (
    input  logic        clk,
    input  logic        por_n,
    input  logic        ext_irq,
    // JTAG
    input  logic        tck,
    input  logic        tms,
    input  logic        tdi,
    input  logic        trst_n,
    output logic        tdo,
    output logic        tdo_oe,
    // UART
    output logic        uart_txd,
    input  logic        uart_rxd,
    // memory link to the FPGA companion
    input  logic        lk_clk,
    output logic        lk_rst_o,
    output logic [7:0]  lk_tx_d,
    output logic        lk_tx_v,
    input  logic        lk_tx_rdy,
    input  logic [7:0]  lk_rx_d,
    input  logic        lk_rx_v,
    output logic        lk_rx_rdy,
    // simulation observation (not bonded out: the chip top leaves them open)
    output logic        con_valid,
    output logic [7:0]  con_data,
    output logic        dbg_end,
    output logic [31:0] dbg_code,
    output logic        rvfi_valid,
    output logic [31:0] rvfi_pc,
    output logic        rvfi_trap,
    output logic [31:0] rvfi_cause
);
    // ---------------- resets
    logic por_rst_n, sys_rst_n, cpu_rst_n, wdt_req, dbg_sys_req, sw_req, cause_clr;
    logic [3:0] rst_cause;
    vzp1_rstctl u_rc(.clk, .por_n, .wdt_req, .dbg_req(dbg_sys_req), .sw_req, .cause_clr, .por_rst_n, .sys_rst_n,
        .rst_cause);
    logic d_halt, d_cpurst;
    assign cpu_rst_n = sys_rst_n && !d_cpurst;

    // ---------------- CPU
    logic bus_valid, bus_we, bus_ready, bus_rvalid, bus_err, cpu_irq;
    logic [31:0] bus_addr, bus_wdata, bus_rdata; logic [3:0] bus_be;
    logic [31:0] rvfi_insn, rvfi_rd_wdata; logic [4:0] rvfi_rd;
    vz_rv32_core u_cpu(.clk, .rst_n(cpu_rst_n), .bus_valid, .bus_addr, .bus_we, .bus_be, .bus_wdata, .bus_ready,
        .bus_rvalid, .bus_rdata, .bus_err, .irq(cpu_irq), .rvfi_valid, .rvfi_pc, .rvfi_insn, .rvfi_rd, .rvfi_rd_wdata,
        .rvfi_trap, .rvfi_cause);

    // ---------------- JTAG debug module (bus master 2)
    logic b_req, b_we, b_ack, b_err, mb_jwe, halted;
    logic [31:0] b_addr, b_wdata, b_rdata, mb_jctrl, mb_status;
    vzp1_jtag u_jtag(.tck, .tms, .tdi, .trst_n, .tdo, .tdo_oe, .clk, .rst_n(por_rst_n), .halt(d_halt),
        .cpu_rst(d_cpurst), .sys_rst_req(dbg_sys_req), .halted, .rst_cause({4'd0, rst_cause}), .b_req, .b_we, .b_addr,
        .b_wdata, .b_ack, .b_rdata, .b_err, .mb_ctrl(mb_jctrl), .mb_we(mb_jwe), .mb_status);

    // ---------------- interconnect
    localparam int S_ROM = 0, S_RAM = 1, S_EXT = 2, S_ENG = 3, S_IC = 4, S_SC = 5, S_DB = 6, S_UART = 7, S_TMR = 8,
                   S_LNK = 9, S_MB = 10, S_NONE = 11, NS = 12;
    logic busy, issue, own_dbg, b_done;
    logic [3:0] tgt;
    logic [31:0] q_addr, q_wdata; logic q_we; logic [3:0] q_be;
    // per-slave response, packed (each slave drives its own element from its own block)
    logic [NS-1:0] s_ack, s_err;
    logic [32*NS-1:0] s_rdata;                  // slave k: s_rdata[32*k +: 32]
    // registered responses of the slaves implemented in this file
    logic rom_ack;
    assign s_ack[S_ROM] = rom_ack;
    logic rom_err;
    assign s_err[S_ROM] = rom_err;
    logic [31:0] rom_rdata;
    assign s_rdata[32*S_ROM +: 32] = rom_rdata;
    logic ram_ack;
    assign s_ack[S_RAM] = ram_ack;
    logic ram_err;
    assign s_err[S_RAM] = ram_err;
    logic [31:0] ram_rdata;
    assign s_rdata[32*S_RAM +: 32] = ram_rdata;
    logic none_ack;
    assign s_ack[S_NONE] = none_ack;
    logic none_err;
    assign s_err[S_NONE] = none_err;
    logic db_ack;
    assign s_ack[S_DB] = db_ack;
    logic db_err;
    assign s_err[S_DB] = db_err;
    logic [31:0] db_rdata;
    assign s_rdata[32*S_DB +: 32] = db_rdata;
    logic lnk_err;
    assign s_err[S_LNK] = lnk_err;
    logic [31:0] lnk_rdata;
    logic lnk_ack;
    assign s_ack[S_LNK] = lnk_ack;
    assign s_rdata[32*S_LNK +: 32] = lnk_rdata;
    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [3:0] decode(input logic [31:0] a);
        case (a[31:28])
            4'h0: decode = (a[27:ROM_AW + 2] == '0) ? 4'(S_ROM) : 4'(S_NONE);
            4'h1: decode = (a[27:RAM_AW + 2] == '0) ? 4'(S_RAM) : 4'(S_NONE);
            4'h2: decode = 4'(S_EXT);
            4'h3: decode = (a[27:12] == 16'd0) ? 4'(S_ENG) : 4'(S_NONE);
            4'h4: decode = (a[27:15] == 13'd0 && a[14:12] != 3'd7) ? 4'(4'(S_IC) + 4'(a[14:12])) : 4'(S_NONE);
            default: decode = 4'(S_NONE);
        endcase
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */
    // the engine wrapper does not answer while it is held in reset: such an access is a bus error, not a hang
    // eng_rst_n: synchronised reset (vz_rst_sync), used as the engine's reset and as a status bit here (intended)
    /* verilator lint_off SYNCASYNCNET */
    logic eng_rst_n;
    /* verilator lint_on SYNCASYNCNET */
    function automatic logic [3:0] route(input logic [31:0] a);
        route = (decode(a) == 4'(S_ENG) && !eng_rst_n) ? 4'(S_NONE) : decode(a);
    endfunction
    logic dbg_go, cpu_go;
    assign dbg_go = !busy && b_req && !b_done;
    assign cpu_go = !busy && !dbg_go && bus_valid && !d_halt;
    assign bus_ready  = cpu_go;
    assign bus_rvalid = busy && !own_dbg && !issue && s_ack[tgt];
    assign bus_rdata  = s_rdata[32*tgt +: 32];
    assign bus_err    = s_err[tgt];
    assign b_ack      = busy && own_dbg && !issue && s_ack[tgt];
    assign b_rdata    = s_rdata[32*tgt +: 32];
    assign b_err      = s_err[tgt];
    assign halted     = d_halt && !(busy && !own_dbg);
    always_ff @(posedge clk or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            busy <= 1'b0; issue <= 1'b0; tgt <= '0; q_addr <= '0; q_wdata <= '0; q_we <= 1'b0; q_be <= '0;
            own_dbg <= 1'b0; b_done <= 1'b0;
        end else begin
            issue <= 1'b0;
            if (!b_req) b_done <= 1'b0;
            if (dbg_go) begin
                busy <= 1'b1; issue <= 1'b1; own_dbg <= 1'b1; tgt <= route(b_addr);
                q_addr <= b_addr; q_wdata <= b_wdata; q_we <= b_we; q_be <= 4'hF;
            end else if (cpu_go) begin
                busy <= 1'b1; issue <= 1'b1; own_dbg <= 1'b0; tgt <= route(bus_addr);
                q_addr <= bus_addr; q_wdata <= bus_wdata; q_we <= bus_we; q_be <= bus_be;
            end else if (busy && !issue && s_ack[tgt]) begin
                busy <= 1'b0;
                if (own_dbg) b_done <= 1'b1;        // b_req drops the cycle after b_ack
            end
        end
    end
    logic [NS-1:0] req;
    assign req = issue ? (NS'(1) << tgt) : '0;
    always_ff @(posedge clk or negedge sys_rst_n)
        if (!sys_rst_n) begin none_ack <= 1'b0; none_err <= 1'b0; end
        else begin none_ack <= req[S_NONE]; none_err <= req[S_NONE]; end
    assign s_rdata[32*S_NONE +: 32] = '0;

    // ---------------- boot ROM
    logic [31:0] rom [0:(1 << ROM_AW) - 1];
    initial begin
`ifndef SYNTHESIS
        string f;
        for (int i = 0; i < (1 << ROM_AW); i++) rom[i] = 32'h0000_0013;
        if ($value$plusargs("ROM=%s", f)) $readmemh(f, rom);
`else
        $readmemh("vzp1_rom.hex", rom);
`endif
    end
    always_ff @(posedge clk) begin
        rom_ack <= req[S_ROM]; rom_err <= req[S_ROM] && q_we;
        if (req[S_ROM]) rom_rdata <= rom[q_addr[ROM_AW + 1:2]];
    end

    // ---------------- data RAM (SECDED, macro)
    logic r_we, r_re, r_cor, r_unc; logic [RAM_AW-1:0] r_a; logic [31:0] r_wd, r_rd, n_cor, n_unc, n_scr;
    logic [15:0] tst_ram; logic tf_ram;
    vzp1_ram_ecc #(.K(32), .AW(RAM_AW), .SCRUB(1)) u_ram(.clk, .rst_n(sys_rst_n), .we(r_we), .re(r_re), .addr(r_a),
        .wd(r_wd), .rd(r_rd), .corrected(r_cor), .uncorrectable(r_unc), .n_corrected(n_cor), .n_uncorrectable(n_unc),
        .n_scrubbed(n_scr), .tst_i(tst_ram), .tst_o(tf_ram));
    typedef enum logic [1:0] {R_IDLE, R_RD, R_MERGE} rs_t;
    rs_t rs; logic ecc_cor_ev, ecc_unc_ev;
    always_comb begin
        r_re = 1'b0; r_we = 1'b0; r_a = q_addr[RAM_AW + 1:2]; r_wd = q_wdata;
        if (req[S_RAM]) begin
            if (q_we && q_be == 4'hF) r_we = 1'b1; else r_re = 1'b1;
        end
        if (rs == R_MERGE) begin
            r_we = !r_unc;
            for (int k = 0; k < 4; k++) r_wd[8*k +: 8] = q_be[k] ? q_wdata[8*k +: 8] : r_rd[8*k +: 8];
        end
    end
    always_ff @(posedge clk or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            rs <= R_IDLE; ram_ack <= 1'b0; ram_err <= 1'b0; ram_rdata <= '0;
            ecc_cor_ev <= 1'b0; ecc_unc_ev <= 1'b0;
        end else begin
            ram_ack <= 1'b0; ram_err <= 1'b0; ecc_cor_ev <= 1'b0; ecc_unc_ev <= 1'b0;
            case (rs)
                R_IDLE: if (req[S_RAM]) begin
                    if (q_we && q_be == 4'hF) ram_ack <= 1'b1;
                    else rs <= q_we ? R_MERGE : R_RD;
                end
                R_RD: begin
                    rs <= R_IDLE; ram_ack <= 1'b1; ram_rdata <= r_rd; ram_err <= r_unc;
                    ecc_cor_ev <= r_cor; ecc_unc_ev <= r_unc;
                end
                default: begin
                    rs <= R_IDLE; ram_ack <= 1'b1; ram_err <= r_unc; ecc_cor_ev <= r_cor; ecc_unc_ev <= r_unc;
                end
            endcase
        end
    end

    // ---------------- memory link: engine weights / DMA + CPU window
    logic c_req, c_ack, c_err, ext_be_err; logic [31:0] c_rdata;
    logic l_irq; logic [31:0] l_rdata;
    logic [63:0] mw_araddr, md_araddr, md_awaddr;
    logic [7:0] mw_arlen, md_arlen, md_awlen; logic [2:0] mw_arsize, md_arsize, md_awsize;
    logic [1:0] mw_arburst, md_arburst, md_awburst;
    logic mw_arvalid, mw_arready, mw_rlast, mw_rvalid, mw_rready; logic [255:0] mw_rdata; logic [1:0] mw_rresp;
    logic md_arvalid, md_arready, md_rlast, md_rvalid, md_rready; logic [31:0] md_rdata; logic [1:0] md_rresp;
    logic md_awvalid, md_awready, md_wlast, md_wvalid, md_wready, md_bvalid, md_bready; logic [31:0] md_wdata;
    logic [3:0] md_wstrb; logic [1:0] md_bresp;
    assign c_req = req[S_EXT] && !(q_we && q_be != 4'hF);
    always_ff @(posedge clk or negedge sys_rst_n)
        if (!sys_rst_n) ext_be_err <= 1'b0; else ext_be_err <= req[S_EXT] && q_we && q_be != 4'hF;
    assign s_ack[S_EXT] = c_ack || ext_be_err;
    assign s_err[S_EXT] = ext_be_err || c_err;
    assign s_rdata[32*S_EXT +: 32] = c_rdata;
    logic lr_ack;
    always_ff @(posedge clk or negedge sys_rst_n)
        if (!sys_rst_n) begin lr_ack <= 1'b0; lnk_rdata <= '0; lnk_err <= 1'b0; end
        else begin
            lr_ack <= req[S_LNK]; lnk_rdata <= l_rdata;
            lnk_err <= req[S_LNK] && (q_addr[11:5] != 7'd0 || q_addr[1:0] != 2'd0);
        end
    assign lnk_ack = lr_ack;
    vzp1_link #(.QW(256)) u_link(.clk, .rst_n(sys_rst_n),
        .w_araddr(mw_araddr[31:0]), .w_arlen(mw_arlen), .w_arvalid(mw_arvalid), .w_arready(mw_arready),
        .w_rdata(mw_rdata), .w_rresp(mw_rresp), .w_rlast(mw_rlast), .w_rvalid(mw_rvalid), .w_rready(mw_rready),
        .d_araddr(md_araddr[31:0]), .d_arlen(md_arlen), .d_arvalid(md_arvalid), .d_arready(md_arready),
        .d_rdata(md_rdata), .d_rresp(md_rresp), .d_rlast(md_rlast), .d_rvalid(md_rvalid), .d_rready(md_rready),
        .d_awaddr(md_awaddr[31:0]), .d_awlen(md_awlen), .d_awvalid(md_awvalid), .d_awready(md_awready),
        .d_wdata(md_wdata), .d_wstrb(md_wstrb), .d_wlast(md_wlast), .d_wvalid(md_wvalid), .d_wready(md_wready),
        .d_bresp(md_bresp), .d_bvalid(md_bvalid), .d_bready(md_bready),
        .c_req, .c_we(q_we), .c_addr({4'd0, q_addr[27:0]}), .c_wdata(q_wdata), .c_ack, .c_rdata, .c_err,
        .r_sel(req[S_LNK]), .r_we(q_we), .r_addr(q_addr[4:2]), .r_wdata(q_wdata), .r_rdata(l_rdata), .irq(l_irq),
        .lk_clk, .lk_rst_o, .lk_tx_d, .lk_tx_v, .lk_tx_rdy, .lk_rx_d, .lk_rx_v, .lk_rx_rdy);

    // ---------------- engine (existing wrapper) behind the AXI4-Lite master
    logic sc_irq, cl_en, cl_rst_req_n, e_irq, therm_unused; logic [7:0] vid_unused;
    vz_sysctl u_sc(.clk, .rst_n(sys_rst_n), .temp_c(8'd0), .req(req[S_SC]), .addr(q_addr[11:0]), .we(q_we),
        .wdata(q_wdata), .ack(s_ack[S_SC]), .rdata(s_rdata[32*S_SC +: 32]), .err(s_err[S_SC]), .irq(sc_irq), .cl_en(cl_en),
        .cl_rst_req_n(cl_rst_req_n), .therm_trip(therm_unused), .vid(vid_unused));
    vz_rst_sync u_ers(.clk, .arst_n(sys_rst_n && cl_rst_req_n), .rst_n(eng_rst_n));
    logic [11:0] awaddr, araddr; logic awvalid, awready, wvalid, wready, bvalid, bready, arvalid, arready, rvalid, rready;
    logic [31:0] wdata, rdata; logic [3:0] wstrb; logic [1:0] bresp, rresp;
    vz_soc_axil_m u_axm(.clk, .rst_n(sys_rst_n), .en(1'b1), .req(req[S_ENG]), .addr(q_addr[11:0]), .we(q_we),
        .wdata(q_wdata), .ack(s_ack[S_ENG]), .rdata(s_rdata[32*S_ENG +: 32]), .err(s_err[S_ENG]),
        .m_awaddr(awaddr), .m_awvalid(awvalid), .m_awready(awready), .m_wdata(wdata), .m_wstrb(wstrb),
        .m_wvalid(wvalid), .m_wready(wready), .m_bresp(bresp), .m_bvalid(bvalid), .m_bready(bready),
        .m_araddr(araddr), .m_arvalid(arvalid), .m_arready(arready), .m_rdata(rdata), .m_rresp(rresp),
        .m_rvalid(rvalid), .m_rready(rready));
    logic [15:0] tst_eng; logic tf_eng;
    vz_engine2_axi #(.L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QWDW(256), .DDW(32),
        .QLANES(QLANES), .QBANK_AW(QBANK_AW), .QMEM(QMEM), .QDIVW(QDIVW), .IMEM(IMEM), .XU(XU)) u_eng(
        .aclk(clk), .aresetn(eng_rst_n),
        .s_awaddr(awaddr), .s_awvalid(awvalid), .s_awready(awready), .s_wdata(wdata), .s_wstrb(wstrb),
        .s_wvalid(wvalid), .s_wready(wready), .s_bresp(bresp), .s_bvalid(bvalid), .s_bready(bready),
        .s_araddr(araddr), .s_arvalid(arvalid), .s_arready(arready), .s_rdata(rdata), .s_rresp(rresp),
        .s_rvalid(rvalid), .s_rready(rready),
        .mw_araddr, .mw_arlen, .mw_arsize, .mw_arburst, .mw_arvalid, .mw_arready, .mw_rdata, .mw_rresp, .mw_rlast,
        .mw_rvalid, .mw_rready,
        .md_araddr, .md_arlen, .md_arsize, .md_arburst, .md_arvalid, .md_arready, .md_rdata, .md_rresp, .md_rlast,
        .md_rvalid, .md_rready, .md_awaddr, .md_awlen, .md_awsize, .md_awburst, .md_awvalid, .md_awready,
        .md_wdata, .md_wstrb, .md_wlast, .md_wvalid, .md_wready, .md_bresp, .md_bvalid, .md_bready,
        .irq(e_irq), .tst_i(tst_eng), .tst_o(tf_eng));

    // ---------------- UART, timer / watchdog, MBIST
    logic u_irq, t_irq, mb_busy;
    vzp1_uart u_uart(.clk, .rst_n(sys_rst_n), .req(req[S_UART]), .addr(q_addr[11:0]), .we(q_we), .wdata(q_wdata),
        .ack(s_ack[S_UART]), .rdata(s_rdata[32*S_UART +: 32]), .err(s_err[S_UART]), .irq(u_irq), .txd(uart_txd),
        .rxd(uart_rxd));
    vzp1_timer u_tmr(.clk, .rst_n(sys_rst_n), .req(req[S_TMR]), .addr(q_addr[11:0]), .we(q_we), .wdata(q_wdata),
        .ack(s_ack[S_TMR]), .rdata(s_rdata[32*S_TMR +: 32]), .err(s_err[S_TMR]), .irq(t_irq), .wdt_rst(wdt_req),
        .sw_rst(sw_req), .rst_cause, .cause_clr);
    vzp1_mbist #(.NG(2)) u_mb(.clk, .rst_n(sys_rst_n), .req(req[S_MB]), .addr(q_addr[11:0]), .we(q_we),
        .wdata(q_wdata), .ack(s_ack[S_MB]), .rdata(s_rdata[32*S_MB +: 32]), .err(s_err[S_MB]), .j_ctrl(mb_jctrl), .j_we(mb_jwe),
        .status(mb_status), .tst({tst_ram, tst_eng}), .tst_fail({tf_ram, tf_eng}), .busy(mb_busy));

    // ---------------- interrupt controller
    vz_irq_ctrl #(.NSRC(8), .EDGE(8'b0000_1100)) u_ic(.clk, .rst_n(sys_rst_n),
        .src({ext_irq, l_irq, t_irq, u_irq, ecc_unc_ev, ecc_cor_ev, sc_irq, e_irq && eng_rst_n}), .req(req[S_IC]),
        .addr(q_addr[11:0]), .we(q_we), .wdata(q_wdata), .ack(s_ack[S_IC]), .rdata(s_rdata[32*S_IC +: 32]), .err(s_err[S_IC]),
        .irq(cpu_irq));

    // ---------------- debug port (simulation console / end; scratch; ECC counters)
    logic [31:0] scratch;
    always_ff @(posedge clk or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            db_ack <= 1'b0; db_err <= 1'b0; db_rdata <= '0; con_valid <= 1'b0; con_data <= '0;
            dbg_end <= 1'b0; dbg_code <= '0; scratch <= '0;
        end else begin
            db_ack <= req[S_DB]; db_err <= 1'b0; db_rdata <= '0; con_valid <= 1'b0; dbg_end <= 1'b0;
            if (req[S_DB]) case (q_addr[11:0])
                12'h000: if (q_we) begin con_valid <= 1'b1; con_data <= q_wdata[7:0]; end
                12'h020: if (q_we) begin dbg_end <= 1'b1; dbg_code <= q_wdata; end
                12'h024: if (q_we) scratch <= q_wdata; else db_rdata <= scratch;
                12'h028: if (!q_we) db_rdata <= n_cor; else db_err <= 1'b1;
                12'h02C: if (!q_we) db_rdata <= n_unc; else db_err <= 1'b1;
                12'h030: if (!q_we) db_rdata <= n_scr; else db_err <= 1'b1;
                12'h034: if (!q_we) db_rdata <= {31'd0, mb_busy}; else db_err <= 1'b1;
                default: db_err <= 1'b1;
            endcase
        end
    end
    logic unused;
    assign unused = ^{rvfi_insn, rvfi_rd_wdata, rvfi_rd, therm_unused, vid_unused, cl_en, mw_araddr[63:32],
                      md_araddr[63:32], md_awaddr[63:32], mw_arsize, mw_arburst, md_arsize, md_arburst, md_awsize,
                      md_awburst, q_addr[31:28]};
endmodule
