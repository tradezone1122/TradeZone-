// VOID ZERO RTL (H1.3) — generic board wrapper of one compute tile: AXI4-Lite control/status registers, an
// AXI4-Stream load port (DMA -> weight / activation / epilogue-metadata memories), an AXI4-Stream result port
// (tile -> DMA), and a level interrupt. Vendor-neutral: no PLL, no PCIe/XDMA core, no board pins — those belong to the
// board-specific top that instantiates this wrapper (docs/H1_BOARD_REQUIREMENTS.md, fpga/). Single clock domain
// (aclk); active-low reset aresetn (asynchronous assertion, like the tile; the board top must release it
// synchronously to aclk).
//
// AXI4-Lite registers (32-bit, byte addresses; wstrb ignored: full-word writes only; unmapped -> SLVERR):
//   0x00 ID        RO  32'h565A_0001 ("VZ", wrapper version 1)
//   0x04 CAPS      RO  [7:0] LANES  [12:8] BANK_AW  [17:13] ACT_AW  [22:18] OUT_AW  [25:24] EPI
//   0x08 CTRL      WO  bit0 START (QMV with WBASE/ROWS/GROUPS)  bit1 CLRERR (tile + wrapper errors)  bit2 RB_START
//   0x0C STATUS    RO  [0] busy  [1] readback active  [2] command pending  [7:4] tile err_code  [8] wrapper error
//                      [9] done (sticky until CLRERR or next START)  [10] irq line
//   0x10 WBASE     RW  [15:0]         0x14 ROWS  RW [15:0]          0x18 GROUPS RW [7:0]
//   0x1C PERF      RO  tile cycle counter of the last QMV
//   0x20 IRQ_EN    RW  [0] done  [1] error
//   0x24 IRQ_STAT  R/W1C [0] done  [1] error (rising edge of err_code != 0, or a wrapper error)
//   0x28 RB_ADDR   RW  [15:0] first result address {lane, word}     0x2C RB_COUNT RW [15:0] words (0 = nothing)
//   0x30 HOLD      RW  [0] holds the tile pipeline (tile stall input) — host-imposed backpressure / debug
// Wrapper errors (STATUS[8], IRQ_STAT[1]): START or RB_START while busy / pending / reading back (ignored).
//
// Load stream (ld_*): one beat = one tile write. tuser = {meta, sel, addr[15:0]} with the tile memory map of
// rtl/vz_tile.sv (sel 0 bank / 1 activations; meta 1 = epilogue metadata). tready = 0 while the tile is busy, a
// command is pending or a readback runs (the tile would drop the write: error 6), so the DMA is back-pressured instead.
// Address errors are the tile's (error 7). tlast is not needed (accepted and ignored).
// Result stream (rs_*): RB_START streams RB_COUNT 32-bit words from RB_ADDR upwards (tile result read port),
// tlast on the final word; honours tready (any backpressure pattern).
module vz_axi_tile #(
    parameter int EPI = 2, parameter int LANES = 4, parameter int BANK_AW = 11, parameter int ACT_AW = 6,
    parameter int OUT_AW = 10
) (
    input  logic         aclk,
    input  logic         aresetn,
    // AXI4-Lite slave
    input  logic         s_awvalid,
    output logic         s_awready,
    input  logic [7:0]   s_awaddr,
    input  logic         s_wvalid,
    output logic         s_wready,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [31:0]  s_wdata,          // registers are at most 16 bits wide
    /* verilator lint_on UNUSEDSIGNAL */
    output logic         s_bvalid,
    input  logic         s_bready,
    output logic [1:0]   s_bresp,
    input  logic         s_arvalid,
    output logic         s_arready,
    input  logic [7:0]   s_araddr,
    output logic         s_rvalid,
    input  logic         s_rready,
    output logic [31:0]  s_rdata,
    output logic [1:0]   s_rresp,
    // AXI4-Stream load (DMA -> tile)
    input  logic         ld_tvalid,
    output logic         ld_tready,
    input  logic [511:0] ld_tdata,
    input  logic [17:0]  ld_tuser,
    // AXI4-Stream results (tile -> DMA)
    output logic         rs_tvalid,
    input  logic         rs_tready,
    output logic [31:0]  rs_tdata,
    output logic         rs_tlast,
    // interrupt (level, active high)
    output logic         irq
);
    localparam logic [31:0] ID = 32'h565A_0001;
    localparam logic [31:0] CAPS = {6'b0, 2'(EPI), 1'b0, 5'(OUT_AW), 5'(ACT_AW), 5'(BANK_AW), 8'(LANES)};

    // ------------------------------------------------ tile
    logic        t_wr_valid, t_cmd_valid, t_cmd_ready, t_busy, t_done, hold;
    logic [3:0]  t_cmd_op, t_err;
    logic [31:0] t_perf;
    logic [15:0] t_rd_addr, wbase, rows, rb_addr, rb_count;
    logic [7:0]  groups;
    logic signed [31:0] t_rd_data;
    /* verilator lint_off UNUSEDSIGNAL */
    logic tst_unused;                       // memory test bus not used here
    /* verilator lint_on UNUSEDSIGNAL */
    vz_tile #(.EPI(EPI), .LANES(LANES), .BANK_AW(BANK_AW), .ACT_AW(ACT_AW), .OUT_AW(OUT_AW)) u_tile (
        .clk(aclk), .rst_n(aresetn), .stall(hold),
        .wr_valid(t_wr_valid), .wr_sel(ld_tuser[16]), .wr_meta(ld_tuser[17]), .wr_addr(ld_tuser[15:0]), .wr_data(ld_tdata), .wr_n(4'd0),
        .cmd_valid(t_cmd_valid), .cmd_ready(t_cmd_ready), .cmd_op(t_cmd_op), .cmd_wbase(wbase), .cmd_rows(rows),
        .cmd_groups(groups), .busy(t_busy), .done(t_done), .err_code(t_err), .perf_cycles(t_perf),
        .rd_addr(t_rd_addr), .rd_data(t_rd_data), .tst_i(16'd0), .tst_o(tst_unused));

    // ------------------------------------------------ command / readback state
    logic        cmd_pend, rb_act, done_st, wrap_err;
    logic [1:0]  irq_en, irq_st;
    logic [3:0]  err_q;
    typedef enum logic [1:0] { R_IDLE, R_ADDR, R_DATA, R_SEND } rb_t;
    rb_t         rst;
    logic [15:0] rb_left;
    logic        busy_any;
    assign busy_any    = t_busy || cmd_pend || rb_act;
    assign t_cmd_valid = cmd_pend;
    assign ld_tready   = !busy_any;
    assign t_wr_valid  = ld_tvalid && ld_tready;
    assign irq         = |(irq_st & irq_en);

    // ------------------------------------------------ AXI4-Lite write channel
    logic        wr_go, wr_ok;
    logic [7:0]  waddr;
    assign wr_go     = s_awvalid && s_wvalid && !s_bvalid;
    assign s_awready = wr_go;
    assign s_wready  = wr_go;
    assign waddr     = s_awaddr;
    always_comb
        case (waddr)
            8'h08, 8'h10, 8'h14, 8'h18, 8'h20, 8'h24, 8'h28, 8'h2C, 8'h30: wr_ok = 1'b1;
            default: wr_ok = 1'b0;
        endcase

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            s_bvalid <= 1'b0; s_bresp <= 2'b00;
            wbase <= '0; rows <= '0; groups <= '0; rb_addr <= '0; rb_count <= '0; hold <= 1'b0;
            irq_en <= '0; irq_st <= '0; cmd_pend <= 1'b0; t_cmd_op <= 4'd0; done_st <= 1'b0; wrap_err <= 1'b0;
            err_q <= '0; rb_act <= 1'b0; rst <= R_IDLE; rb_left <= '0; t_rd_addr <= '0;
            rs_tvalid <= 1'b0; rs_tdata <= '0; rs_tlast <= 1'b0;
        end else begin
            // tile command handshake
            if (cmd_pend && t_cmd_ready) cmd_pend <= 1'b0;
            // status events
            err_q <= t_err;
            if (t_done) begin done_st <= 1'b1; irq_st[0] <= 1'b1; end
            if (t_err != 0 && err_q == 0) irq_st[1] <= 1'b1;
            // register writes
            if (s_bvalid && s_bready) s_bvalid <= 1'b0;
            if (wr_go) begin
                s_bvalid <= 1'b1;
                s_bresp  <= wr_ok ? 2'b00 : 2'b10;
                case (waddr)
                    8'h08: begin
                        if (s_wdata[1]) begin                                   // CLRERR
                            if (!cmd_pend) begin cmd_pend <= 1'b1; t_cmd_op <= 4'd2; end
                            wrap_err <= 1'b0; done_st <= 1'b0;
                        end
                        if (s_wdata[0]) begin                                   // START
                            if (busy_any || s_wdata[1]) begin wrap_err <= 1'b1; irq_st[1] <= 1'b1; end
                            else begin cmd_pend <= 1'b1; t_cmd_op <= 4'd1; done_st <= 1'b0; end
                        end
                        if (s_wdata[2]) begin                                   // RB_START
                            if (busy_any || s_wdata[0] || s_wdata[1]) begin wrap_err <= 1'b1; irq_st[1] <= 1'b1; end
                            else if (rb_count != 0) begin
                                rb_act <= 1'b1; rst <= R_ADDR; rb_left <= rb_count; t_rd_addr <= rb_addr;
                            end
                        end
                    end
                    8'h10: wbase    <= s_wdata[15:0];
                    8'h14: rows     <= s_wdata[15:0];
                    8'h18: groups   <= s_wdata[7:0];
                    8'h20: irq_en   <= s_wdata[1:0];
                    8'h24: irq_st   <= irq_st & ~s_wdata[1:0];
                    8'h28: rb_addr  <= s_wdata[15:0];
                    8'h2C: rb_count <= s_wdata[15:0];
                    8'h30: hold     <= s_wdata[0];
                    default: ;
                endcase
            end
            // readback stream: address -> (1-cycle read) -> data held until tready
            case (rst)
                R_ADDR: rst <= R_DATA;
                R_DATA: begin
                    rs_tvalid <= 1'b1; rs_tdata <= t_rd_data; rs_tlast <= (rb_left == 1); rst <= R_SEND;
                end
                R_SEND: if (rs_tready) begin
                    rs_tvalid <= 1'b0; rs_tlast <= 1'b0;
                    if (rb_left == 1) begin rb_act <= 1'b0; rst <= R_IDLE; end
                    else begin rb_left <= rb_left - 1; t_rd_addr <= t_rd_addr + 1; rst <= R_ADDR; end
                end
                default: ;
            endcase
        end
    end

    // ------------------------------------------------ AXI4-Lite read channel
    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            s_rvalid <= 1'b0; s_rdata <= '0; s_rresp <= 2'b00;
        end else begin
            if (s_rvalid && s_rready) s_rvalid <= 1'b0;
            if (s_arvalid && s_arready) begin
                s_rvalid <= 1'b1; s_rresp <= 2'b00;
                case (s_araddr)
                    8'h00: s_rdata <= ID;
                    8'h04: s_rdata <= CAPS;
                    8'h0C: s_rdata <= {21'b0, irq, done_st, wrap_err, t_err, 1'b0, cmd_pend, rb_act, busy_any};
                    8'h10: s_rdata <= {16'b0, wbase};
                    8'h14: s_rdata <= {16'b0, rows};
                    8'h18: s_rdata <= {24'b0, groups};
                    8'h1C: s_rdata <= t_perf;
                    8'h20: s_rdata <= {30'b0, irq_en};
                    8'h24: s_rdata <= {30'b0, irq_st};
                    8'h28: s_rdata <= {16'b0, rb_addr};
                    8'h2C: s_rdata <= {16'b0, rb_count};
                    8'h30: s_rdata <= {31'b0, hold};
                    default: begin s_rdata <= '0; s_rresp <= 2'b10; end
                endcase
            end
        end
    end
    assign s_arready = !s_rvalid;
endmodule
