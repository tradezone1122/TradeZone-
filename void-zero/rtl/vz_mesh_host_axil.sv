// VOID ZERO RTL — R2: AXI4-Lite -> mesh host bridge for the multi-engine top (rtl/vz_multi_engine2.sv).
// Vendor-neutral: the board connects the AXI4-Lite slave to its host link (PCIe DMA IP's AXI-Lite master or an
// embedded CPU) and this bridge to the mesh host port (node 0). A PCIe endpoint itself is vendor IP and is not part of
// this repository; whatever IP is used only has to present AXI4-Lite to this module.
// Single clock domain; aresetn active low.
//
// The host sends 128-bit request flits (rtl/vz_engine2_node.sv format) through a TX queue and reads response / data
// flits from an RX queue. Protocol contract (deadlock freedom, docs/VOID_ZERO_MULTI_ENGINE.md): VC 0 (responses / data)
// must ALWAYS be consumed by the host port, so the bridge never back-pressures VC 0. A VC 0 flit that arrives while the
// RX queue is full is dropped and counted (RX_DROPPED, STATUS[2] sticky, IRQ). The driver prevents that with credits:
// at most RXD requests that produce a response (RD, STAT, START, COPY, COPYM) outstanding, and no COPY to node 0 larger
// than the free RX space (reference procedure: the driver loop of rtl/tb/tb_multi_engine2_axil.sv; docs/VOID_ZERO_FPGA_DEPLOYMENT.md). VC 1 flits addressed to the host (none in the protocol) are only
// accepted while the RX queue has room.
//
// AXI4-Lite registers (32-bit, byte address [11:0]; full-word accesses, wstrb ignored; unmapped -> SLVERR):
//   0x000 ID         RO  32'h565A_0101 ("VZ", mesh host bridge v1)
//   0x004 CAPS       RO  [3:0] X  [7:4] Y  [15:8] log2 TXD  [23:16] log2 RXD
//   0x008 CTRL       WO  bit0 CLR (sticky STATUS errors, IRQ_STAT, counters)
//   0x00C STATUS     RO  [0] RX not empty  [1] TX full  [2] RX overflow (sticky)  [3] TX write while full (sticky)
//                        [4] RX read while empty (sticky)  [5] irq
//   0x010 TX_W0 .. 0x01C TX_W3   WO  flit bits [31:0] .. [127:96]; the TX_W3 write queues the flit (SLVERR if full)
//   0x020 TX_FREE    RO  free TX entries
//   0x030 RX_W0 .. 0x03C RX_W3   RO  head flit bits [31:0] .. [127:96]; reading RX_W3 removes it (SLVERR if empty)
//   0x040 RX_COUNT   RO  flits waiting
//   0x044 IRQ_EN     RW  [0] RX not empty  [1] a DONE flit arrived  [2] RX overflow
//   0x048 IRQ_STAT   R/W1C [1] DONE arrived  [2] RX overflow                (irq = level, any enabled source)
//   0x04C RX_DROPPED RO  0x050 TX_TOTAL RO  0x054 RX_TOTAL RO  0x058 DONE_TOTAL RO
// HDL simulation (tests/test_rtl_mesh_host_axil.py); no frequency claim.
module vz_mesh_host_axil #(
    parameter int X = 2, parameter int Y = 2,
    parameter int TXD = 16,                  // TX queue depth (power of 2)
    parameter int RXD = 64                   // RX queue depth (power of 2)
) (
    input  logic          aclk,
    input  logic          aresetn,
    input  logic [11:0]   s_awaddr,
    input  logic          s_awvalid,
    output logic          s_awready,
    input  logic [31:0]   s_wdata,
    input  logic [3:0]    s_wstrb,
    input  logic          s_wvalid,
    output logic          s_wready,
    output logic [1:0]    s_bresp,
    output logic          s_bvalid,
    input  logic          s_bready,
    input  logic [11:0]   s_araddr,
    input  logic          s_arvalid,
    output logic          s_arready,
    output logic [31:0]   s_rdata,
    output logic [1:0]    s_rresp,
    output logic          s_rvalid,
    input  logic          s_rready,
    output logic          irq,
    // mesh host port (node 0)
    output logic          h_inj_valid,
    output logic [127:0]  h_inj_flit,
    input  logic [1:0]    h_inj_ready,
    input  logic          h_ej_valid,
    input  logic [127:0]  h_ej_flit,
    output logic [1:0]    h_ej_ready
);
    localparam int TW = $clog2(TXD), RW = $clog2(RXD);
    localparam logic [31:0] ID = 32'h565A_0101;
    localparam logic [31:0] CAPS = {8'b0, 8'(RW), 8'(TW), 4'(Y), 4'(X)};

    logic [127:0] txq [0:TXD-1];
    logic [127:0] rxq [0:RXD-1];
    logic [TW-1:0] tx_hd, tx_tl;
    logic [TW:0]   tx_cnt;
    logic [RW-1:0] rx_hd, rx_tl;
    logic [RW:0]   rx_cnt;
    logic [95:0]   tx_stage;
    logic          ovf, txe, rxe;
    logic [2:0]    irq_en;
    logic [2:1]    irq_st;
    logic [31:0]   rx_drop, tx_total, rx_total, done_total;
    logic          tx_pop, rx_push, rx_pop, tx_push;
    logic          wgo;

    // ---------------- mesh side
    assign h_inj_valid = tx_cnt != '0;
    assign h_inj_flit  = txq[tx_hd];
    assign tx_pop      = h_inj_valid && h_inj_ready[txq[tx_hd][119]];
    assign h_ej_ready  = {rx_cnt < (RW+1)'(RXD), 1'b1};                // VC 0 never back-pressured
    assign rx_push     = h_ej_valid && rx_cnt < (RW+1)'(RXD);
    assign irq         = |(irq_en & {irq_st[2], irq_st[1], rx_cnt != '0});

    // ---------------- AXI-Lite write channel (address and data together, one response outstanding)
    assign wgo       = s_awvalid && s_wvalid && !s_bvalid;
    assign s_awready = wgo;
    assign s_wready  = wgo;
    assign tx_push   = wgo && s_awaddr == 12'h01C && tx_cnt < (TW+1)'(TXD);
    assign s_arready = !s_rvalid;
    assign rx_pop    = s_arvalid && s_arready && s_araddr == 12'h03C && rx_cnt != '0;

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            tx_hd <= '0; tx_tl <= '0; tx_cnt <= '0; rx_hd <= '0; rx_tl <= '0; rx_cnt <= '0; tx_stage <= '0;
            ovf <= 1'b0; txe <= 1'b0; rxe <= 1'b0; irq_en <= '0; irq_st <= '0; rx_drop <= '0; tx_total <= '0;
            rx_total <= '0; done_total <= '0; s_bvalid <= 1'b0; s_bresp <= 2'b00; s_rvalid <= 1'b0; s_rdata <= '0;
            s_rresp <= 2'b00;
        end else begin
            // queues
            if (tx_push) begin txq[tx_tl] <= {s_wdata, tx_stage}; tx_tl <= tx_tl + 1'b1; tx_total <= tx_total + 32'd1; end
            if (tx_pop) tx_hd <= tx_hd + 1'b1;
            tx_cnt <= tx_cnt + (tx_push ? 1'b1 : 1'b0) - (tx_pop ? 1'b1 : 1'b0);
            if (h_ej_valid) begin
                if (rx_push) begin rxq[rx_tl] <= h_ej_flit; rx_tl <= rx_tl + 1'b1; rx_total <= rx_total + 32'd1; end
                else begin rx_drop <= rx_drop + 32'd1; ovf <= 1'b1; irq_st[2] <= 1'b1; end
                if (h_ej_flit[118:115] == 4'd11) begin done_total <= done_total + 32'd1; irq_st[1] <= 1'b1; end
            end
            if (rx_pop) rx_hd <= rx_hd + 1'b1;
            rx_cnt <= rx_cnt + (rx_push ? 1'b1 : 1'b0) - (rx_pop ? 1'b1 : 1'b0);
            // writes
            if (s_bvalid && s_bready) s_bvalid <= 1'b0;
            if (wgo) begin
                s_bvalid <= 1'b1; s_bresp <= 2'b00;
                case (s_awaddr)
                    12'h008: if (s_wdata[0]) begin
                                 ovf <= 1'b0; txe <= 1'b0; rxe <= 1'b0; irq_st <= '0; rx_drop <= '0; tx_total <= '0;
                                 rx_total <= '0; done_total <= '0;
                             end
                    12'h010: tx_stage[31:0]  <= s_wdata;
                    12'h014: tx_stage[63:32] <= s_wdata;
                    12'h018: tx_stage[95:64] <= s_wdata;
                    12'h01C: if (!tx_push) begin txe <= 1'b1; s_bresp <= 2'b10; end
                    12'h044: irq_en <= s_wdata[2:0];
                    12'h048: irq_st <= irq_st & ~s_wdata[2:1];
                    default: s_bresp <= 2'b10;
                endcase
            end
            // reads (one cycle)
            if (s_rvalid && s_rready) s_rvalid <= 1'b0;
            if (s_arvalid && s_arready) begin
                s_rvalid <= 1'b1; s_rresp <= 2'b00;
                case (s_araddr)
                    12'h000: s_rdata <= ID;
                    12'h004: s_rdata <= CAPS;
                    12'h00C: s_rdata <= {26'b0, irq, rxe, txe, ovf, tx_cnt == (TW+1)'(TXD), rx_cnt != '0};
                    12'h020: s_rdata <= 32'(TXD) - 32'(tx_cnt);
                    12'h030, 12'h034, 12'h038, 12'h03C:
                        if (rx_cnt == '0) begin s_rdata <= '0; s_rresp <= 2'b10; rxe <= 1'b1; end
                        else s_rdata <= rxq[rx_hd][32 * s_araddr[3:2] +: 32];
                    12'h040: s_rdata <= 32'(rx_cnt);
                    12'h044: s_rdata <= {29'b0, irq_en};
                    12'h048: s_rdata <= {29'b0, irq_st, 1'b0};
                    12'h04C: s_rdata <= rx_drop;
                    12'h050: s_rdata <= tx_total;
                    12'h054: s_rdata <= rx_total;
                    12'h058: s_rdata <= done_total;
                    default: begin s_rdata <= '0; s_rresp <= 2'b10; end
                endcase
            end
        end
    end

`ifdef FORMAL
    // R3 formal (rtl/formal/fv_mesh_host_axil.ys): for ANY AXI-Lite master and ANY mesh behaviour (every input free),
    //   * VC 0 is never back-pressured; VC 1 only while the RX queue has room (deadlock-freedom contract);
    //   * queue counters / pointers consistent, never over- or underflow;
    //   * AXI-Lite slave obligations: a pending B / R response is held (valid, resp, data stable) until accepted, and
    //     no new request is accepted while one is pending;
    //   * flit accounting: every flit the mesh offers since the last CLR is either queued (RX_TOTAL) or dropped and
    //     counted (RX_DROPPED) — nothing silently lost;
    //   * FIFO integrity (TX and RX): an arbitrarily chosen flit (free choice at push time) leaves the queue unchanged
    //     and in order (tracked by its distance from the head).
    (* anyseq *) logic f_pick_rx, f_pick_tx;
    logic         f_past = 1'b0, f_bhold = 1'b0, f_rhold = 1'b0;
    logic [1:0]   f_bresp = '0, f_rresp = '0;
    logic [31:0]  f_rdata = '0, f_offered = '0;
    logic [1:0]   f_rx_st = '0, f_tx_st = '0;                 // 0 free, 1 tracking, 2 checked
    logic [RW:0]  f_rx_off = '0;
    logic [TW:0]  f_tx_off = '0;
    logic [127:0] f_rx_d = '0, f_tx_d = '0;
    logic         f_clr;
    assign f_clr = wgo && s_awaddr == 12'h008 && s_wdata[0];
    always_ff @(posedge aclk) begin
        f_past  <= 1'b1;
        f_bhold <= s_bvalid && !s_bready; f_bresp <= s_bresp;
        f_rhold <= s_rvalid && !s_rready; f_rresp <= s_rresp; f_rdata <= s_rdata;
        f_offered <= f_clr ? 32'd0 : f_offered + (h_ej_valid ? 32'd1 : 32'd0);
        // RX tracked flit
        if (f_rx_st == 2'd0 && rx_push && f_pick_rx) begin
            f_rx_st <= 2'd1; f_rx_d <= h_ej_flit;
            f_rx_off <= rx_cnt - (rx_pop ? 1'b1 : 1'b0);
        end else if (f_rx_st == 2'd1 && rx_pop) begin
            if (f_rx_off == '0) f_rx_st <= 2'd2; else f_rx_off <= f_rx_off - 1'b1;
        end
        // TX tracked flit
        if (f_tx_st == 2'd0 && tx_push && f_pick_tx) begin
            f_tx_st <= 2'd1; f_tx_d <= {s_wdata, tx_stage};
            f_tx_off <= tx_cnt - (tx_pop ? 1'b1 : 1'b0);
        end else if (f_tx_st == 2'd1 && tx_pop) begin
            if (f_tx_off == '0) f_tx_st <= 2'd2; else f_tx_off <= f_tx_off - 1'b1;
        end
    end
    always @* begin
        assert (h_ej_ready[0]);
        if (h_ej_ready[1]) assert (rx_cnt < (RW+1)'(RXD));
        assert (rx_cnt <= (RW+1)'(RXD) && tx_cnt <= (TW+1)'(TXD));
        assert (RW'(rx_tl - rx_hd) == RW'(rx_cnt));
        assert (TW'(tx_tl - tx_hd) == TW'(tx_cnt));
        if (rx_cnt == (RW+1)'(RXD)) assert (rx_tl == rx_hd);
        if (tx_cnt == (TW+1)'(TXD)) assert (tx_tl == tx_hd);
        if (s_bvalid) assert (!s_awready && !s_wready);
        if (s_rvalid) assert (!s_arready);
        if (f_past && f_bhold) assert (s_bvalid && s_bresp == f_bresp);
        if (f_past && f_rhold) assert (s_rvalid && s_rresp == f_rresp && s_rdata == f_rdata);
        assert (rx_total + rx_drop == f_offered);
        if (rx_pop) assert (rx_cnt != '0);
        if (tx_pop) assert (tx_cnt != '0);
        if (f_rx_st == 2'd1) begin
            assert (f_rx_off < rx_cnt);
            assert (rxq[RW'(rx_hd + RW'(f_rx_off))] == f_rx_d);
        end
        if (f_tx_st == 2'd1) begin
            assert (f_tx_off < tx_cnt);
            assert (txq[TW'(tx_hd + TW'(f_tx_off))] == f_tx_d);
        end
    end
`endif
endmodule
