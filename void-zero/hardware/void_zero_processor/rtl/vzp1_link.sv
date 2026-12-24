// VZP-1 — off-chip memory link controller (chip side). Connects the engine's two AXI4 masters (weights: read only,
// QW-bit beats; data DMA: read / write, 32-bit beats) and the control CPU's word port to the FPGA companion, which
// holds the model weights and the data images (hardware/void_zero_processor/VZP1_LINK_PROTOCOL.md: byte protocol,
// pins, electrical requirements, error handling). Counterpart: rtl/vzp1_link_fpga.sv.
//
// Pins (22): lk_clk (in, from the FPGA), lk_rst_o (out), TX byte channel chip -> FPGA (lk_tx_d[7:0], lk_tx_v, lk_tx_rdy
// in), RX byte channel FPGA -> chip (lk_rx_d[7:0], lk_rx_v, lk_rx_rdy out). Every pin is registered on lk_clk. A byte
// moves in a cycle in which the sender's valid is high; the sender may send while it samples the receiver's ready
// high, and the receiver must accept 4 more bytes after dropping ready (skid margin).
// Clock domains: core clk (this module's logic) and lk_clk (pin registers); two dual-clock FIFOs
// (rtl/vzp1_async_fifo.sv, 16 bytes each) cross between them, so the two clocks may be unrelated.
//
// Transactions: up to OUTS requests outstanding, answered in order. Request = header (cmd / sequence number, word
// count - 1, byte address) [+ write data] + CRC-8; response = header (type / sequence, status) [+ read data] + CRC-8.
// Errors:
//   * FPGA reports an error (status != 0: bad request CRC, address out of range, unsupported) or the response CRC is
//     wrong: that transaction completes with SLVERR (AXI rresp / bresp = 2, CPU port c_err). Read data beats before
//     the last one may already have been delivered; the error is on the last beat at the latest (no silent
//     corruption: the receiving unit sees an error response). Counted; the link keeps running.
//   * protocol error (wrong sequence number / response type, RX FIFO overflow) or timeout (no byte moved for TIMEOUT
//     core cycles while work is pending): the link enters ERROR. In ERROR every outstanding and every new
//     transaction completes at once with SLVERR (reads deliver the full number of beats, zero data; writes consume
//     their data), so no master ever waits forever. irq = ERROR. Recovery: CTRL.RESET -> wait until nothing is
//     outstanding, drive lk_rst_o for >= 32 core cycles and >= 16 lk_clk cycles (resets both FIFOs and the FPGA
//     endpoint), restart the sequence numbers, leave ERROR. If lk_clk does not run, the reset gives up after TIMEOUT
//     cycles: ERROR stays set and STATUS.rfail = 1.
// Registers (word offset r_addr): 0 ID RO 0x565A4C4B ("VZLK") | 1 CTRL W bit0 RESET (recovery) | 2 STATUS RO [0] run
//   [1] error [3:2] cause (1 timeout, 2 protocol, 3 overflow) [4] recovering [7:5] outstanding [8] rfail | 3 TIMEOUT RW (default
//   65535) | 4 N_REQ RO | 5 N_SLVERR RO (transactions completed with an error) | 6 N_CRC RO (response CRC failures).
// Limits (documented, checked by the tests): DMA writes must have all byte strobes set (full words); addresses are
// the low 32 bits (4 GiB FPGA window), word aligned.
/* verilator lint_off UNUSEDSIGNAL */
module vzp1_link #(
    parameter int QW   = 256,                 // weight-port beat width (multiple of 32)
    parameter int OUTS = 4                    // outstanding requests (power of two)
) (
    input  logic          clk,
    input  logic          rst_n,
    // weight read master (engine mw_*)
    input  logic [31:0]   w_araddr,
    input  logic [7:0]    w_arlen,
    input  logic          w_arvalid,
    output logic          w_arready,
    output logic [QW-1:0] w_rdata,
    output logic [1:0]    w_rresp,
    output logic          w_rlast,
    output logic          w_rvalid,
    input  logic          w_rready,
    // data DMA master (engine md_*, 32-bit)
    input  logic [31:0]   d_araddr,
    input  logic [7:0]    d_arlen,
    input  logic          d_arvalid,
    output logic          d_arready,
    output logic [31:0]   d_rdata,
    output logic [1:0]    d_rresp,
    output logic          d_rlast,
    output logic          d_rvalid,
    input  logic          d_rready,
    input  logic [31:0]   d_awaddr,
    input  logic [7:0]    d_awlen,
    input  logic          d_awvalid,
    output logic          d_awready,
    input  logic [31:0]   d_wdata,
    input  logic [3:0]    d_wstrb,
    input  logic          d_wlast,
    input  logic          d_wvalid,
    output logic          d_wready,
    output logic [1:0]    d_bresp,
    output logic          d_bvalid,
    input  logic          d_bready,
    // control CPU word port: c_req = one-cycle pulse (c_we / c_addr / c_wdata captured), then wait for c_ack (one cycle)
    input  logic          c_req,
    input  logic          c_we,
    input  logic [31:0]   c_addr,
    input  logic [31:0]   c_wdata,
    output logic          c_ack,
    output logic [31:0]   c_rdata,
    output logic          c_err,
    // registers
    input  logic          r_sel,
    input  logic          r_we,
    input  logic [2:0]    r_addr,
    input  logic [31:0]   r_wdata,
    output logic [31:0]   r_rdata,
    output logic          irq,
    // pins
    input  logic          lk_clk,
    output logic          lk_rst_o,
    output logic [7:0]    lk_tx_d,
    output logic          lk_tx_v,
    input  logic          lk_tx_rdy,
    input  logic [7:0]    lk_rx_d,
    input  logic          lk_rx_v,
    output logic          lk_rx_rdy
);
    localparam int WPB = QW / 32;                     // words per weight beat
    localparam int OA  = $clog2(OUTS);
    function automatic logic [7:0] crc8(input logic [7:0] c, input logic [7:0] b);
        logic [7:0] x;
        x = c ^ b;
        for (int i = 0; i < 8; i++) x = x[7] ? ((x << 1) ^ 8'h07) : (x << 1);
        crc8 = x;
    endfunction

    // ------------------------------------------------------------ state shared by TX / RX
    logic        err, rec, lrst, rfail;               // ERROR, recovering, link reset active, last recovery failed
    logic [1:0]  cause;
    logic [31:0] tmo, tcnt, n_req, n_slv, n_crc;
    logic [3:0]  seq;
    logic        ovf_core;

    // ------------------------------------------------------------ CDC FIFOs and pins
    logic       txf_full, txf_empty, rxf_full, rxf_empty, tx_push, rx_pop;
    logic [7:0] tx_byte, txf_q, rxf_q;
    logic [4:0] rxf_free, txf_free_u;
    logic       crst_n, lrst_n1, lrst_n;              // core-side FIFO reset, lk_clk-side reset (synchronised)
    assign crst_n = rst_n && !lrst;
    always_ff @(posedge lk_clk or negedge crst_n)
        if (!crst_n) begin lrst_n1 <= 1'b0; lrst_n <= 1'b0; end
        else begin lrst_n1 <= 1'b1; lrst_n <= lrst_n1; end
    logic       rxv_q, txr_q, ovf_l;
    logic [7:0] rxd_q;
    always_ff @(posedge lk_clk or negedge lrst_n)
        if (!lrst_n) begin rxv_q <= 1'b0; rxd_q <= '0; txr_q <= 1'b0; lk_tx_v <= 1'b0; lk_tx_d <= '0; lk_rx_rdy <= 1'b0;
                           ovf_l <= 1'b0; end
        else begin
            rxv_q <= lk_rx_v; rxd_q <= lk_rx_d; txr_q <= lk_tx_rdy;
            lk_tx_v <= !txf_empty && txr_q;
            if (!txf_empty && txr_q) lk_tx_d <= txf_q;
            lk_rx_rdy <= rxf_free >= 5'd6;                // >= 4-byte skid margin + the two cycles of this flop
            if (rxv_q && rxf_full) ovf_l <= 1'b1;
        end
    vzp1_async_fifo #(.W(8), .A(4)) u_txf(.wclk(clk), .wrst_n(crst_n), .wen(tx_push), .wdata(tx_byte), .wfull(txf_full),
        .wfree(txf_free_u), .rclk(lk_clk), .rrst_n(lrst_n), .ren(!txf_empty && txr_q), .rdata(txf_q), .rempty(txf_empty));
    vzp1_async_fifo #(.W(8), .A(4)) u_rxf(.wclk(lk_clk), .wrst_n(lrst_n), .wen(rxv_q), .wdata(rxd_q), .wfull(rxf_full),
        .wfree(rxf_free), .rclk(clk), .rrst_n(crst_n), .ren(rx_pop), .rdata(rxf_q), .rempty(rxf_empty));
    logic ovf_s1, ovf_s2;
    always_ff @(posedge clk or negedge crst_n)
        if (!crst_n) begin ovf_s1 <= 1'b0; ovf_s2 <= 1'b0; end else begin ovf_s1 <= ovf_l; ovf_s2 <= ovf_s1; end
    assign ovf_core = ovf_s2;
    assign lk_rst_o = lrst;
    // link-reset length measured in lk_clk cycles (16), so a slow link clock still sees a full reset
    logic       lks_n1, lks_n, lr1, lr2, ldone, ld1, ld2;
    logic [4:0] lcnt;
    always_ff @(posedge lk_clk or negedge rst_n)
        if (!rst_n) begin lks_n1 <= 1'b0; lks_n <= 1'b0; end else begin lks_n1 <= 1'b1; lks_n <= lks_n1; end
    always_ff @(posedge lk_clk or negedge lks_n)
        if (!lks_n) begin lr1 <= 1'b0; lr2 <= 1'b0; lcnt <= '0; ldone <= 1'b0; end
        else begin
            lr1 <= lrst; lr2 <= lr1;
            if (!lr2) begin lcnt <= '0; ldone <= 1'b0; end
            else if (!lcnt[4]) lcnt <= lcnt + 5'd1;
            else ldone <= 1'b1;
        end
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin ld1 <= 1'b0; ld2 <= 1'b0; end else begin ld1 <= ldone; ld2 <= ld1; end

    // ------------------------------------------------------------ tracking FIFO (in-order outstanding requests)
    // entry: {src[1:0] (0 W, 1 D, 2 C), we, beats - 1 [7:0], seq[3:0]}
    logic [14:0] trk [OUTS];
    logic [OA:0] tw, tr;
    logic        trk_full, trk_empty, trk_push, trk_pop;
    logic [14:0] trk_in, h;
    assign trk_full  = (tw - tr) == (OA+1)'(OUTS);
    assign trk_empty = (tw == tr);
    assign h = trk[tr[OA-1:0]];
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin tw <= '0; tr <= '0; end
        else begin
            if (trk_push) begin trk[tw[OA-1:0]] <= trk_in; tw <= tw + 1'b1; end
            if (trk_pop) tr <= tr + 1'b1;
        end

    // ------------------------------------------------------------ TX: arbiter + packet builder
    localparam logic [1:0] T_IDLE = 2'd0, T_HDR = 2'd1, T_DATA = 2'd2, T_CRC = 2'd3;
    logic [1:0]  t_st, rr, t_src, sel;
    logic        t_we, t_wv, cq_v, cq_we, any, acc;
    logic [31:0] cq_a, cq_d;
    logic [15:0] t_nwm1, t_wc;
    logic [31:0] t_addr, t_word;
    logic [2:0]  t_bi;
    logic [7:0]  t_crc, t_bm1;
    logic [3:0]  t_seq;
    logic [3:0]  rq;
    assign rq = {cq_v, d_awvalid, d_arvalid, w_arvalid};
    always_comb begin                                 // round robin from rr
        sel = rr; any = 1'b0;
        for (int k = 3; k >= 0; k--) if (rq[2'(rr + 2'(k))]) begin sel = 2'(rr + 2'(k)); any = 1'b1; end
    end
    assign acc = (t_st == T_IDLE) && any && !trk_full && !rec && !lrst;
    assign w_arready = acc && sel == 2'd0;
    assign d_arready = acc && sel == 2'd1;
    assign d_awready = acc && sel == 2'd2;
    assign trk_push  = acc;
    always_comb begin
        case (sel)
            2'd0: trk_in = {2'd0, 1'b0, w_arlen, seq};
            2'd1: trk_in = {2'd1, 1'b0, d_arlen, seq};
            2'd2: trk_in = {2'd1, 1'b1, d_awlen, seq};
            default: trk_in = {2'd2, cq_we, 8'd0, seq};
        endcase
    end
    // byte to send
    always_comb begin
        tx_byte = 8'h00;
        case (t_st)
            T_HDR: case (t_bi)
                3'd0: tx_byte = {t_we ? 4'h2 : 4'h1, t_seq};
                3'd1: tx_byte = t_nwm1[7:0];
                3'd2: tx_byte = t_nwm1[15:8];
                3'd3: tx_byte = t_addr[7:0];
                3'd4: tx_byte = t_addr[15:8];
                3'd5: tx_byte = t_addr[23:16];
                default: tx_byte = t_addr[31:24];
            endcase
            T_DATA: tx_byte = t_word[8*t_bi[1:0] +: 8];
            default: tx_byte = t_crc;
        endcase
    end
    logic t_go;                                       // a byte leaves the builder this cycle (sent, or dropped in ERROR)
    assign t_go    = (t_st == T_HDR || t_st == T_CRC || (t_st == T_DATA && t_wv)) && (err || !txf_full);
    assign tx_push = t_go && !err;
    assign d_wready = (t_st == T_DATA) && !t_wv && t_src == 2'd1;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            t_st <= T_IDLE; rr <= '0; t_src <= '0; t_we <= 1'b0; t_wv <= 1'b0; t_nwm1 <= '0; t_wc <= '0; t_addr <= '0;
            t_word <= '0; t_bi <= '0; t_crc <= '0; cq_v <= 1'b0; cq_we <= 1'b0; cq_a <= '0; cq_d <= '0; t_bm1 <= '0; t_seq <= '0;
        end else begin
            if (c_req) begin cq_v <= 1'b1; cq_we <= c_we; cq_a <= c_addr; cq_d <= c_wdata; end
            case (t_st)
                T_IDLE: if (acc) begin
                    rr <= 2'(sel + 2'd1); t_bi <= '0; t_crc <= '0; t_wc <= '0; t_wv <= 1'b0; t_st <= T_HDR; t_seq <= seq;
                    case (sel)
                        2'd0: begin t_src <= 2'd0; t_we <= 1'b0; t_addr <= w_araddr; t_nwm1 <= 16'((32'(w_arlen) + 1) * WPB - 1); end
                        2'd1: begin t_src <= 2'd1; t_we <= 1'b0; t_addr <= d_araddr; t_nwm1 <= 16'(d_arlen); end
                        2'd2: begin t_src <= 2'd1; t_we <= 1'b1; t_addr <= d_awaddr; t_nwm1 <= 16'(d_awlen); end
                        default: begin
                            t_src <= 2'd2; t_we <= cq_we; t_addr <= cq_a; t_nwm1 <= 16'd0; cq_v <= 1'b0;
                            t_word <= cq_d; t_wv <= cq_we;
                        end
                    endcase
                end
                T_HDR: if (t_go) begin
                    t_crc <= crc8(t_crc, tx_byte);
                    if (t_bi == 3'd6) begin t_bi <= '0; t_st <= t_we ? T_DATA : T_CRC; end
                    else t_bi <= t_bi + 3'd1;
                end
                T_DATA: begin
                    if (d_wready && d_wvalid) begin t_word <= d_wdata; t_wv <= 1'b1; end
                    if (t_go) begin
                        t_crc <= crc8(t_crc, tx_byte);
                        t_bi <= t_bi + 3'd1;
                        if (t_bi[1:0] == 2'd3) begin
                            t_bi <= '0; t_wv <= 1'b0; t_wc <= t_wc + 16'd1;
                            if (t_wc == t_nwm1) t_st <= T_CRC;
                        end
                    end
                end
                default: if (t_go) t_st <= T_IDLE;    // T_CRC
            endcase
        end

    // ------------------------------------------------------------ RX: response parser / beat delivery
    localparam logic [2:0] R_IDLE = 3'd0, R_B0 = 3'd1, R_B1 = 3'd2, R_DAT = 3'd3, R_CRC = 3'd4, R_END = 3'd5, R_FAB = 3'd6;
    logic [2:0]  r_st;
    logic [1:0]  h_src;
    logic        h_we, r_bad, r_ep, r_bv, r_fatal;
    logic [7:0]  h_bm1, r_bc, r_crc, rb;
    logic [3:0]  h_seq;
    logic [1:0]  r_bi;
    logic [31:0] r_w;
    logic [$clog2(WPB > 1 ? WPB : 2)-1:0] r_wi;
    logic [QW-1:0] r_beat;
    logic        rv, take;                            // byte available / consumed this cycle
    assign {h_src, h_we, h_bm1, h_seq} = h;
    assign rv   = err || !rxf_empty;
    assign rb   = err ? 8'h00 : rxf_q;
    assign rx_pop = take && !err;
    always_comb begin
        take = 1'b0;
        case (r_st)
            R_B0, R_B1, R_CRC: take = rv;
            R_DAT: take = rv && !r_bv;
            default: take = 1'b0;
        endcase
    end
    // beat outputs
    logic out_v, out_last;
    logic [1:0] out_resp;
    assign w_rvalid = out_v && h_src == 2'd0 && !h_we;
    assign d_rvalid = out_v && h_src == 2'd1 && !h_we;
    assign d_bvalid = out_v && h_src == 2'd1 && h_we;
    assign w_rdata = r_beat;
    assign d_rdata = r_beat[31:0];
    assign w_rlast = out_last; assign d_rlast = out_last;
    assign w_rresp = out_resp; assign d_rresp = out_resp; assign d_bresp = out_resp;
    logic out_hs;
    assign out_hs = (w_rvalid && w_rready) || (d_rvalid && d_rready) || (d_bvalid && d_bready) || c_ack;
    assign c_ack   = out_v && h_src == 2'd2;
    assign c_rdata = r_beat[31:0];
    assign c_err   = out_resp != 2'b00;
    assign trk_pop = out_hs && out_last;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            r_st <= R_IDLE; r_bad <= 1'b0; r_ep <= 1'b0; r_bv <= 1'b0; r_bc <= '0; r_crc <= '0; r_bi <= '0; r_w <= '0;
            r_wi <= '0; r_beat <= '0; out_v <= 1'b0; out_last <= 1'b0; out_resp <= '0; r_fatal <= 1'b0;
            n_slv <= '0; n_crc <= '0;
        end else begin
            r_fatal <= 1'b0;
            if (out_hs) begin
                out_v <= 1'b0; r_bv <= 1'b0;
                if (out_resp != 2'b00 && out_last) n_slv <= n_slv + 32'd1;
                if (!out_last) r_bc <= r_bc + 8'd1;
            end
            case (r_st)
                R_IDLE: if (!trk_empty) begin r_st <= R_B0; r_bad <= 1'b0; r_ep <= 1'b0; r_bc <= '0; r_bi <= '0; r_wi <= '0; end
                R_B0: if (take) begin
                    r_crc <= crc8(8'h00, rb);
                    if (err) r_bad <= 1'b1;
                    else if (rb[3:0] != h_seq || !(rb[7:4] == (h_we ? 4'h9 : 4'h8) || rb[7:4] == 4'hE)) begin
                        r_bad <= 1'b1; r_fatal <= 1'b1;           // protocol error: ERROR, this one fabricated
                    end else r_ep <= rb[7:4] == 4'hE;
                    r_st <= R_B1;
                end
                R_B1: if (take) begin
                    r_crc <= crc8(r_crc, rb);
                    if (err || r_bad) begin r_bad <= 1'b1; r_st <= R_FAB; end          // fabricated / protocol error
                    else if (r_ep) begin r_bad <= 1'b1; r_st <= R_CRC; end            // error packet: B0 B1 CRC
                    else if (rb != 8'h00) begin r_bad <= 1'b1; r_fatal <= 1'b1; r_st <= R_FAB; end  // status only in error packets
                    else r_st <= h_we ? R_CRC : R_DAT;
                end
                R_DAT: if (take) begin
                    r_crc <= crc8(r_crc, rb);
                    r_w[8*r_bi +: 8] <= rb;
                    r_bi <= r_bi + 2'd1;
                    if (r_bi == 2'd3) begin
                        r_beat[32*(h_src == 2'd0 ? 32'(r_wi) : 32'd0) +: 32] <= {rb, r_w[23:0]};
                        if (h_src != 2'd0 || 32'(r_wi) == WPB - 1) begin
                            r_wi <= '0;
                            if (r_bc == h_bm1) r_st <= R_CRC;          // last beat: hold until the CRC is checked
                            else begin r_bv <= 1'b1; out_v <= 1'b1; out_last <= 1'b0; out_resp <= err ? 2'b10 : 2'b00; end
                        end else r_wi <= r_wi + 1'b1;
                    end
                end
                R_CRC: if (take) begin
                    logic bad;
                    bad = err || r_bad || (r_crc != rb);
                    if (!err && !r_bad && r_crc != rb) n_crc <= n_crc + 32'd1;
                    if (h_we || !r_bad) begin
                        out_v <= 1'b1; out_last <= 1'b1; out_resp <= bad ? 2'b10 : 2'b00;
                        if (h_we) r_beat <= '0;
                        r_st <= R_END;
                    end else begin r_beat <= '0; r_st <= R_FAB; end   // error packet on a read: fabricate the beats
                end
                R_END: if (out_hs) r_st <= R_IDLE;
                R_FAB: begin                                       // all beats with SLVERR, zero data
                    if (!out_v || out_hs) begin
                        if (out_hs && out_last) r_st <= R_IDLE;
                        else begin
                            out_v <= 1'b1; out_resp <= 2'b10; r_beat <= '0;
                            out_last <= h_we || (out_hs ? r_bc + 8'd1 : r_bc) == h_bm1;
                        end
                    end
                end
                default: r_st <= R_IDLE;
            endcase
        end

    // ------------------------------------------------------------ ERROR, timeout, recovery, registers
    logic [31:0] rcnt;
    logic       progress, stalled;
    assign progress = tx_push || rx_pop;
    // waiting on the LINK (a byte to receive, or room to send), not on a master's ready / data
    assign stalled  = (((r_st == R_B0 || r_st == R_B1 || r_st == R_CRC) || (r_st == R_DAT && !r_bv)) && !rv) ||
                      ((t_st == T_HDR || t_st == T_CRC || (t_st == T_DATA && t_wv)) && txf_full);
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            err <= 1'b0; cause <= '0; rec <= 1'b0; lrst <= 1'b0; rcnt <= '0; rfail <= 1'b0; tmo <= 32'd65535; tcnt <= '0; seq <= '0;
            n_req <= '0;
        end else begin
            if (acc) begin seq <= seq + 4'd1; n_req <= n_req + 32'd1; end
            if (!err && !lrst) begin
                if (r_fatal) begin err <= 1'b1; cause <= 2'd2; end
                else if (ovf_core) begin err <= 1'b1; cause <= 2'd3; end
                else if (stalled && !progress) begin
                    tcnt <= tcnt + 32'd1;
                    if (tcnt >= tmo) begin err <= 1'b1; cause <= 2'd1; end
                end else tcnt <= '0;
            end else tcnt <= '0;
            if (r_sel && r_we && r_addr == 3'd3) tmo <= r_wdata;
            if (r_sel && r_we && r_addr == 3'd1 && r_wdata[0]) rec <= 1'b1;
            if (rec && !lrst && trk_empty && t_st == T_IDLE && r_st == R_IDLE) begin lrst <= 1'b1; rcnt <= '0; end
            if (lrst) begin                                // >= 32 core cycles and >= 16 lk_clk cycles
                rcnt <= rcnt + 32'd1;
                if (rcnt >= 32'd31 && ld2) begin lrst <= 1'b0; rec <= 1'b0; err <= 1'b0; cause <= '0; seq <= '0; rfail <= 1'b0; end
                else if (rcnt >= tmo) begin lrst <= 1'b0; rec <= 1'b0; err <= 1'b1; rfail <= 1'b1; end  // no link clock
            end
        end
    always_comb begin
        case (r_addr)
            3'd0: r_rdata = 32'h565A4C4B;
            3'd2: r_rdata = {23'd0, rfail, 3'(tw - tr), rec || lrst, cause, err, !err && !rec && !lrst};
            3'd3: r_rdata = tmo;
            3'd4: r_rdata = n_req;
            3'd5: r_rdata = n_slv;
            3'd6: r_rdata = n_crc;
            default: r_rdata = 32'd0;
        endcase
    end
    assign irq = err;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
