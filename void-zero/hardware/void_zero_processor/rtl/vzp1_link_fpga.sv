// VZP-1 — FPGA companion side of the memory link (rtl/vzp1_link.sv is the chip side; protocol in
// hardware/void_zero_processor/VZP1_LINK_PROTOCOL.md). Single clock: lk_clk, which this side generates and drives to
// the chip. Synthesizable; on the FPGA board the m_* word port goes to block RAM or to a DDR controller (any latency,
// m_ready back-pressure). Simulation uses the same module with a test memory.
//
// Request handling: the complete request is received; writes are applied word by word while they arrive (no buffer),
// so a write whose CRC turns out bad has already changed memory: it is answered with an error response (status 1)
// and the chip reports SLVERR to the master (documented limitation). Address range / alignment is checked from the
// header, before anything is written (status 2: nothing written, no data returned). Unknown command: status 3.
// Responses go out in request order, one at a time.
// Test-only inputs (tie to 0 on the board): t_crc_flip (corrupt the CRC of every response), t_mute (stop answering),
// t_seq_flip (answer with a wrong sequence number).
/* verilator lint_off UNUSEDSIGNAL */
module vzp1_link_fpga #(
    parameter int MAW = 20                    // word-address width of the memory behind the endpoint (4 MiB at 20)
) (
    input  logic        lk_clk,
    input  logic        lk_rst,               // from the chip (lk_rst_o), asynchronous, active high
    input  logic        rst,                  // FPGA-local reset, active high
    // pins (FPGA view): chip -> FPGA requests, FPGA -> chip responses
    input  logic [7:0]  lk_tx_d,
    input  logic        lk_tx_v,
    output logic        lk_tx_rdy,
    output logic [7:0]  lk_rx_d,
    output logic        lk_rx_v,
    input  logic        lk_rx_rdy,
    // memory word port: a request moves when m_en && m_ready; read data m_rdata valid with m_rvalid (any latency,
    // in order)
    output logic        m_en,
    output logic        m_we,
    output logic [MAW-1:0] m_addr,
    output logic [31:0] m_wdata,
    input  logic        m_ready,
    input  logic [31:0] m_rdata,
    input  logic        m_rvalid,
    // test hooks
    input  logic        t_crc_flip,
    input  logic        t_mute,
    input  logic        t_seq_flip,
    output logic [31:0] n_req,
    output logic [31:0] n_err
);
    function automatic logic [7:0] crc8(input logic [7:0] c, input logic [7:0] b);
        logic [7:0] x;
        x = c ^ b;
        for (int i = 0; i < 8; i++) x = x[7] ? ((x << 1) ^ 8'h07) : (x << 1);
        crc8 = x;
    endfunction
    logic arst_n, rs1;                                // reset synchroniser (assert async, release on lk_clk)
    always_ff @(posedge lk_clk or posedge lk_rst or posedge rst)
        if (lk_rst || rst) begin rs1 <= 1'b0; arst_n <= 1'b0; end else begin rs1 <= 1'b1; arst_n <= rs1; end

    // input pins -> 16-byte FIFO (ready keeps a >= 4-byte skid margin)
    logic       iv_q, rdy_q;
    logic [7:0] id_q;
    logic [7:0] ib [16];
    logic [4:0] iw, ir;
    logic       i_pop, i_empty;
    logic [7:0] i_q;
    assign i_empty = (iw == ir);
    assign i_q = ib[ir[3:0]];
    always_ff @(posedge lk_clk or negedge arst_n)
        if (!arst_n) begin iv_q <= 1'b0; id_q <= '0; rdy_q <= 1'b0; iw <= '0; ir <= '0; lk_tx_rdy <= 1'b0; end
        else begin
            iv_q <= lk_tx_v; id_q <= lk_tx_d; rdy_q <= lk_rx_rdy;
            if (iv_q && (iw - ir) != 5'd16) begin ib[iw[3:0]] <= id_q; iw <= iw + 5'd1; end
            if (i_pop) ir <= ir + 5'd1;
            lk_tx_rdy <= (5'd16 - (iw - ir)) >= 5'd7;
        end

    // request parser + responder
    typedef enum logic [3:0] {Q_B0, Q_HDR, Q_WD, Q_CRC, A_B0, A_B1, A_RD, A_RW, A_RB, A_CRC, A_WAIT} st_t;
    st_t         st;
    logic [3:0]  cmd, sq;
    logic [2:0]  bi;
    logic [15:0] nwm1, wc;
    logic [31:0] addr, w;
    logic [7:0]  crc, status;
    logic [1:0]  wb;
    logic        rng_ok, wpend;
    logic [31:0] rd;
    logic [2:0]  rbi;
    logic        snd;
    logic [7:0]  ob;
    assign rng_ok = addr[1:0] == 2'b00 && ({3'd0, addr[31:2]} + 33'(nwm1) + 33'd1 <= (33'd1 << MAW));
    assign i_pop = !i_empty && (st == Q_B0 || st == Q_HDR || st == Q_CRC || (st == Q_WD && !wpend));
    // output byte selection and send condition
    always_comb begin
        ob = 8'h00; snd = 1'b0;
        case (st)
            A_B0: begin ob = {status != 0 ? 4'hE : (cmd == 4'h2 ? 4'h9 : 4'h8), t_seq_flip ? ~sq : sq}; snd = 1'b1; end
            A_B1: begin ob = status; snd = 1'b1; end
            A_RB: begin ob = rd[8*rbi[1:0] +: 8]; snd = 1'b1; end
            A_CRC: begin ob = t_crc_flip ? ~crc : crc; snd = 1'b1; end
            default: ;
        endcase
        if (!rdy_q || t_mute) snd = 1'b0;
    end
    assign m_en    = (st == Q_WD && wpend && rng_ok) || st == A_RD;
    assign m_we    = st == Q_WD;
    assign m_addr  = MAW'(addr[31:2] + 30'(wc));
    assign m_wdata = w;
    always_ff @(posedge lk_clk or negedge arst_n)
        if (!arst_n) begin
            st <= Q_B0; cmd <= '0; sq <= '0; bi <= '0; nwm1 <= '0; wc <= '0; addr <= '0; w <= '0; crc <= '0;
            status <= '0; wb <= '0; wpend <= 1'b0; rd <= '0; rbi <= '0; lk_rx_v <= 1'b0; lk_rx_d <= '0;
            n_req <= '0; n_err <= '0;
        end else begin
            lk_rx_v <= snd;
            if (snd) lk_rx_d <= ob;
            case (st)
                Q_B0: if (i_pop) begin
                    cmd <= i_q[7:4]; sq <= i_q[3:0]; crc <= crc8(8'h00, i_q); bi <= 3'd1; wc <= '0; wb <= '0; st <= Q_HDR;
                end
                Q_HDR: if (i_pop) begin
                    crc <= crc8(crc, i_q);
                    case (bi)
                        3'd1: nwm1[7:0] <= i_q;
                        3'd2: nwm1[15:8] <= i_q;
                        3'd3: addr[7:0] <= i_q;
                        3'd4: addr[15:8] <= i_q;
                        3'd5: addr[23:16] <= i_q;
                        default: addr[31:24] <= i_q;
                    endcase
                    bi <= bi + 3'd1;
                    if (bi == 3'd6) st <= (cmd == 4'h2) ? Q_WD : Q_CRC;
                end
                Q_WD: begin
                    if (wpend) begin
                        if (!rng_ok || m_ready) begin           // out of range: data consumed, not written
                            wpend <= 1'b0;
                            if (wc == nwm1) st <= Q_CRC; else wc <= wc + 16'd1;
                        end
                    end else if (i_pop) begin
                        crc <= crc8(crc, i_q);
                        w[8*wb +: 8] <= i_q;
                        wb <= wb + 2'd1;
                        if (wb == 2'd3) wpend <= 1'b1;
                    end
                end
                Q_CRC: if (i_pop) begin
                    n_req <= n_req + 32'd1;
                    if (cmd != 4'h1 && cmd != 4'h2) status <= 8'd3;
                    else if (crc != i_q) status <= 8'd1;
                    else if (!rng_ok) status <= 8'd2;
                    else status <= 8'd0;
                    wc <= '0;
                    st <= A_B0;
                end
                A_B0: if (snd) begin
                    crc <= crc8(8'h00, ob);
                    if (status != 0) n_err <= n_err + 32'd1;
                    st <= A_B1;
                end
                A_B1: if (snd) begin
                    crc <= crc8(crc, ob);
                    st <= (status == 0 && cmd == 4'h1) ? A_RD : A_CRC;
                end
                A_RD: if (m_ready) st <= A_RW;                // read request issued
                A_RW: if (m_rvalid) begin rd <= m_rdata; rbi <= '0; st <= A_RB; end
                A_RB: if (snd) begin
                    crc <= crc8(crc, ob);
                    rbi <= rbi + 3'd1;
                    if (rbi == 3'd3) begin
                        if (wc == nwm1) st <= A_CRC; else begin wc <= wc + 16'd1; st <= A_RD; end
                    end
                end
                A_CRC: if (snd) st <= Q_B0;
                default: st <= Q_B0;
            endcase
        end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
