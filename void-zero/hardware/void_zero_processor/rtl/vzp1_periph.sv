// VZP-1 — small peripherals, written for this project: UART, timer + watchdog, reset controller.
// Bus slaves use the SoC's one-request protocol (req one cycle, ack / rdata / err the next cycle).

// ---------------------------------------------------------------------------------------------------------------
// UART, 8 data bits, no parity, 1 stop bit; bit time = DIV + 1 clock cycles (DIV >= 3); RX samples mid-bit after a
// two-flop synchroniser; one transmit holding register and one receive register (software polls or takes interrupts).
//   0x00 DATA  W: send a byte (ignored while TX busy)  R: received byte, clears rx_valid
//   0x04 STATUS RO [0] tx_busy [1] rx_valid [2] rx_overrun (sticky, W1C at 0x04) [3] frame error (sticky, W1C)
//   0x08 DIV RW (default 867: 115200 baud at 100 MHz)   0x0C IRQ_EN RW [0] rx_valid [1] tx idle
module vzp1_uart (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        req,
    input  logic [11:0] addr,
    input  logic        we,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [31:0] wdata,                // [15:0] used
    /* verilator lint_on UNUSEDSIGNAL */
    output logic        ack,
    output logic [31:0] rdata,
    output logic        err,
    output logic        irq,
    output logic        txd,
    input  logic        rxd
);
    logic [15:0] div, tcnt, rcnt;
    logic [3:0]  tbit, rbit;
    logic [9:0]  tsh;
    logic [7:0]  rsh, rbuf;
    logic        tbusy, rvalid, rovr, rfe, ract, r1, r2;
    logic [1:0]  ien;
    assign irq = (ien[0] && rvalid) || (ien[1] && !tbusy);
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            div <= 16'd867; tcnt <= '0; tbit <= '0; tsh <= '1; tbusy <= 1'b0; txd <= 1'b1;
            rcnt <= '0; rbit <= '0; rsh <= '0; rbuf <= '0; rvalid <= 1'b0; rovr <= 1'b0; rfe <= 1'b0; ract <= 1'b0;
            r1 <= 1'b1; r2 <= 1'b1; ien <= '0; ack <= 1'b0; rdata <= '0; err <= 1'b0;
        end else begin
            r1 <= rxd; r2 <= r1;
            // transmitter
            if (tbusy) begin
                if (tcnt == div) begin
                    tcnt <= '0; txd <= tsh[0]; tsh <= {1'b1, tsh[9:1]};
                    if (tbit == 4'd10) begin tbusy <= 1'b0; txd <= 1'b1; end else tbit <= tbit + 4'd1;
                end else tcnt <= tcnt + 16'd1;
            end
            // receiver: start bit = falling edge; sample in the middle of each bit
            if (!ract) begin
                if (!r2) begin ract <= 1'b1; rcnt <= {1'b0, div[15:1]}; rbit <= '0; end
            end else if (rcnt == 16'd0) begin
                rcnt <= div;
                if (rbit == 4'd0) begin if (r2) ract <= 1'b0; end          // glitch: not a start bit
                else if (rbit <= 4'd8) rsh <= {r2, rsh[7:1]};
                else begin                                                 // stop bit
                    ract <= 1'b0;
                    if (!r2) rfe <= 1'b1;
                    else begin if (rvalid) rovr <= 1'b1; rbuf <= rsh; rvalid <= 1'b1; end
                end
                rbit <= rbit + 4'd1;
            end else rcnt <= rcnt - 16'd1;
            ack <= req; err <= 1'b0; rdata <= '0;
            if (req) case (addr)
                12'h000: if (we) begin
                    if (!tbusy) begin tbusy <= 1'b1; tsh <= {1'b1, wdata[7:0], 1'b0}; tbit <= '0; tcnt <= div; end
                end else begin rdata <= {24'd0, rbuf}; rvalid <= 1'b0; end
                12'h004: if (we) begin if (wdata[2]) rovr <= 1'b0; if (wdata[3]) rfe <= 1'b0; end
                         else rdata <= {28'd0, rfe, rovr, rvalid, tbusy};
                12'h008: if (we) div <= (wdata[15:0] < 16'd3) ? 16'd3 : wdata[15:0]; else rdata <= {16'd0, div};
                12'h00C: if (we) ien <= wdata[1:0]; else rdata <= {30'd0, ien};
                default: err <= 1'b1;
            endcase
        end
endmodule

// ---------------------------------------------------------------------------------------------------------------
// Timer + watchdog + reset-cause / software-reset registers.
//   0x00 TIME_LO RO  0x04 TIME_HI RO (64-bit cycle counter; reading TIME_LO latches TIME_HI)
//   0x08 CMP_LO RW   0x0C CMP_HI RW  (irq while TIME >= CMP and CTRL[0]; reset value all ones)
//   0x10 CTRL RW [0] timer irq enable
//   0x14 WDT_LOAD RW (reload value, cycles)   0x18 WDT_KICK W: 0x5A5A_A5A5 reloads   0x1C WDT_COUNT RO
//   0x20 WDT_CTRL RW [0] enable - once enabled it can only be switched off by a reset
//   0x24 RST_CAUSE RO (from the reset controller) [0] power-on [1] watchdog [2] debug [3] software - W: any value clears
//   0x28 SW_RESET W: 0x5A5A_0001 requests a system reset
// On expiry the watchdog requests a system reset (wdt_rst one-cycle pulse) and stops.
module vzp1_timer (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        req,
    input  logic [11:0] addr,
    input  logic        we,
    input  logic [31:0] wdata,
    output logic        ack,
    output logic [31:0] rdata,
    output logic        err,
    output logic        irq,
    output logic        wdt_rst,
    output logic        sw_rst,
    input  logic [3:0]  rst_cause,
    output logic        cause_clr
);
    logic [63:0] t, cmp;
    logic [31:0] hi_l, wload, wcnt;
    logic        ten, wen;
    assign irq = ten && t >= cmp;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            t <= '0; cmp <= '1; hi_l <= '0; wload <= 32'd1_000_000; wcnt <= '0; ten <= 1'b0; wen <= 1'b0;
            wdt_rst <= 1'b0; sw_rst <= 1'b0; cause_clr <= 1'b0; ack <= 1'b0; rdata <= '0; err <= 1'b0;
        end else begin
            t <= t + 64'd1;
            wdt_rst <= 1'b0; sw_rst <= 1'b0; cause_clr <= 1'b0;
            if (wen) begin
                if (wcnt == 32'd0) begin wdt_rst <= 1'b1; wen <= 1'b0; end
                else wcnt <= wcnt - 32'd1;
            end
            ack <= req; err <= 1'b0; rdata <= '0;
            if (req) case (addr)
                12'h000: if (we) err <= 1'b1; else begin rdata <= t[31:0]; hi_l <= t[63:32]; end
                12'h004: if (we) err <= 1'b1; else rdata <= hi_l;
                12'h008: if (we) cmp[31:0] <= wdata; else rdata <= cmp[31:0];
                12'h00C: if (we) cmp[63:32] <= wdata; else rdata <= cmp[63:32];
                12'h010: if (we) ten <= wdata[0]; else rdata <= {31'd0, ten};
                12'h014: if (we) wload <= wdata; else rdata <= wload;
                12'h018: if (we) begin if (wdata == 32'h5A5A_A5A5) wcnt <= wload; end else err <= 1'b1;
                12'h01C: if (we) err <= 1'b1; else rdata <= wcnt;
                12'h020: if (we) begin if (wdata[0] && !wen) begin wen <= 1'b1; wcnt <= wload; end end
                         else rdata <= {31'd0, wen};
                12'h024: if (we) cause_clr <= 1'b1; else rdata <= {28'd0, rst_cause};
                12'h028: if (we) begin if (wdata == 32'h5A5A_0001) sw_rst <= 1'b1; end else err <= 1'b1;
                default: err <= 1'b1;
            endcase
        end
endmodule

// ---------------------------------------------------------------------------------------------------------------
// Reset controller. por_n (pin, asynchronous) resets everything. A system reset (watchdog, debug, software) resets
// everything EXCEPT this controller's cause register and the JTAG debug module, so a debugger keeps its session and
// software can read why it restarted. Every reset is asserted asynchronously and released synchronously, held for 16
// cycles. rst_cause: sticky bits [0] power-on [1] watchdog [2] debug [3] software, cleared by cause_clr.
module vzp1_rstctl (
    input  logic       clk,
    input  logic       por_n,
    input  logic       wdt_req,
    input  logic       dbg_req,
    input  logic       sw_req,
    input  logic       cause_clr,
    output logic       por_rst_n,     // power-on reset only (debug module, this controller)
    output logic       sys_rst_n,     // power-on or system reset (everything else)
    output logic [3:0] rst_cause
);
    logic p1, any;
    logic [4:0] hold;
    always_ff @(posedge clk or negedge por_n)
        if (!por_n) begin p1 <= 1'b0; por_rst_n <= 1'b0; end else begin p1 <= 1'b1; por_rst_n <= p1; end
    assign any = wdt_req || dbg_req || sw_req;
    always_ff @(posedge clk or negedge por_rst_n)
        if (!por_rst_n) begin hold <= 5'd16; sys_rst_n <= 1'b0; rst_cause <= 4'b0001; end
        else begin
            if (any) begin hold <= 5'd16; sys_rst_n <= 1'b0; end
            else if (hold != 5'd0) hold <= hold - 5'd1;
            else sys_rst_n <= 1'b1;
            if (cause_clr) rst_cause <= 4'd0;
            if (wdt_req) rst_cause[1] <= 1'b1;
            if (dbg_req) rst_cause[2] <= 1'b1;
            if (sw_req)  rst_cause[3] <= 1'b1;
        end
endmodule
