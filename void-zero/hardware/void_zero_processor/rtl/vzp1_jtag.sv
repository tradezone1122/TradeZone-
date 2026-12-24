// VZP-1 — JTAG test access port (IEEE 1149.1 TAP state machine, written for this project) + debug transport +
// debug module. Pins: TCK, TMS, TDI, TRST_N (optional, asynchronous; tie high with a pull-up if unused), TDO (+ output
// enable, high only in Shift-IR / Shift-DR). No boundary scan (no EXTEST / SAMPLE: documented gap, see
// VZP1_SILICON_READINESS_CHECKLIST.md). Not the RISC-V External Debug Specification: a small project-specific debug
// module (halt by bus hold, CPU reset, system reset, system-bus access, MBIST control); an OpenOCD-style driver for it
// is described in VZP1_FPGA_VALIDATION_GUIDE.md.
//
// Instruction register 5 bits, Capture-IR loads 5'b00001. Instructions:
//   0x01 IDCODE (32-bit DR, also selected by Test-Logic-Reset)     0x1F BYPASS (1 bit; also every unlisted code)
//   0x10 DBG (40-bit DR, shifted LSB first):
//        shift in : [1:0] op (0 nop, 1 read, 2 write, 3 clear error) | [7:2] register | [39:8] write data
//        capture  : [0] busy (previous op still running in the core clock domain) | [1] error (sticky: bus error,
//                   unknown register, or an op issued while busy - cleared by op 3) | [7:2] register of the last op |
//                   [39:8] result of the last read
//        The op starts at Update-DR. Poll with nop until busy = 0, then the captured data is the result.
// Debug registers (core clock domain; reset by the power-on reset only, so they survive system / CPU resets):
//   0x00 ID RO 0x565A4447 ("VZDG")
//   0x01 CTRL RW [0] halt: hold the CPU's bus requests (the CPU stops at its next fetch / load / store)
//                [1] cpu_reset: hold the CPU in reset   [2] SBADDR auto-increment by 4 after each SBDATA access
//                write [8] = 1: one system-reset request (pulse to the reset controller; reset cause "debug")
//   0x02 STATUS RO [0] halted (input from the SoC: halt active and the CPU is waiting) [15:8] reset cause (input)
//   0x03 SBADDR RW   0x04 SBDATA: read op = system-bus read at SBADDR, write op = system-bus write (32-bit)
//   0x05 MBIST_CTRL RW (to the MBIST controller; mb_we pulses on write)   0x06 MBIST_STATUS RO
// Clock domains: TCK (TAP, shift registers) and clk (debug module). Request / acknowledge toggles through two-flop
// synchronisers in each direction; the command and result words are held stable while a toggle is in flight. TCK
// must toggle for the acknowledge to arrive (a debugger polls, so it does).
module vzp1_jtag #(
    parameter logic [31:0] IDCODE = 32'h15A0_1001     // [31:28] version 1, [27:12] part 0x5A01, [11:1] manufacturer
                                                      // 0 (no JEDEC ID assigned yet: placeholder), [0] = 1
) (
    input  logic        tck,
    input  logic        tms,
    input  logic        tdi,
    input  logic        trst_n,
    output logic        tdo,
    output logic        tdo_oe,
    // core clock domain
    input  logic        clk,
    input  logic        rst_n,                 // power-on reset (synchronised), not the system / watchdog reset
    output logic        halt,
    output logic        cpu_rst,
    output logic        sys_rst_req,           // one-cycle pulse
    input  logic        halted,
    input  logic [7:0]  rst_cause,
    output logic        b_req,                 // system-bus master: held until b_ack
    output logic        b_we,
    output logic [31:0] b_addr,
    output logic [31:0] b_wdata,
    input  logic        b_ack,
    input  logic [31:0] b_rdata,
    input  logic        b_err,
    output logic [31:0] mb_ctrl,
    output logic        mb_we,
    input  logic [31:0] mb_status
);
    // ------------------------------------------------------------------ TAP state machine (TCK)
    typedef enum logic [3:0] {
        TLR = 4'hF, RTI = 4'hC, SDS = 4'h7, CDR = 4'h6, SDR = 4'h2, E1D = 4'h1, PDR = 4'h3, E2D = 4'h0, UDR = 4'h5,
        SIS = 4'h4, CIR = 4'hE, SIR = 4'hA, E1I = 4'h9, PIR = 4'hB, E2I = 4'h8, UIR = 4'hD
    } tap_t;
    tap_t st, nx;
    always_comb begin
        case (st)
            TLR: nx = tms ? TLR : RTI;
            RTI: nx = tms ? SDS : RTI;
            SDS: nx = tms ? SIS : CDR;
            CDR: nx = tms ? E1D : SDR;
            SDR: nx = tms ? E1D : SDR;
            E1D: nx = tms ? UDR : PDR;
            PDR: nx = tms ? E2D : PDR;
            E2D: nx = tms ? UDR : SDR;
            UDR: nx = tms ? SDS : RTI;
            SIS: nx = tms ? TLR : CIR;
            CIR: nx = tms ? E1I : SIR;
            SIR: nx = tms ? E1I : SIR;
            E1I: nx = tms ? UIR : PIR;
            PIR: nx = tms ? E2I : PIR;
            E2I: nx = tms ? UIR : SIR;
            default: nx = tms ? SDS : RTI;       // UIR
        endcase
    end
    always_ff @(posedge tck or negedge trst_n) if (!trst_n) st <= TLR; else st <= nx;

    localparam logic [4:0] I_IDCODE = 5'h01, I_DBG = 5'h10;        // BYPASS = 5'h1F and every other code
    logic [4:0]  ir, ir_sr;
    logic [39:0] dr;
    logic        sel_id, sel_dbg;
    assign sel_id  = ir == I_IDCODE;
    assign sel_dbg = ir == I_DBG;

    // debug transport, TCK side
    logic        req_t, ack_s1, ack_s2, busy_t, err_t;
    logic [1:0]  c_op;
    logic [5:0]  c_reg;
    logic [31:0] c_data;
    logic [31:0] r_data;                        // result (core domain, stable while not busy)
    logic        r_err;                         // core-domain error of the last op (stable while not busy)
    assign busy_t = req_t != ack_s2;
    always_ff @(posedge tck or negedge trst_n)
        if (!trst_n) begin
            ir <= I_IDCODE; ir_sr <= '0; dr <= '0; req_t <= 1'b0; ack_s1 <= 1'b0; ack_s2 <= 1'b0; err_t <= 1'b0;
            c_op <= '0; c_reg <= '0; c_data <= '0;
        end else begin
            ack_s1 <= ack_t; ack_s2 <= ack_s1;
            if (nx == TLR) ir <= I_IDCODE;           // IDCODE from the moment the TAP is in Test-Logic-Reset
            case (st)
                CIR: ir_sr <= 5'b00001;
                SIR: ir_sr <= {tdi, ir_sr[4:1]};
                UIR: ir <= ir_sr;
                CDR: begin
                    if (sel_id) dr <= {8'd0, IDCODE};
                    else if (sel_dbg) dr <= {r_data, c_reg, err_t || (!busy_t && r_err), busy_t};
                    else dr <= '0;
                end
                SDR: begin
                    if (sel_dbg) dr <= {tdi, dr[39:1]};
                    else if (sel_id) dr <= {8'd0, tdi, dr[31:1]};
                    else dr <= {39'd0, tdi};             // BYPASS: one stage
                end
                UDR: if (sel_dbg) begin
                    if (dr[1:0] == 2'd3) err_t <= 1'b0;
                    else if (dr[1:0] != 2'd0) begin
                        if (busy_t) err_t <= 1'b1;
                        else begin
                            if (r_err) err_t <= 1'b1;   // keep the previous op's error sticky
                            c_op <= dr[1:0]; c_reg <= dr[7:2]; c_data <= dr[39:8]; req_t <= ~req_t;
                        end
                    end
                end
                default: ;
            endcase
        end
    // TDO on the falling edge
    always_ff @(negedge tck or negedge trst_n)
        if (!trst_n) begin tdo <= 1'b0; tdo_oe <= 1'b0; end
        else begin
            tdo_oe <= (st == SIR) || (st == SDR);
            tdo <= (st == SIR) ? ir_sr[0] : dr[0];
        end

    // ------------------------------------------------------------------ debug module (clk)
    logic        rq1, rq2, rq_seen, ack_t, run, sbinc;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            rq1 <= 1'b0; rq2 <= 1'b0; rq_seen <= 1'b0; ack_t <= 1'b0; run <= 1'b0; r_data <= '0; r_err <= 1'b0;
            halt <= 1'b0; cpu_rst <= 1'b0; sbinc <= 1'b0; sys_rst_req <= 1'b0; b_req <= 1'b0; b_we <= 1'b0;
            b_addr <= '0; b_wdata <= '0; mb_ctrl <= '0; mb_we <= 1'b0;
        end else begin
            rq1 <= req_t; rq2 <= rq1;
            sys_rst_req <= 1'b0; mb_we <= 1'b0;
            if (!run && rq2 != rq_seen) begin            // new command (stable: TCK side waits for the ack)
                rq_seen <= rq2;
                r_err <= 1'b0;
                case (c_reg)
                    6'h00: begin if (c_op == 2'd1) r_data <= 32'h565A4447; else r_err <= 1'b1; ack_t <= ~ack_t; end
                    6'h01: begin
                        if (c_op == 2'd2) begin
                            halt <= c_data[0]; cpu_rst <= c_data[1]; sbinc <= c_data[2]; sys_rst_req <= c_data[8];
                        end
                        r_data <= {29'd0, sbinc, cpu_rst, halt};
                        ack_t <= ~ack_t;
                    end
                    6'h02: begin
                        if (c_op == 2'd1) r_data <= {16'd0, rst_cause, 7'd0, halted}; else r_err <= 1'b1;
                        ack_t <= ~ack_t;
                    end
                    6'h03: begin if (c_op == 2'd2) b_addr <= c_data; r_data <= c_op == 2'd2 ? c_data : b_addr; ack_t <= ~ack_t; end
                    6'h04: begin b_req <= 1'b1; b_we <= c_op == 2'd2; b_wdata <= c_data; run <= 1'b1; end
                    6'h05: begin
                        if (c_op == 2'd2) begin mb_ctrl <= c_data; mb_we <= 1'b1; end
                        r_data <= c_op == 2'd2 ? c_data : mb_ctrl;
                        ack_t <= ~ack_t;
                    end
                    6'h06: begin if (c_op == 2'd1) r_data <= mb_status; else r_err <= 1'b1; ack_t <= ~ack_t; end
                    default: begin r_err <= 1'b1; ack_t <= ~ack_t; end
                endcase
            end
            if (run && b_ack) begin
                b_req <= 1'b0; run <= 1'b0;
                if (!b_we) r_data <= b_rdata;
                r_err <= b_err;
                if (sbinc) b_addr <= b_addr + 32'd4;
                ack_t <= ~ack_t;
            end
        end
`ifdef FORMAL
    // TAP properties (formal/fv_vzp1_jtag.sh). The proof abstracts both clocks to one solver step (every flop updates
    // each step), which is exact for the TCK-domain state used here (st, ir, ir_sr).
    logic [2:0] f_ones = 3'd0;                      // consecutive TMS = 1 TCK edges, saturating at 5
    logic       f_cir = 1'b0, f_uir = 1'b0, f_tlr = 1'b0;
    logic [4:0] f_irsr = 5'd0;
    logic       f_tok = 1'b0, f_cok = 1'b0;         // a TAP reset (TRST or 5 x TMS=1) / a core reset has happened
    always_ff @(posedge clk) if (!rst_n) f_cok <= 1'b1;
    always_ff @(posedge tck) begin
        f_ones <= !trst_n ? 3'd5 : tms ? (f_ones == 3'd5 ? 3'd5 : f_ones + 3'd1) : 3'd0;
        f_cir  <= trst_n && st == CIR;
        f_uir  <= trst_n && st == UIR;
        f_tlr  <= !trst_n || st == TLR;
        f_irsr <= ir_sr;
        if (!trst_n || (tms && f_ones == 3'd4) || f_ones == 3'd5) f_tok <= 1'b1;
    end
    always_comb if (trst_n) begin
        if (f_ones == 3'd5) assert (st == TLR);                 // five TMS = 1 reach Test-Logic-Reset from anywhere
        if (f_tok && st == TLR) assert (ir == I_IDCODE);        // IR = IDCODE whenever in Test-Logic-Reset
        if (f_cir && st != TLR) assert (ir_sr == 5'b00001);     // Capture-IR loads 00001
        if (f_uir && !f_tlr && st != TLR) assert (ir == f_irsr); // Update-IR takes the shifted value
    end
    always_comb if (rst_n && f_cok) begin
        if (b_req) assert (run);                                // the bus is only requested for an SBDATA op
        if (!run) assert (!b_req);
    end
`endif
endmodule
