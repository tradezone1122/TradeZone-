// VOID ZERO PROCESSOR — small SoC blocks (written for this project): reset synchroniser, clock gate model, interrupt
// controller, system / power / thermal controller, AXI4-Lite master. HDL simulation only; no frequency claim.

// Asynchronous assert, synchronous de-assert (two flip-flops).
module vz_rst_sync (
    input  logic clk,
    input  logic arst_n,
    output logic rst_n
);
    logic r1;
    always_ff @(posedge clk or negedge arst_n)
        if (!arst_n) begin r1 <= 1'b0; rst_n <= 1'b0; end
        else begin r1 <= 1'b1; rst_n <= r1; end
endmodule

// Clock gate. Behavioural model of a latch-based integrated clock gating cell: the enable is captured while clk is low,
// so the gated clock never glitches. In silicon this is the standard-cell library's ICG cell (a PDK item, not done).
module vz_clk_gate (
    input  logic clk,
    input  logic en,
    input  logic test_en,
    output logic gclk
);
    logic en_l;
    always_latch if (!clk) en_l = en | test_en;
    assign gclk = clk & en_l;
endmodule

// Interrupt controller: NSRC sources -> one machine external interrupt. Level sources are seen as they are; sources
// with their bit set in EDGE are latched on a rising edge and cleared by writing 1 (W1C).
//   0x00 PENDING RO   0x04 ENABLE RW   0x08 LATCHED R/W1C   0x0C ID RO 32'h565A_4943 ("VZIC")
module vz_irq_ctrl #(
    parameter int NSRC = 8,
    parameter logic [NSRC-1:0] EDGE = '0
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic [NSRC-1:0] src,
    input  logic            req,
    input  logic [11:0]     addr,
    input  logic            we,
    input  logic [31:0]     wdata,
    output logic            ack,
    output logic [31:0]     rdata,
    output logic            err,
    output logic            irq
);
    logic [NSRC-1:0] en, lat, prev;
    wire  [NSRC-1:0] pend = (src & ~EDGE) | lat;
    assign irq = |(pend & en);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin en <= '0; lat <= '0; prev <= '0; ack <= 1'b0; rdata <= 32'd0; err <= 1'b0; end
        else begin
            prev <= src;
            lat <= lat | (src & ~prev & EDGE);
            ack <= req; err <= 1'b0; rdata <= 32'd0;
            if (req) case (addr)
                12'h000: if (we) err <= 1'b1; else rdata <= 32'(pend);
                12'h004: if (we) en <= wdata[NSRC-1:0]; else rdata <= 32'(en);
                12'h008: if (we) lat <= (lat | (src & ~prev & EDGE)) & ~wdata[NSRC-1:0]; else rdata <= 32'(lat);
                12'h00C: if (we) err <= 1'b1; else rdata <= 32'h565A_4943;
                default: err <= 1'b1;
            endcase
        end
    end
endmodule

// System controller: cluster clock / reset, thermal monitoring with automatic throttling and a critical trip, voltage
// request to the board regulator. The temperature comes from an on-die sensor (analog hard IP, not in this repository)
// as an integer in degrees C.
//   0x00 ID RO 32'h565A_5359 ("VZSY")
//   0x04 CTRL RW  [0] cluster clock on (0 after reset)  [1] cluster out of reset (0 after reset)  [2] auto throttle (1)
//   0x08 STATUS RO [0] cluster clock enabled now [1] throttling [2] critical trip (sticky until reset) [3] cluster in reset
//   0x0C TEMP RO   0x10 T_WARN RW (85)   0x14 T_CRIT RW (105)   0x18 T_HYST RW (5)
//   0x1C THR_DIV RW (3): while throttling the cluster clock runs 1 cycle in THR_DIV + 1
//   0x20 EVENTS R/W1C [0] entered throttling [1] left throttling [2] critical trip    0x24 EVT_EN RW
//   0x28 VID RW [7:0] voltage request to the regulator (0x50 after reset)
//   0x2C CL_CYCLES RO cluster clock cycles enabled since reset    0x30 RST_CAUSE RO [0] power-on
module vz_sysctl (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [7:0]  temp_c,
    input  logic        req,
    input  logic [11:0] addr,
    input  logic        we,
    input  logic [31:0] wdata,
    output logic        ack,
    output logic [31:0] rdata,
    output logic        err,
    output logic        irq,
    output logic        cl_en,          // cluster clock enable (to the clock gate)
    output logic        cl_rst_req_n,   // cluster reset (0 = held), to a reset synchroniser
    output logic        therm_trip,     // to the board power controller
    output logic [7:0]  vid
);
    logic [2:0] ctrl; logic thr, crit; logic [7:0] t_warn, t_crit, t_hyst, div, cnt; logic [2:0] ev, ev_en;
    logic [31:0] cl_cycles;
    assign cl_en = ctrl[0] && !crit && (!thr || cnt == 8'd0);
    assign cl_rst_req_n = ctrl[1];
    assign therm_trip = crit;
    assign irq = |(ev & ev_en);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctrl <= 3'b100; thr <= 1'b0; crit <= 1'b0; t_warn <= 8'd85; t_crit <= 8'd105; t_hyst <= 8'd5;
            div <= 8'd3; cnt <= 8'd0; ev <= 3'd0; ev_en <= 3'd0; vid <= 8'h50; cl_cycles <= 32'd0;
            ack <= 1'b0; rdata <= 32'd0; err <= 1'b0;
        end else begin
            logic [2:0] nev; nev = 3'd0;
            cnt <= (cnt >= div) ? 8'd0 : cnt + 8'd1;
            if (cl_en) cl_cycles <= cl_cycles + 32'd1;
            if (ctrl[2] && !thr && temp_c >= t_warn) begin thr <= 1'b1; nev[0] = 1'b1; end
            if (thr && (!ctrl[2] || {1'b0, temp_c} + {1'b0, t_hyst} < {1'b0, t_warn})) begin thr <= 1'b0; nev[1] = 1'b1; end
            if (!crit && temp_c >= t_crit) begin crit <= 1'b1; nev[2] = 1'b1; end
            ack <= req; err <= 1'b0; rdata <= 32'd0;
            if (req) case (addr)
                12'h000: if (we) err <= 1'b1; else rdata <= 32'h565A_5359;
                12'h004: if (we) ctrl <= wdata[2:0]; else rdata <= {29'd0, ctrl};
                12'h008: if (we) err <= 1'b1; else rdata <= {28'd0, !ctrl[1], crit, thr, cl_en};
                12'h00C: if (we) err <= 1'b1; else rdata <= {24'd0, temp_c};
                12'h010: if (we) t_warn <= wdata[7:0]; else rdata <= {24'd0, t_warn};
                12'h014: if (we) t_crit <= wdata[7:0]; else rdata <= {24'd0, t_crit};
                12'h018: if (we) t_hyst <= wdata[7:0]; else rdata <= {24'd0, t_hyst};
                12'h01C: if (we) div <= wdata[7:0]; else rdata <= {24'd0, div};
                12'h020: if (!we) rdata <= {29'd0, ev};
                12'h024: if (we) ev_en <= wdata[2:0]; else rdata <= {29'd0, ev_en};
                12'h028: if (we) vid <= wdata[7:0]; else rdata <= {24'd0, vid};
                12'h02C: if (we) err <= 1'b1; else rdata <= cl_cycles;
                12'h030: if (we) err <= 1'b1; else rdata <= 32'd1;
                default: err <= 1'b1;
            endcase
            ev <= (ev | nev) & ~((req && we && addr == 12'h020) ? wdata[2:0] : 3'd0);
        end
    end
endmodule

// Request / acknowledge -> AXI4-Lite master into a slave clocked by a gated copy of clk. Every handshake completes only
// on an edge where the gate enable `en` is 1 (the only edges the slave sees), so the two sides always agree.
module vz_soc_axil_m (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        req,
    input  logic [11:0] addr,
    input  logic        we,
    input  logic [31:0] wdata,
    output logic        ack,
    output logic [31:0] rdata,
    output logic        err,
    output logic [11:0] m_awaddr,
    output logic        m_awvalid,
    input  logic        m_awready,
    output logic [31:0] m_wdata,
    output logic [3:0]  m_wstrb,
    output logic        m_wvalid,
    input  logic        m_wready,
    input  logic [1:0]  m_bresp,
    input  logic        m_bvalid,
    output logic        m_bready,
    output logic [11:0] m_araddr,
    output logic        m_arvalid,
    input  logic        m_arready,
    input  logic [31:0] m_rdata,
    input  logic [1:0]  m_rresp,
    input  logic        m_rvalid,
    output logic        m_rready
);
    assign m_wstrb = 4'hF;
    assign m_araddr = m_awaddr;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_awaddr <= 12'd0; m_awvalid <= 1'b0; m_wdata <= 32'd0; m_wvalid <= 1'b0; m_bready <= 1'b0;
            m_arvalid <= 1'b0; m_rready <= 1'b0; ack <= 1'b0; rdata <= 32'd0; err <= 1'b0;
        end else begin
            ack <= 1'b0; err <= 1'b0;
            if (req) begin
                m_awaddr <= addr;
                if (we) begin m_awvalid <= 1'b1; m_wvalid <= 1'b1; m_wdata <= wdata; m_bready <= 1'b1; end
                else begin m_arvalid <= 1'b1; m_rready <= 1'b1; end
            end
            if (en) begin
                if (m_awvalid && m_awready) m_awvalid <= 1'b0;
                if (m_wvalid && m_wready) m_wvalid <= 1'b0;
                if (m_arvalid && m_arready) m_arvalid <= 1'b0;
                if (m_bready && m_bvalid) begin m_bready <= 1'b0; ack <= 1'b1; err <= m_bresp != 2'b00; end
                if (m_rready && m_rvalid) begin m_rready <= 1'b0; ack <= 1'b1; rdata <= m_rdata; err <= m_rresp != 2'b00; end
            end
        end
    end
endmodule
