// VOID ZERO PROCESSOR - BEHAVIOURAL models of the IHP SG13G2 single-port SRAM macros RM_IHPSG13_1P_<D>x64_c2_bm_bist,
// written for this project from the PUBLISHED pin list and liberty "when" conditions (IHP-Open-PDK, Apache-2.0, via
// OpenROAD-flow-scripts platforms/ihp-sg13g2). This is NOT the vendor's simulation model and contains no vendor code.
// Pins: A_MEN memory enable, A_WEN write, A_REN read (active high, liberty when-conditions); A_BM bit mask (1 = write
// the bit; polarity assumed, to be checked against the vendor model); synchronous, read latency 1 cycle.
// Conservative on purpose: A_DOUT is NOT held. In every cycle without a read (idle, or a write) it is loaded with
// junk (an LFSR in simulation, a free value in formal), so a design that relies on output hold or on read-during-write
// fails its tests. BIST port: A_BIST_EN = 1 selects the A_BIST_* pins instead of the functional pins (a multiplexer in
// front of the array). This was checked against the published IHP behavioural model (IHP-Open-PDK
// libs.ref/sg13g2_sram/verilog, Apache-2.0; read, not copied). That model also switches the clock to A_BIST_CLK; this
// project always drives A_BIST_CLK = A_CLK, so the model below clocks on A_CLK only, and a simulation check enforces it.
// Fault injection (simulation only, for the MBIST tests): a testbench may set stuck_mask / stuck_val / stuck_addr by a
// hierarchical assignment; the bits in stuck_mask of word stuck_addr then read as stuck_val (stuck-at faults).
// Synthesis: these modules are replaced by blackboxes (hardware/void_zero_processor/tools/synth_ihp.sh), never synthesised.
`ifndef SYNTHESIS
module vz_ihp_sram_model #(parameter int D = 256, parameter int AW = 8) (
    input  logic          A_CLK, A_MEN, A_WEN, A_REN, A_DLY,
    input  logic [AW-1:0] A_ADDR,
    input  logic [63:0]   A_DIN, A_BM,
    output logic [63:0]   A_DOUT,
    input  logic          A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input  logic [AW-1:0] A_BIST_ADDR,
    input  logic [63:0]   A_BIST_DIN, A_BIST_BM
);
    logic [63:0] mem [D];
`ifdef FORMAL
    (* anyseq *) logic [63:0] junk;
`else
    logic [63:0] junk = 64'h9E3779B97F4A7C15;
    always_ff @(posedge A_CLK) junk <= {junk[62:0], junk[63] ^ junk[62] ^ junk[60] ^ junk[59]};
`endif
    logic          men, wen, ren;
    logic [AW-1:0] ad;
    logic [63:0]   di, bm, rv;
    assign men = A_BIST_EN ? A_BIST_MEN  : A_MEN;
    assign wen = A_BIST_EN ? A_BIST_WEN  : A_WEN;
    assign ren = A_BIST_EN ? A_BIST_REN  : A_REN;
    assign ad  = A_BIST_EN ? A_BIST_ADDR : A_ADDR;
    assign di  = A_BIST_EN ? A_BIST_DIN  : A_DIN;
    assign bm  = A_BIST_EN ? A_BIST_BM   : A_BM;
    logic [63:0]   stuck_mask = '0, stuck_val = '0;
    logic [AW-1:0] stuck_addr = '0;
    assign rv = (ad == stuck_addr) ? ((mem[ad] & ~stuck_mask) | (stuck_val & stuck_mask)) : mem[ad];
    always_ff @(posedge A_CLK) begin
        if (men && wen) begin
            mem[ad] <= (mem[ad] & ~bm) | (di & bm);
            A_DOUT <= junk;
        end else if (men && ren) A_DOUT <= rv;
        else A_DOUT <= junk;
    end
`ifndef FORMAL
    always @(posedge A_CLK) if (A_BIST_EN && A_BIST_CLK !== A_CLK) $fatal(1, "vz_ihp_sram_model: A_BIST_CLK must be A_CLK");
`endif
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    assign unused = A_DLY ^ A_BIST_CLK;
    /* verilator lint_on UNUSEDSIGNAL */
endmodule

module RM_IHPSG13_1P_64x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input logic [5:0] A_ADDR, input logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT, input logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input logic [5:0] A_BIST_ADDR, input logic [63:0] A_BIST_DIN, A_BIST_BM);
    vz_ihp_sram_model #(.D(64), .AW(6)) m(.*);
endmodule

module RM_IHPSG13_1P_256x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input logic [7:0] A_ADDR, input logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT, input logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input logic [7:0] A_BIST_ADDR, input logic [63:0] A_BIST_DIN, A_BIST_BM);
    vz_ihp_sram_model #(.D(256), .AW(8)) m(.*);
endmodule

module RM_IHPSG13_1P_512x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input logic [8:0] A_ADDR, input logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT, input logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input logic [8:0] A_BIST_ADDR, input logic [63:0] A_BIST_DIN, A_BIST_BM);
    vz_ihp_sram_model #(.D(512), .AW(9)) m(.*);
endmodule

module RM_IHPSG13_1P_1024x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input logic [9:0] A_ADDR, input logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT, input logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input logic [9:0] A_BIST_ADDR, input logic [63:0] A_BIST_DIN, A_BIST_BM);
    vz_ihp_sram_model #(.D(1024), .AW(10)) m(.*);
endmodule

module RM_IHPSG13_1P_2048x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input logic [10:0] A_ADDR, input logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT, input logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input logic [10:0] A_BIST_ADDR, input logic [63:0] A_BIST_DIN, A_BIST_BM);
    vz_ihp_sram_model #(.D(2048), .AW(11)) m(.*);
endmodule
`endif
