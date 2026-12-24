// VOID ZERO PROCESSOR - single-port memory DEPTH x WIDTH built from IHP SG13G2 64-bit SRAM macros
// (RM_IHPSG13_1P_<MD>x64_c2_bm_bist; MD = smallest of 64 / 256 / 512 / 1024 / 2048 that holds DEPTH, else 2048 with
// NB = ceil(DEPTH / 2048) macros stacked in depth; MAXMD caps the macro depth). NC = ceil(WIDTH / 64) macros side by side (unused bits tied 0).
// Interface: we = 1 writes din under the bit mask bm at addr (no read that cycle); else a read of addr when en = 1.
// dout is valid in the cycle after the read and is UNDEFINED after a write or a cycle without a read (macro models
// return junk then). The caller must not depend on output hold or read-during-write (single port).
module vz_sram_1p #(
    parameter int DEPTH = 256,
    parameter int WIDTH = 64,
    parameter int MAXMD = 2048           // largest macro depth used (formal proofs use 64 to force depth stacking)
) (
    input  logic                      clk,
    input  logic                      en,
    input  logic                      we,
    input  logic [$clog2(DEPTH)-1:0]  addr,
    input  logic [WIDTH-1:0]          din,
    input  logic [WIDTH-1:0]          bm,
    output logic [WIDTH-1:0]          dout
);
    localparam int MD0 = DEPTH <= 64 ? 64 : DEPTH <= 256 ? 256 : DEPTH <= 512 ? 512 : DEPTH <= 1024 ? 1024 : 2048;
    localparam int MD  = MD0 < MAXMD ? MD0 : MAXMD;
    localparam int MAW = $clog2(MD);
    localparam int NB  = (DEPTH + MD - 1) / MD;          // macros in depth
    localparam int NC  = (WIDTH + 63) / 64;              // macros in width
    localparam int SB  = NB > 1 ? $clog2(NB) : 1;
    logic [64*NC-1:0] dpad, bpad;
    assign dpad = (64*NC)'(din);
    assign bpad = (64*NC)'(bm);
    logic [NB*64*NC-1:0] q;                             // macro outputs, bank b column c at (b*NC+c)*64
    logic [SB-1:0] bsel, bsel_q;
    assign bsel = NB > 1 ? SB'(addr >> MAW) : '0;
    always_ff @(posedge clk) if (en && !we) bsel_q <= bsel;
    for (genvar b = 0; b < NB; b++) begin : bk
        logic men;
        assign men = (en || we) && (NB == 1 || bsel == SB'(b));
        for (genvar c = 0; c < NC; c++) begin : col
                if (MD == 64) begin : m64
                    RM_IHPSG13_1P_64x64_c2_bm_bist u(.A_CLK(clk), .A_MEN(men), .A_WEN(we), .A_REN(!we), .A_DLY(1'b1),
                        .A_ADDR(MAW'(addr)), .A_DIN(dpad[64*c +: 64]), .A_BM(bpad[64*c +: 64]), .A_DOUT(q[(b*NC+c)*64 +: 64]),
                        .A_BIST_CLK(1'b0), .A_BIST_EN(1'b0), .A_BIST_MEN(1'b0), .A_BIST_WEN(1'b0), .A_BIST_REN(1'b0),
                        .A_BIST_ADDR('0), .A_BIST_DIN('0), .A_BIST_BM('0));
                end
                if (MD == 256) begin : m256
                    RM_IHPSG13_1P_256x64_c2_bm_bist u(.A_CLK(clk), .A_MEN(men), .A_WEN(we), .A_REN(!we), .A_DLY(1'b1),
                        .A_ADDR(MAW'(addr)), .A_DIN(dpad[64*c +: 64]), .A_BM(bpad[64*c +: 64]), .A_DOUT(q[(b*NC+c)*64 +: 64]),
                        .A_BIST_CLK(1'b0), .A_BIST_EN(1'b0), .A_BIST_MEN(1'b0), .A_BIST_WEN(1'b0), .A_BIST_REN(1'b0),
                        .A_BIST_ADDR('0), .A_BIST_DIN('0), .A_BIST_BM('0));
                end
                if (MD == 512) begin : m512
                    RM_IHPSG13_1P_512x64_c2_bm_bist u(.A_CLK(clk), .A_MEN(men), .A_WEN(we), .A_REN(!we), .A_DLY(1'b1),
                        .A_ADDR(MAW'(addr)), .A_DIN(dpad[64*c +: 64]), .A_BM(bpad[64*c +: 64]), .A_DOUT(q[(b*NC+c)*64 +: 64]),
                        .A_BIST_CLK(1'b0), .A_BIST_EN(1'b0), .A_BIST_MEN(1'b0), .A_BIST_WEN(1'b0), .A_BIST_REN(1'b0),
                        .A_BIST_ADDR('0), .A_BIST_DIN('0), .A_BIST_BM('0));
                end
                if (MD == 1024) begin : m1024
                    RM_IHPSG13_1P_1024x64_c2_bm_bist u(.A_CLK(clk), .A_MEN(men), .A_WEN(we), .A_REN(!we), .A_DLY(1'b1),
                        .A_ADDR(MAW'(addr)), .A_DIN(dpad[64*c +: 64]), .A_BM(bpad[64*c +: 64]), .A_DOUT(q[(b*NC+c)*64 +: 64]),
                        .A_BIST_CLK(1'b0), .A_BIST_EN(1'b0), .A_BIST_MEN(1'b0), .A_BIST_WEN(1'b0), .A_BIST_REN(1'b0),
                        .A_BIST_ADDR('0), .A_BIST_DIN('0), .A_BIST_BM('0));
                end
                if (MD == 2048) begin : m2048
                    RM_IHPSG13_1P_2048x64_c2_bm_bist u(.A_CLK(clk), .A_MEN(men), .A_WEN(we), .A_REN(!we), .A_DLY(1'b1),
                        .A_ADDR(MAW'(addr)), .A_DIN(dpad[64*c +: 64]), .A_BM(bpad[64*c +: 64]), .A_DOUT(q[(b*NC+c)*64 +: 64]),
                        .A_BIST_CLK(1'b0), .A_BIST_EN(1'b0), .A_BIST_MEN(1'b0), .A_BIST_WEN(1'b0), .A_BIST_REN(1'b0),
                        .A_BIST_ADDR('0), .A_BIST_DIN('0), .A_BIST_BM('0));
                end
        end
    end
    assign dout = WIDTH'(q[64*NC*(NB > 1 ? 32'(bsel_q) : 32'd0) +: 64*NC]);
endmodule
