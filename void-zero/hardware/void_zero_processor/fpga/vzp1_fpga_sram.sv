// VZP-1 FPGA prototype: synthesisable stand-ins for the IHP SG13G2 SRAM macros RM_IHPSG13_1P_<D>x64_c2_bm_bist, same
// pins, used ONLY in the FPGA build (hardware/void_zero_processor/fpga/vzp1_fpga_top.sv) in place of the IHP macros.
// Written for this project from the macros' published pin list (no vendor code). Synchronous read, latency 1;
// the output holds between reads (the chip design never relies on hold: the simulation models load junk instead).
// The bit mask A_BM is honoured, so a synthesis tool may map these to distributed RAM / flip-flops rather than block
// RAM; VZP-1 has few macro bits (see VZP1_FPGA_VALIDATION_GUIDE.md), which keeps that acceptable.
// BIST port: A_BIST_EN selects the A_BIST_* pins (same clock), as in the simulation models.

module RM_IHPSG13_1P_64x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY,
    input  logic [5:0] A_ADDR,
    input  logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT,
    input  logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input  logic [5:0] A_BIST_ADDR,
    input  logic [63:0] A_BIST_DIN, A_BIST_BM
);
    logic [63:0] mem [64];
    logic men, wen, ren; logic [5:0] ad; logic [63:0] di, bm;
    assign men = A_BIST_EN ? A_BIST_MEN : A_MEN;
    assign wen = A_BIST_EN ? A_BIST_WEN : A_WEN;
    assign ren = A_BIST_EN ? A_BIST_REN : A_REN;
    assign ad  = A_BIST_EN ? A_BIST_ADDR : A_ADDR;
    assign di  = A_BIST_EN ? A_BIST_DIN : A_DIN;
    assign bm  = A_BIST_EN ? A_BIST_BM : A_BM;
    always_ff @(posedge A_CLK) begin
        if (men && wen) begin
            for (int b = 0; b < 64; b++) if (bm[b]) mem[ad][b] <= di[b];
        end else if (men && ren) A_DOUT <= mem[ad];
    end
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    assign unused = A_DLY ^ A_BIST_CLK;
    /* verilator lint_on UNUSEDSIGNAL */
endmodule

module RM_IHPSG13_1P_256x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY,
    input  logic [7:0] A_ADDR,
    input  logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT,
    input  logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input  logic [7:0] A_BIST_ADDR,
    input  logic [63:0] A_BIST_DIN, A_BIST_BM
);
    logic [63:0] mem [256];
    logic men, wen, ren; logic [7:0] ad; logic [63:0] di, bm;
    assign men = A_BIST_EN ? A_BIST_MEN : A_MEN;
    assign wen = A_BIST_EN ? A_BIST_WEN : A_WEN;
    assign ren = A_BIST_EN ? A_BIST_REN : A_REN;
    assign ad  = A_BIST_EN ? A_BIST_ADDR : A_ADDR;
    assign di  = A_BIST_EN ? A_BIST_DIN : A_DIN;
    assign bm  = A_BIST_EN ? A_BIST_BM : A_BM;
    always_ff @(posedge A_CLK) begin
        if (men && wen) begin
            for (int b = 0; b < 64; b++) if (bm[b]) mem[ad][b] <= di[b];
        end else if (men && ren) A_DOUT <= mem[ad];
    end
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    assign unused = A_DLY ^ A_BIST_CLK;
    /* verilator lint_on UNUSEDSIGNAL */
endmodule

module RM_IHPSG13_1P_512x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY,
    input  logic [8:0] A_ADDR,
    input  logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT,
    input  logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input  logic [8:0] A_BIST_ADDR,
    input  logic [63:0] A_BIST_DIN, A_BIST_BM
);
    logic [63:0] mem [512];
    logic men, wen, ren; logic [8:0] ad; logic [63:0] di, bm;
    assign men = A_BIST_EN ? A_BIST_MEN : A_MEN;
    assign wen = A_BIST_EN ? A_BIST_WEN : A_WEN;
    assign ren = A_BIST_EN ? A_BIST_REN : A_REN;
    assign ad  = A_BIST_EN ? A_BIST_ADDR : A_ADDR;
    assign di  = A_BIST_EN ? A_BIST_DIN : A_DIN;
    assign bm  = A_BIST_EN ? A_BIST_BM : A_BM;
    always_ff @(posedge A_CLK) begin
        if (men && wen) begin
            for (int b = 0; b < 64; b++) if (bm[b]) mem[ad][b] <= di[b];
        end else if (men && ren) A_DOUT <= mem[ad];
    end
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    assign unused = A_DLY ^ A_BIST_CLK;
    /* verilator lint_on UNUSEDSIGNAL */
endmodule

module RM_IHPSG13_1P_1024x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY,
    input  logic [9:0] A_ADDR,
    input  logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT,
    input  logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input  logic [9:0] A_BIST_ADDR,
    input  logic [63:0] A_BIST_DIN, A_BIST_BM
);
    logic [63:0] mem [1024];
    logic men, wen, ren; logic [9:0] ad; logic [63:0] di, bm;
    assign men = A_BIST_EN ? A_BIST_MEN : A_MEN;
    assign wen = A_BIST_EN ? A_BIST_WEN : A_WEN;
    assign ren = A_BIST_EN ? A_BIST_REN : A_REN;
    assign ad  = A_BIST_EN ? A_BIST_ADDR : A_ADDR;
    assign di  = A_BIST_EN ? A_BIST_DIN : A_DIN;
    assign bm  = A_BIST_EN ? A_BIST_BM : A_BM;
    always_ff @(posedge A_CLK) begin
        if (men && wen) begin
            for (int b = 0; b < 64; b++) if (bm[b]) mem[ad][b] <= di[b];
        end else if (men && ren) A_DOUT <= mem[ad];
    end
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    assign unused = A_DLY ^ A_BIST_CLK;
    /* verilator lint_on UNUSEDSIGNAL */
endmodule

module RM_IHPSG13_1P_2048x64_c2_bm_bist (
    input  logic A_CLK, A_MEN, A_WEN, A_REN, A_DLY,
    input  logic [10:0] A_ADDR,
    input  logic [63:0] A_DIN, A_BM,
    output logic [63:0] A_DOUT,
    input  logic A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input  logic [10:0] A_BIST_ADDR,
    input  logic [63:0] A_BIST_DIN, A_BIST_BM
);
    logic [63:0] mem [2048];
    logic men, wen, ren; logic [10:0] ad; logic [63:0] di, bm;
    assign men = A_BIST_EN ? A_BIST_MEN : A_MEN;
    assign wen = A_BIST_EN ? A_BIST_WEN : A_WEN;
    assign ren = A_BIST_EN ? A_BIST_REN : A_REN;
    assign ad  = A_BIST_EN ? A_BIST_ADDR : A_ADDR;
    assign di  = A_BIST_EN ? A_BIST_DIN : A_DIN;
    assign bm  = A_BIST_EN ? A_BIST_BM : A_BM;
    always_ff @(posedge A_CLK) begin
        if (men && wen) begin
            for (int b = 0; b < 64; b++) if (bm[b]) mem[ad][b] <= di[b];
        end else if (men && ren) A_DOUT <= mem[ad];
    end
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    assign unused = A_DLY ^ A_BIST_CLK;
    /* verilator lint_on UNUSEDSIGNAL */
endmodule
