// Blackbox pin lists of the IHP SG13G2 SRAM macros for Yosys (area is taken from the published LEF / liberty).
(* blackbox *) module RM_IHPSG13_1P_64x64_c2_bm_bist (input A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input [5:0] A_ADDR,
    input [63:0] A_DIN, A_BM, output [63:0] A_DOUT, input A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input [5:0] A_BIST_ADDR, input [63:0] A_BIST_DIN, A_BIST_BM);
endmodule
(* blackbox *) module RM_IHPSG13_1P_256x64_c2_bm_bist (input A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input [7:0] A_ADDR,
    input [63:0] A_DIN, A_BM, output [63:0] A_DOUT, input A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input [7:0] A_BIST_ADDR, input [63:0] A_BIST_DIN, A_BIST_BM);
endmodule
(* blackbox *) module RM_IHPSG13_1P_512x64_c2_bm_bist (input A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input [8:0] A_ADDR,
    input [63:0] A_DIN, A_BM, output [63:0] A_DOUT, input A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input [8:0] A_BIST_ADDR, input [63:0] A_BIST_DIN, A_BIST_BM);
endmodule
(* blackbox *) module RM_IHPSG13_1P_1024x64_c2_bm_bist (input A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input [9:0] A_ADDR,
    input [63:0] A_DIN, A_BM, output [63:0] A_DOUT, input A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input [9:0] A_BIST_ADDR, input [63:0] A_BIST_DIN, A_BIST_BM);
endmodule
(* blackbox *) module RM_IHPSG13_1P_2048x64_c2_bm_bist (input A_CLK, A_MEN, A_WEN, A_REN, A_DLY, input [10:0] A_ADDR,
    input [63:0] A_DIN, A_BM, output [63:0] A_DOUT, input A_BIST_CLK, A_BIST_EN, A_BIST_MEN, A_BIST_WEN, A_BIST_REN,
    input [10:0] A_BIST_ADDR, input [63:0] A_BIST_DIN, A_BIST_BM);
endmodule
