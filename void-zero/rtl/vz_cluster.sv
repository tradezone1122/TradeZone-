// VOID ZERO RTL — multi-tile processor fabric: NT compute tiles + one host/DMA port on a ring NoC.
// Node 0 = host port (exposed), nodes 1..NT = vz_tile_node. Research prototype: no clocking/reset/power domains,
// no external memory controller (the host port stands in for DMA from external memory).
module vz_cluster #(
    parameter int NT = 4, parameter int FW = 556, parameter int EPI = 0,   // EPI: tile epilogue mode (vz_tile)
    parameter int LANES = 4, parameter int BANK_AW = 11, parameter int ACT_AW = 6, parameter int OUT_AW = 10
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          host_inj_valid,
    input  logic [FW-1:0] host_inj_flit,
    output logic          host_inj_ready,
    output logic          host_ej_valid,
    output logic [FW-1:0] host_ej_flit,
    input  logic          host_ej_ready,
    output logic [NT*16-1:0] proto_err
);
    localparam int N = NT + 1;
    // per node, ej_ready depends on ej_valid of the same node only: no real combinational loop (bit-level)
    /* verilator lint_off UNOPTFLAT */
    logic [N-1:0] inj_valid, inj_ready, ej_valid, ej_ready;
    /* verilator lint_on UNOPTFLAT */
    logic [N*FW-1:0] inj_flit, ej_flit;

    vz_noc_ring #(.N(N), .FW(FW)) u_noc (.clk(clk), .rst_n(rst_n), .inj_valid(inj_valid), .inj_flit(inj_flit),
        .inj_ready(inj_ready), .ej_valid(ej_valid), .ej_flit(ej_flit), .ej_ready(ej_ready));

    assign inj_valid[0] = host_inj_valid; assign inj_flit[0 +: FW] = host_inj_flit; assign host_inj_ready = inj_ready[0];
    assign host_ej_valid = ej_valid[0]; assign host_ej_flit = ej_flit[0 +: FW]; assign ej_ready[0] = host_ej_ready;

    genvar t;
    generate
        for (t = 1; t <= NT; t++) begin : tiles
            vz_tile_node #(.ID(t), .FW(FW), .EPI(EPI), .LANES(LANES), .BANK_AW(BANK_AW), .ACT_AW(ACT_AW), .OUT_AW(OUT_AW)) u_node (
                .clk(clk), .rst_n(rst_n), .ej_valid(ej_valid[t]), .ej_flit(ej_flit[t*FW +: FW]), .ej_ready(ej_ready[t]),
                .inj_valid(inj_valid[t]), .inj_flit(inj_flit[t*FW +: FW]), .inj_ready(inj_ready[t]),
                .proto_err(proto_err[(t-1)*16 +: 16]));
        end
    endgenerate
endmodule
