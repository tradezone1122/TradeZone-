// VOID ZERO RTL — H8 2D mesh NoC: X x Y routers (rtl/vz_mesh_router.sv); node (x, y) = index y*X + x, its local
// port is inj_* / ej_* [node]. Links between neighbours; the mesh edge ports are tied off (never valid, never used
// by XY routing for in-mesh destinations). Compared with the ring (rtl/vz_noc_ring.sv: N hops worst case, one shared
// direction) the mesh has 2(sqrt(N)-1) worst-case hops and 4 links per router — see docs/H2_H9_RTL.md.
module vz_mesh #(
    parameter int X  = 4,
    parameter int Y  = 4,
    parameter int FW = 64,
    parameter int DA = 2
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic [X*Y-1:0]       inj_valid,
    input  logic [X*Y*FW-1:0]    inj_flit,
    output logic [X*Y-1:0]       inj_ready,
    output logic [X*Y-1:0]       ej_valid,
    output logic [X*Y*FW-1:0]    ej_flit,
    input  logic [X*Y-1:0]       ej_ready,
    output logic [31:0]          dropped
);
    localparam int N = X * Y;
    logic [4:0]      iv [0:N-1], ir [0:N-1], ov [0:N-1], ordy [0:N-1];
    logic [5*FW-1:0] ifl [0:N-1], ofl [0:N-1];
    logic [31:0]     dr [0:N-1];
    genvar gx, gy;
    generate
        for (gy = 0; gy < Y; gy++) begin : row
            for (gx = 0; gx < X; gx++) begin : col
                localparam int n = gy * X + gx;
                vz_mesh_router #(.FW(FW), .DA(DA), .X(X), .Y(Y), .MX(gx), .MY(gy)) r(.clk(clk), .rst_n(rst_n),
                    .in_valid(iv[n]), .in_flit(ifl[n]), .in_ready(ir[n]), .out_valid(ov[n]), .out_flit(ofl[n]),
                    .out_ready(ordy[n]), .dropped(dr[n]));
                // local port
                assign iv[n][0] = inj_valid[n];
                assign ifl[n][0 +: FW] = inj_flit[n*FW +: FW];
                assign inj_ready[n] = ir[n][0];
                assign ej_valid[n] = ov[n][0];
                assign ej_flit[n*FW +: FW] = ofl[n][0 +: FW];
                assign ordy[n][0] = ej_ready[n];
                // north (1) <- south port (3) of (x, y-1)
                if (gy > 0) begin : nb
                    assign iv[n][1] = ov[n-X][3]; assign ifl[n][1*FW +: FW] = ofl[n-X][3*FW +: FW]; assign ordy[n][1] = ir[n-X][3];
                end else begin : nt
                    assign iv[n][1] = 1'b0; assign ifl[n][1*FW +: FW] = '0; assign ordy[n][1] = 1'b0;
                end
                // east (2) <- west port (4) of (x+1, y)
                if (gx < X - 1) begin : eb
                    assign iv[n][2] = ov[n+1][4]; assign ifl[n][2*FW +: FW] = ofl[n+1][4*FW +: FW]; assign ordy[n][2] = ir[n+1][4];
                end else begin : et
                    assign iv[n][2] = 1'b0; assign ifl[n][2*FW +: FW] = '0; assign ordy[n][2] = 1'b0;
                end
                // south (3) <- north port (1) of (x, y+1)
                if (gy < Y - 1) begin : sb
                    assign iv[n][3] = ov[n+X][1]; assign ifl[n][3*FW +: FW] = ofl[n+X][1*FW +: FW]; assign ordy[n][3] = ir[n+X][1];
                end else begin : st
                    assign iv[n][3] = 1'b0; assign ifl[n][3*FW +: FW] = '0; assign ordy[n][3] = 1'b0;
                end
                // west (4) <- east port (2) of (x-1, y)
                if (gx > 0) begin : wb
                    assign iv[n][4] = ov[n-1][2]; assign ifl[n][4*FW +: FW] = ofl[n-1][2*FW +: FW]; assign ordy[n][4] = ir[n-1][2];
                end else begin : wt
                    assign iv[n][4] = 1'b0; assign ifl[n][4*FW +: FW] = '0; assign ordy[n][4] = 1'b0;
                end
            end
        end
    endgenerate
    always_comb begin
        dropped = '0;
        for (int n = 0; n < N; n++) dropped = dropped + dr[n];
    end
endmodule
