// VOID ZERO RTL — A6: X x Y 2D mesh of virtual-channel routers (rtl/vz_mesh_router_vc.sv). Same topology, node index
// (y*X + x) and XY routing as rtl/vz_mesh.sv (H8, kept unchanged); every link and the local port carry V virtual
// channels with per-VC flow control:
//   injection: inj_valid[n] && inj_ready[n*V + vc(inj_flit_n)]      (vc = flit[FW-9 -: VB])
//   ejection : ej_valid[n]  && ej_ready[n*V + vc(ej_flit_n)]
// Link (a -> b): out_ready of a's port, VC v = in_ready of b's facing port, VC v. Edge ports are tied off.
// Purpose: traffic classes (e.g. requests / responses) do not block each other anywhere in the mesh; XY routing keeps
// the routing function deadlock-free inside each class. HDL simulation + formal (rtl/formal/fv_mesh_vc.ys);
// no frequency or bandwidth claim. Tests: tests/test_rtl_mesh_vc.py.
module vz_mesh_vc #(
    parameter int X  = 4,
    parameter int Y  = 4,
    parameter int FW = 64,
    parameter int DA = 2,
    parameter int V  = 2
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic [X*Y-1:0]       inj_valid,
    input  logic [X*Y*FW-1:0]    inj_flit,
    output logic [X*Y*V-1:0]     inj_ready,
    output logic [X*Y-1:0]       ej_valid,
    output logic [X*Y*FW-1:0]    ej_flit,
    input  logic [X*Y*V-1:0]     ej_ready,
    output logic [31:0]          dropped
);
    localparam int N = X * Y;
    logic [4:0]      iv [0:N-1], ov [0:N-1];
    logic [5*V-1:0]  ir [0:N-1], ordy [0:N-1];
    logic [5*FW-1:0] ifl [0:N-1], ofl [0:N-1];
    logic [31:0]     dr [0:N-1];
    genvar gx, gy;
    generate
        for (gy = 0; gy < Y; gy++) begin : row
            for (gx = 0; gx < X; gx++) begin : col
                localparam int n = gy * X + gx;
                vz_mesh_router_vc #(.FW(FW), .DA(DA), .V(V), .X(X), .Y(Y), .MX(gx), .MY(gy)) r(.clk(clk), .rst_n(rst_n),
                    .in_valid(iv[n]), .in_flit(ifl[n]), .in_ready(ir[n]), .out_valid(ov[n]), .out_flit(ofl[n]),
                    .out_ready(ordy[n]), .dropped(dr[n]));
                assign iv[n][0] = inj_valid[n];
                assign ifl[n][0 +: FW] = inj_flit[n*FW +: FW];
                assign inj_ready[n*V +: V] = ir[n][0 +: V];
                assign ej_valid[n] = ov[n][0];
                assign ej_flit[n*FW +: FW] = ofl[n][0 +: FW];
                assign ordy[n][0 +: V] = ej_ready[n*V +: V];
                if (gy > 0) begin : nb     // north (1) <- south port (3) of (x, y-1)
                    assign iv[n][1] = ov[n-X][3]; assign ifl[n][1*FW +: FW] = ofl[n-X][3*FW +: FW];
                    assign ordy[n][1*V +: V] = ir[n-X][3*V +: V];
                end else begin : nt
                    assign iv[n][1] = 1'b0; assign ifl[n][1*FW +: FW] = '0; assign ordy[n][1*V +: V] = '0;
                end
                if (gx < X - 1) begin : eb // east (2) <- west port (4) of (x+1, y)
                    assign iv[n][2] = ov[n+1][4]; assign ifl[n][2*FW +: FW] = ofl[n+1][4*FW +: FW];
                    assign ordy[n][2*V +: V] = ir[n+1][4*V +: V];
                end else begin : et
                    assign iv[n][2] = 1'b0; assign ifl[n][2*FW +: FW] = '0; assign ordy[n][2*V +: V] = '0;
                end
                if (gy < Y - 1) begin : sb // south (3) <- north port (1) of (x, y+1)
                    assign iv[n][3] = ov[n+X][1]; assign ifl[n][3*FW +: FW] = ofl[n+X][1*FW +: FW];
                    assign ordy[n][3*V +: V] = ir[n+X][1*V +: V];
                end else begin : st
                    assign iv[n][3] = 1'b0; assign ifl[n][3*FW +: FW] = '0; assign ordy[n][3*V +: V] = '0;
                end
                if (gx > 0) begin : wb     // west (4) <- east port (2) of (x-1, y)
                    assign iv[n][4] = ov[n-1][2]; assign ifl[n][4*FW +: FW] = ofl[n-1][2*FW +: FW];
                    assign ordy[n][4*V +: V] = ir[n-1][2*V +: V];
                end else begin : wt
                    assign iv[n][4] = 1'b0; assign ifl[n][4*FW +: FW] = '0; assign ordy[n][4*V +: V] = '0;
                end
            end
        end
    endgenerate
    always_comb begin
        dropped = '0;
        for (int n = 0; n < N; n++) dropped = dropped + dr[n];
    end
endmodule
