// VOID ZERO RTL — A6: X x Y 2D mesh of virtual-channel routers (rtl/vz_mesh_router_vc.sv). Same topology, node index
// (y*X + x) and XY routing as rtl/vz_mesh.sv (H8, kept unchanged); every link and the local port carry V virtual
// channels with per-VC flow control:
//   injection: inj_valid[n] && inj_ready[n*V + vc(inj_flit_n)]      (vc = flit[FW-9 -: VB])
//   ejection : ej_valid[n]  && ej_ready[n*V + vc(ej_flit_n)]
// Link (a -> b): out_ready of a's port, VC v = in_ready of b's facing port, VC v. Edge ports are tied off.
// Purpose: traffic classes (e.g. requests / responses) do not block each other anywhere in the mesh; XY routing keeps
// the routing function deadlock-free inside each class. HDL simulation + formal (rtl/formal/fv_mesh_vc.ys);
// no frequency or bandwidth claim. Tests: tests/test_rtl_mesh_vc.py.
// A9 reliability (ECC = 1, default 0 = the unchanged A6 mesh): every inter-router link carries the flit as a SECDED
// codeword (rtl/vz_ecc_secded.sv, FW = 64 -> 72 wires); the receiver corrects any single flipped wire and flags two.
// Fault injection for verification: while fault_en, fault_mask is XORed onto the codeword of link fault_link
// (link id = 4 * receiving node + receiving port - 1; ports 1 N, 2 E, 3 S, 4 W).  ecc_corrected / ecc_uncorrectable
// count valid flits that were repaired / that carried an uncorrectable error (those are still delivered, never hidden:
// the counter is the error report).  Tests: tests/test_rtl_ecc.py; formal of the codec: rtl/formal/fv_ecc.sv.
module vz_mesh_vc #(
    parameter int X  = 4,
    parameter int Y  = 4,
    parameter int FW = 64,
    parameter int DA = 2,
    parameter int V  = 2,
    parameter int ECC = 0
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic [X*Y-1:0]       inj_valid,
    input  logic [X*Y*FW-1:0]    inj_flit,
    output logic [X*Y*V-1:0]     inj_ready,
    output logic [X*Y-1:0]       ej_valid,
    output logic [X*Y*FW-1:0]    ej_flit,
    input  logic [X*Y*V-1:0]     ej_ready,
    output logic [31:0]          dropped,
    // A9 (used only when ECC = 1)
    input  logic                 fault_en,
    input  logic [15:0]          fault_link,
    input  logic [FW + $clog2(FW + 1 + $clog2(FW + 1)):0] fault_mask,   // SECDED codeword width
    output logic [31:0]          ecc_corrected,
    output logic [31:0]          ecc_uncorrectable
);
    localparam int N = X * Y;
    localparam int EW = FW + $clog2(FW + 1 + $clog2(FW + 1)) + 1;      // SECDED codeword width (64 -> 72)
    logic [4:0]      iv [0:N-1], ov [0:N-1];
    logic [5*V-1:0]  ir [0:N-1], ordy [0:N-1];
    logic [5*FW-1:0] ifl [0:N-1], ofl [0:N-1];
    logic [31:0]     dr [0:N-1];
    logic [FW-1:0]   lnk [0:N-1][1:4];     // flit on the link into (node, port), before the receiver
    logic [3:0]      lc [0:N-1], lu [0:N-1];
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
                    assign iv[n][1] = ov[n-X][3]; assign lnk[n][1] = ofl[n-X][3*FW +: FW];
                    assign ordy[n][1*V +: V] = ir[n-X][3*V +: V];
                end else begin : nt
                    assign iv[n][1] = 1'b0; assign lnk[n][1] = '0; assign ordy[n][1*V +: V] = '0;
                end
                if (gx < X - 1) begin : eb // east (2) <- west port (4) of (x+1, y)
                    assign iv[n][2] = ov[n+1][4]; assign lnk[n][2] = ofl[n+1][4*FW +: FW];
                    assign ordy[n][2*V +: V] = ir[n+1][4*V +: V];
                end else begin : et
                    assign iv[n][2] = 1'b0; assign lnk[n][2] = '0; assign ordy[n][2*V +: V] = '0;
                end
                if (gy < Y - 1) begin : sb // south (3) <- north port (1) of (x, y+1)
                    assign iv[n][3] = ov[n+X][1]; assign lnk[n][3] = ofl[n+X][1*FW +: FW];
                    assign ordy[n][3*V +: V] = ir[n+X][1*V +: V];
                end else begin : st
                    assign iv[n][3] = 1'b0; assign lnk[n][3] = '0; assign ordy[n][3*V +: V] = '0;
                end
                if (gx > 0) begin : wb     // west (4) <- east port (2) of (x-1, y)
                    assign iv[n][4] = ov[n-1][2]; assign lnk[n][4] = ofl[n-1][2*FW +: FW];
                    assign ordy[n][4*V +: V] = ir[n-1][2*V +: V];
                end else begin : wt
                    assign iv[n][4] = 1'b0; assign lnk[n][4] = '0; assign ordy[n][4*V +: V] = '0;
                end
                for (genvar k = 1; k <= 4; k++) begin : lk
                    if (ECC != 0) begin : ecc
                        logic [EW-1:0] cw;
                        logic c1, u1;
                        vz_ecc_enc #(.K(FW)) enc (.data(lnk[n][k]), .code(cw));
                        vz_ecc_dec #(.K(FW)) dec (.code(cw ^ ((fault_en && fault_link == 16'(4 * n + k - 1)) ? fault_mask
                                                              : '0)), .data(ifl[n][k*FW +: FW]), .corrected(c1),
                                                  .uncorrectable(u1));
                        assign lc[n][k-1] = iv[n][k] && c1;
                        assign lu[n][k-1] = iv[n][k] && u1;
                    end else begin : raw
                        assign ifl[n][k*FW +: FW] = lnk[n][k];
                        assign lc[n][k-1] = 1'b0;
                        assign lu[n][k-1] = 1'b0;
                    end
                end
            end
        end
    endgenerate
    always_ff @(posedge clk)
        if (!rst_n) begin
            ecc_corrected <= '0; ecc_uncorrectable <= '0;
        end else begin
            logic [31:0] ac, au;
            ac = '0; au = '0;
            for (int n = 0; n < N; n++) begin
                ac = ac + 32'($countones(lc[n]));
                au = au + 32'($countones(lu[n]));
            end
            ecc_corrected <= ecc_corrected + ac;
            ecc_uncorrectable <= ecc_uncorrectable + au;
        end
    always_comb begin
        dropped = '0;
        for (int n = 0; n < N; n++) dropped = dropped + dr[n];
    end
endmodule
