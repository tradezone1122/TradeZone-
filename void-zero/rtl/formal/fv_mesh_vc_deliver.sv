// Q6 mesh-level bounded delivery check (rtl/formal/fv_mesh_vc_deliver.ys): rtl/vz_mesh_vc.sv, X x Y (default 2 x 2), V 2, FW 10, DA 1,
// every ejection port always ready (the consumers of rtl/vz_engine2_node.sv's always-consumed class / the host).
// Arbitrary injection traffic on every node and VC (including mis-addressed flits, which the local port drops).
// Payload bit 0 marks ONE flit (at most one marked flit is ever accepted, at any node, either VC, any time, with an
// in-mesh destination). Property: the marked flit is ejected within B cycles of its acceptance, at its destination,
// on its VC. Bounded model check from reset (sat -seq), depth in the .ys file. Not an unbounded proof.
module fv_mesh_vc_deliver #(parameter int B = 40, parameter int X = 2, parameter int Y = 2) (input logic clk);
    localparam int N = X * Y, FW = 10, V = 2;
    logic rst_n;
    logic [N-1:0] inj_valid, ej_valid;
    logic [N*FW-1:0] inj_flit, ej_flit;
    logic [N*V-1:0] inj_ready, ej_ready;
    logic [31:0] dropped, ecc_corrected, ecc_uncorrectable;
    logic fault_en = 1'b0;                                      // A9 ports: ECC off (default), no fault injection
    logic [15:0] fault_link = '0;
    logic [FW + $clog2(FW + 1 + $clog2(FW + 1)):0] fault_mask = '0;
    assign inj_valid = $anyseq;
    assign inj_flit = $anyseq;
    assign ej_ready = '1;
    vz_mesh_vc #(.X(X), .Y(Y), .FW(FW), .DA(1), .V(V)) dut(.*);
    logic [7:0] step = 0;
    always_ff @(posedge clk) if (step != 8'hFF) step <= step + 8'd1;
    assign rst_n = step != 0;
    logic f_inj = 0, f_out = 0;
    logic [7:0] f_age = 0;
    logic [3:0] f_dx, f_dy; logic f_vc;
    logic [N-1:0] acc, mk;
    always_comb
        for (int n = 0; n < N; n++) begin
            mk[n]  = inj_valid[n] && inj_flit[n*FW];
            acc[n] = inj_valid[n] && inj_ready[n*V + 32'(inj_flit[n*FW + 1])];
        end
    always_comb begin
        if (f_inj) assume (mk == '0);                                  // only one marked flit, ever
        assume ($countones(mk) <= 1);
        for (int n = 0; n < N; n++)
            if (mk[n]) assume (32'(inj_flit[n*FW + FW - 4 +: 4]) < X && 32'(inj_flit[n*FW + FW - 8 +: 4]) < Y);
    end
    always_ff @(posedge clk) if (rst_n) begin
        for (int n = 0; n < N; n++)
            if (mk[n] && acc[n]) begin
                f_inj <= 1'b1; f_dx <= inj_flit[n*FW + FW - 4 +: 4]; f_dy <= inj_flit[n*FW + FW - 8 +: 4];
                f_vc <= inj_flit[n*FW + 1];
            end
        if (f_inj && !f_out) f_age <= f_age + 8'd1;
        for (int n = 0; n < N; n++)
            if (ej_valid[n] && ej_flit[n*FW]) begin
                f_out <= 1'b1;
                assert (f_inj && !f_out);                                  // exactly once, after injection
                assert (32'(f_dx) == n % X && 32'(f_dy) == n / X);         // at its destination
                assert (ej_flit[n*FW + 1] == f_vc);                       // on its VC
            end
    end
    always_comb if (rst_n && f_inj && !f_out) assert (32'(f_age) < B);      // delivered within B cycles
endmodule
