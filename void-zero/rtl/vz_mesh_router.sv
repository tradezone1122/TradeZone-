// VOID ZERO RTL — H8 2D-mesh router: 5 ports (0 local, 1 north, 2 east, 3 south, 4 west), single-flit packets,
// an input FIFO of 2^DA flits per port, dimension-ordered XY routing (X first, then Y; y grows southwards),
// one round-robin arbiter per output, valid / ready flow control (ready = the downstream FIFO has space).
// Flit (FW bits): [FW-1 -: 4] destination x, [FW-5 -: 4] destination y, rest opaque payload.
// XY routing with single-flit packets and per-port FIFOs is deadlock-free (no cyclic channel dependency) and keeps
// the order of packets between one source and one destination (one deterministic path, FIFO links).
// A packet injected at the local port with a destination outside the mesh (x >= X or y >= Y) is dropped and counted.
// Latency: one cycle per router (FIFO write -> head -> next router's FIFO). HDL simulation; no frequency claimed.
module vz_mesh_router #(
    parameter int FW = 64,
    parameter int DA = 2,
    parameter int X  = 4,
    parameter int Y  = 4,
    parameter int MX = 0,
    parameter int MY = 0
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic [4:0]        in_valid,
    input  logic [5*FW-1:0]   in_flit,
    output logic [4:0]        in_ready,
    output logic [4:0]        out_valid,
    output logic [5*FW-1:0]   out_flit,
    input  logic [4:0]        out_ready,
    output logic [31:0]       dropped
);
    localparam int D = 1 << DA;
    logic [FW-1:0] q [0:4][0:D-1];
    logic [DA:0]   wp [0:4], rp [0:4];
    logic [4:0]    empty, full, pop;
    logic [FW-1:0] head [0:4];
    logic [2:0]    want [0:4];               // requested output of each input's head
    logic [4:0]    bad;

    /* verilator lint_off UNSIGNED */           // MX / MY = 0 make some comparisons constant in edge routers
    always_comb
        for (int i = 0; i < 5; i++) begin
            empty[i] = (wp[i] == rp[i]);
            full[i]  = (wp[i][DA] != rp[i][DA]) && (wp[i][DA-1:0] == rp[i][DA-1:0]);
            in_ready[i] = !full[i];
            head[i] = q[i][rp[i][DA-1:0]];
            bad[i] = 1'b0;
            if (32'(head[i][FW-1 -: 4]) >= 32'(X) || 32'(head[i][FW-5 -: 4]) >= 32'(Y)) bad[i] = 1'b1;
            if (32'(head[i][FW-1 -: 4]) > 32'(MX))      want[i] = 3'd2;
            else if (32'(head[i][FW-1 -: 4]) < 32'(MX)) want[i] = 3'd4;
            else if (32'(head[i][FW-5 -: 4]) > 32'(MY)) want[i] = 3'd3;
            else if (32'(head[i][FW-5 -: 4]) < 32'(MY)) want[i] = 3'd1;
            else                                        want[i] = 3'd0;
        end
    /* verilator lint_on UNSIGNED */

    // round-robin arbitration per output
    logic [2:0] rr [0:4];
    logic [2:0] gsel [0:4];
    logic [4:0] gv;
    always_comb begin
        pop = '0;
        for (int o = 0; o < 5; o++) begin
            gv[o] = 1'b0; gsel[o] = 3'd0;
            for (int k = 0; k < 5; k++) begin
                logic [3:0] t;
                logic [2:0] i;
                t = 4'(rr[o]) + 4'(k);                               // (rr + k) mod 5 without a divider:
                i = (t >= 4'd10) ? 3'(t - 4'd10) : (t >= 4'd5) ? 3'(t - 4'd5) : 3'(t);   // exact for every 3-bit rr
                if (!gv[o] && !empty[i] && !bad[i] && want[i] == 3'(o)) begin gv[o] = 1'b1; gsel[o] = 3'(i); end
            end
            out_valid[o] = gv[o];
            out_flit[o*FW +: FW] = head[gsel[o]];
            if (gv[o] && out_ready[o]) pop[gsel[o]] = 1'b1;
        end
        if (!empty[0] && bad[0]) pop[0] = 1'b1;               // drop a mis-addressed local injection
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 5; i++) begin wp[i] <= '0; rp[i] <= '0; rr[i] <= '0; end
            dropped <= '0;
        end else begin
            for (int i = 0; i < 5; i++) begin
                if (in_valid[i] && !full[i]) begin q[i][wp[i][DA-1:0]] <= in_flit[i*FW +: FW]; wp[i] <= wp[i] + 1'b1; end
                if (pop[i]) rp[i] <= rp[i] + 1'b1;
            end
            for (int o = 0; o < 5; o++)
                if (gv[o] && out_ready[o]) rr[o] <= (gsel[o] == 3'd4) ? 3'd0 : gsel[o] + 3'd1;
            if (!empty[0] && bad[0]) dropped <= dropped + 32'd1;
        end
    end
`ifdef FORMAL
    // H9 properties (rtl/formal/run_formal.sh): proved by k-induction for arbitrary inputs on every port
    logic [7:0] f_in, f_out, f_drop;
    logic [7:0] f_occ;
    initial begin f_in = 0; f_out = 0; f_drop = 0; end
    always_ff @(posedge clk) begin
        f_in   <= f_in + 8'(32'(in_valid[0] && !full[0]) + 32'(in_valid[1] && !full[1]) + 32'(in_valid[2] && !full[2]) +
                            32'(in_valid[3] && !full[3]) + 32'(in_valid[4] && !full[4]));
        f_out  <= f_out + 8'(32'(gv[0] && out_ready[0]) + 32'(gv[1] && out_ready[1]) + 32'(gv[2] && out_ready[2]) +
                             32'(gv[3] && out_ready[3]) + 32'(gv[4] && out_ready[4]));
        f_drop <= f_drop + 8'(!empty[0] && bad[0]);
    end
    logic [DA:0] f_n [0:4];
    always_comb begin
        f_occ = 0;
        for (int i = 0; i < 5; i++) begin
            f_n[i] = wp[i] - rp[i];
            assert (32'(f_n[i]) <= D);                                          // FIFO never over- / under-flows
            f_occ = f_occ + 8'(f_n[i]);
        end
        // environment: neighbours only forward in-mesh destinations (they never grant a `bad` flit, see below)
        for (int i = 1; i < 5; i++)
            if (in_valid[i]) assume (32'(in_flit[i*FW + FW - 4 +: 4]) < X && 32'(in_flit[i*FW + FW - 8 +: 4]) < Y);
        assert (f_in == f_out + f_drop + f_occ);                               // no flit lost or duplicated
        for (int o = 0; o < 5; o++)
            if (out_valid[o]) assert (!empty[gsel[o]] && !bad[gsel[o]] && want[gsel[o]] == 3'(o));   // XY port only
        if (MX == 0)     assert (!out_valid[4]);                               // never routes off the mesh
        if (MX == X - 1) assert (!out_valid[2]);
        if (MY == 0)     assert (!out_valid[1]);
        if (MY == Y - 1) assert (!out_valid[3]);
        for (int i = 0; i < 5; i++) if (pop[i]) assert (!empty[i]);
        for (int i = 1; i < 5; i++)                                             // only the local port holds bad flits:
            for (int sl = 0; sl < D; sl++)                                      // every occupied slot of a neighbour FIFO
                if (32'(DA'(sl - 32'(rp[i][DA-1:0]))) < 32'(f_n[i]))
                    assert (32'(q[i][sl][FW-1 -: 4]) < X && 32'(q[i][sl][FW-5 -: 4]) < Y);
    end
`endif
endmodule
