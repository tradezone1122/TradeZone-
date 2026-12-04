// VOID ZERO RTL — A-item: 2D-mesh router with V virtual channels (variant of rtl/vz_mesh_router.sv, which is kept and
// formally checked in H9). Same 5 ports, single-flit packets, XY routing, drop + count of mis-addressed local flits.
// Flit: [FW-1 -: 4] dest x, [FW-5 -: 4] dest y, [FW-9 -: VB] virtual channel (traffic class), rest payload.
// Each input port has one FIFO (2^DA flits) PER VC; flow control is per VC in both directions:
//   input  handshake: in_valid[i] && in_ready[i*V + vc(in_flit_i)]       (in_ready = that VC's FIFO has space)
//   output handshake: out_valid[o] && out_ready[o*V + vc(out_flit_o)]    (out_ready = downstream VC FIFO has space)
// One round-robin arbiter per output over the 5*V (port, VC) heads; a head is eligible only if the downstream FIFO of
// ITS VC has space, so a blocked class never stalls another class (no head-of-line blocking across classes: the
// purpose, e.g. separate request / response classes against message-dependent deadlock). XY routing is unchanged, so
// the routing function stays deadlock-free; per (source port, destination, VC) order is kept (one path, FIFOs).
// out_valid depends on out_ready (a credit-style status, not an AXI channel). HDL simulation only; no frequency claim.
// Test: tests/test_rtl_noc_vc.py.
module vz_mesh_router_vc #(
    parameter int FW = 64,
    parameter int DA = 2,
    parameter int V  = 2,
    parameter int X  = 4,
    parameter int Y  = 4,
    parameter int MX = 0,
    parameter int MY = 0
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic [4:0]        in_valid,
    input  logic [5*FW-1:0]   in_flit,
    output logic [5*V-1:0]    in_ready,
    output logic [4:0]        out_valid,
    output logic [5*FW-1:0]   out_flit,
    input  logic [5*V-1:0]    out_ready,
    output logic [31:0]       dropped
);
    localparam int D  = 1 << DA;
    localparam int VB = (V > 1) ? $clog2(V) : 1;
    localparam int R  = 5 * V;                         // requesters (port, vc), index i*V + v
    localparam int RB = $clog2(R + 1);
    logic [FW-1:0] q  [0:R-1][0:D-1];
    logic [DA:0]   wp [0:R-1], rp [0:R-1];
    logic [R-1:0]  empty, full, pop, bad;
    logic [FW-1:0] head [0:R-1];
    logic [2:0]    want [0:R-1];
    logic [VB-1:0] ivc [0:4];

    function automatic logic [VB-1:0] vc_of(input logic [FW-1:0] f);
        vc_of = f[FW-9 -: VB];
    endfunction

    // Continuous assignments + a pure arbiter function (Icarus re-triggers always_comb blocks that write vectors bit by
    // bit, which oscillated here).
    logic [3*R-1:0]  wantp;
    logic [R*VB-1:0] hvc;
    logic [R-1:0]    drop;
    function automatic logic [2:0] route(input logic [FW-1:0] f);
        /* verilator lint_off UNSIGNED */
        if (32'(f[FW-1 -: 4]) > 32'(MX))      route = 3'd2;
        else if (32'(f[FW-1 -: 4]) < 32'(MX)) route = 3'd4;
        else if (32'(f[FW-5 -: 4]) > 32'(MY)) route = 3'd3;
        else if (32'(f[FW-5 -: 4]) < 32'(MY)) route = 3'd1;
        else                                  route = 3'd0;
        /* verilator lint_on UNSIGNED */
    endfunction
    // round robin from `start` over the R heads: eligible = not empty, in mesh, routed to output `o`, and the downstream
    // FIFO of its VC has space. Returns {granted, index}.
    function automatic logic [RB:0] arb(input logic [RB-1:0] start, input int o, input logic [R-1:0] emp,
                                        input logic [R-1:0] bd, input logic [3*R-1:0] wp_, input logic [R*VB-1:0] vcs,
                                        input logic [5*V-1:0] ordy);
        logic [R-1:0] el;
        for (int q = 0; q < R; q++)                         // constant indices: no multipliers in the netlist
            el[q] = !emp[q] && !bd[q] && wp_[3*q +: 3] == 3'(o) && ordy[o*V + 32'(vcs[VB*q +: VB])];
        arb = '0;
        for (int k = R - 1; k >= 0; k--) begin              // last assignment = first in round-robin order
            int r;
            // == (start + k) % R for start < 2^RB, k < R (sum < 3R): conditional subtracts instead of a 32-bit
            // modulo, which Yosys synthesised as a divider per requester (162 k LUT, 50 DSP for 2 VCs).
            r = 32'(start) + k;
            if (r >= R) r = r - R;
            if (r >= R) r = r - R;
            if (el[r]) arb = {1'b1, RB'(r)};
        end
    endfunction
    genvar gi, gr, go;
    generate
        for (gi = 0; gi < 5; gi++) begin : g_in
            assign ivc[gi] = vc_of(in_flit[gi*FW +: FW]);
        end
        for (gr = 0; gr < R; gr++) begin : g_q
            assign empty[gr] = (wp[gr] == rp[gr]);
            assign full[gr]  = (wp[gr][DA] != rp[gr][DA]) && (wp[gr][DA-1:0] == rp[gr][DA-1:0]);
            assign head[gr]  = q[gr][rp[gr][DA-1:0]];
            /* verilator lint_off UNSIGNED */
            assign bad[gr]   = (32'(head[gr][FW-1 -: 4]) >= 32'(X) || 32'(head[gr][FW-5 -: 4]) >= 32'(Y));
            /* verilator lint_on UNSIGNED */
            assign want[gr]  = route(head[gr]);
            assign wantp[3*gr +: 3] = want[gr];
            assign hvc[VB*gr +: VB] = vc_of(head[gr]);
            assign drop[gr]  = (gr < V) && !empty[gr] && bad[gr];   // local port only
        end
    endgenerate
    assign in_ready = ~full;

    logic [RB-1:0] rr [0:4], gsel [0:4];
    logic [4:0]    gv;
    logic [RB:0]   ag [0:4];
    generate
        for (go = 0; go < 5; go++) begin : g_out
            assign ag[go]   = arb(rr[go], go, empty, bad, wantp, hvc, out_ready);
            assign gv[go]   = ag[go][RB];
            assign gsel[go] = ag[go][RB-1:0];
            assign out_valid[go] = gv[go];
            assign out_flit[go*FW +: FW] = head[gsel[go]];
        end
        for (gr = 0; gr < R; gr++) begin : g_pop                // eligible => accepted this cycle
            assign pop[gr] = (gv[0] && 32'(gsel[0]) == gr) || (gv[1] && 32'(gsel[1]) == gr) ||
                             (gv[2] && 32'(gsel[2]) == gr) || (gv[3] && 32'(gsel[3]) == gr) ||
                             (gv[4] && 32'(gsel[4]) == gr) || drop[gr];
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int r = 0; r < R; r++) begin wp[r] <= '0; rp[r] <= '0; end
            for (int o = 0; o < 5; o++) rr[o] <= '0;
            dropped <= '0;
        end else begin
            for (int i = 0; i < 5; i++)
                if (in_valid[i] && 32'(ivc[i]) < V && !full[i*V + 32'(ivc[i])]) begin
                    q[i*V + 32'(ivc[i])][wp[i*V + 32'(ivc[i])][DA-1:0]] <= in_flit[i*FW +: FW];
                    wp[i*V + 32'(ivc[i])] <= wp[i*V + 32'(ivc[i])] + 1'b1;
                end
            for (int r = 0; r < R; r++) if (pop[r]) rp[r] <= rp[r] + 1'b1;
            for (int o = 0; o < 5; o++) if (gv[o]) rr[o] <= (32'(gsel[o]) == R - 1) ? '0 : gsel[o] + 1'b1;
            dropped <= dropped + 32'($countones(drop));
        end
    end
`ifdef FORMAL
    // A6 properties (rtl/formal/fv_mesh_vc.ys), k-induction for arbitrary inputs / ready on every port and VC
    logic [7:0] f_in, f_out, f_drop, f_occ;
    initial begin f_in = 0; f_out = 0; f_drop = 0; end
    always_ff @(posedge clk) begin
        f_in   <= f_in + 8'($countones(f_acc));
        f_out  <= f_out + 8'($countones(gv));
        f_drop <= f_drop + 8'($countones(drop));
    end
    logic [4:0] f_acc;
    always_comb
        for (int i = 0; i < 5; i++) f_acc[i] = in_valid[i] && 32'(ivc[i]) < V && !full[i*V + 32'(ivc[i])];
    logic [DA:0] f_n [0:R-1];
    always_comb begin
        f_occ = 0;
        for (int r = 0; r < R; r++) begin
            f_n[r] = wp[r] - rp[r];
            assert (32'(f_n[r]) <= D);                                          // no FIFO over- / under-flow
            f_occ = f_occ + 8'(f_n[r]);
        end
        for (int i = 1; i < 5; i++)                                             // neighbours forward in-mesh flits only
            if (in_valid[i]) assume (32'(in_flit[i*FW + FW - 4 +: 4]) < X && 32'(in_flit[i*FW + FW - 8 +: 4]) < Y);
        assert (f_in == f_out + f_drop + f_occ);                               // no flit lost or duplicated
        for (int o = 0; o < 5; o++)
            if (out_valid[o]) begin
                assert (!empty[gsel[o]] && !bad[gsel[o]] && want[gsel[o]] == 3'(o));       // XY port only
                assert (out_ready[o*V + 32'(vc_of(out_flit[o*FW +: FW]))]);                // its VC has space
                assert (32'(gsel[o]) % V == 32'(vc_of(out_flit[o*FW +: FW])));             // stays in its VC
            end
        if (MX == 0)     assert (!out_valid[4]);
        if (MX == X - 1) assert (!out_valid[2]);
        if (MY == 0)     assert (!out_valid[1]);
        if (MY == Y - 1) assert (!out_valid[3]);
        for (int r = 0; r < R; r++) if (pop[r]) assert (!empty[r]);
        for (int r = V; r < R; r++)
            for (int sl = 0; sl < D; sl++)
                if (32'(DA'(sl - 32'(rp[r][DA-1:0]))) < 32'(f_n[r])) begin
                    assert (32'(q[r][sl][FW-1 -: 4]) < X && 32'(q[r][sl][FW-5 -: 4]) < Y);  // bad flits only at local
                    assert (32'(vc_of(q[r][sl])) == r % V);                                 // FIFO r holds VC r % V
                end
        for (int r = 0; r < V; r++)
            for (int sl = 0; sl < D; sl++)
                if (32'(DA'(sl - 32'(rp[r][DA-1:0]))) < 32'(f_n[r])) assert (32'(vc_of(q[r][sl])) == r % V);
    end
`ifdef FV_WAIT
    // Q6 (mesh deadlock freedom, rtl/formal/fv_mesh_vc_wait.ys): bounded wait of the round-robin arbiters. A head that
    // is in-mesh and whose downstream FIFO (its output port, its VC) has space is forwarded within R - 1 further cycles
    // (R = 5 V requesters), whatever the other requesters do. f_wait = consecutive cycles it was eligible but not
    // popped; invariant f_wait + (cyclic distance from the output's round-robin pointer to it) <= R - 1.
    logic [7:0] f_wait [0:R-1];
    logic [R-1:0] f_el;
    always_comb
        for (int r = 0; r < R; r++)
            f_el[r] = !empty[r] && !bad[r] && out_ready[32'(want[r]) * V + 32'(vc_of(head[r]))];
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) for (int r = 0; r < R; r++) f_wait[r] <= '0;
        else for (int r = 0; r < R; r++) f_wait[r] <= (f_el[r] && !pop[r]) ? f_wait[r] + 8'd1 : 8'd0;
    always_comb begin
        for (int o = 0; o < 5; o++) assert (32'(rr[o]) < R);
        for (int r = 0; r < R; r++)
            if (f_el[r]) begin
                assert (32'(want[r]) < 5);
                assert (32'(f_wait[r]) + ((r >= 32'(rr[want[r]])) ? r - 32'(rr[want[r]]) : r + R - 32'(rr[want[r]]))
                        <= R - 1);
            end
    end
`endif
`endif
endmodule
