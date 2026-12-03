// Testbench for one router (rtl/vz_mesh_router_vc.sv, or rtl/vz_mesh_router.sv with +define BASE) at (MX,MY) = (1,1)
// of a 3x3 mesh. Every input port injects random in-mesh flits of class 0 / 1 (flit bit FW-9); class 0 at the local
// output (port 0) is never accepted when +BLOCK0=1 (a full request buffer), everything else is accepted with
// probability +ACC=%. Flit payload [31:0] = unique id. +INJ = new flits per (port, class) in percent x 2. Log: "IN <port> <flit>" / "OUT <port> <flit>" / "END <drop>".
module tb_router_vc;
    localparam int FW = 64, V = 2;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic [4:0] in_valid = 0, out_valid; logic [5*FW-1:0] in_flit = 0, out_flit; logic [31:0] dropped;
`ifdef BASE
    logic [4:0] in_ready, out_ready;
    vz_mesh_router #(.FW(FW), .DA(2), .X(3), .Y(3), .MX(1), .MY(1)) dut(.*);
`else
    logic [5*V-1:0] in_ready, out_ready;
    vz_mesh_router_vc #(.FW(FW), .DA(2), .V(V), .X(3), .Y(3), .MX(1), .MY(1)) dut(.*);
`endif
    integer seed = 3, cyc, n, i, acc, block0, id = 0, f, inj;
    logic [4:0] take;
    logic [1:0] pv [0:4]; logic [FW-1:0] pf [0:4][0:1]; integer c, c2;
    logic [FW-1:0] fl;
    string fo;
    function automatic logic [FW-1:0] mk(input integer port, input integer idv, input integer cls);
        logic [3:0] dx, dy; logic c;
        dx = 4'($urandom(seed) % 3); dy = 4'($urandom(seed) % 3); c = 1'(cls);
        // a neighbour only forwards flits that XY routing sends through this router (port i -> direction)
        if (port == 4) dx = (dx < 1) ? 4'd1 : dx;          // from the west: dest x >= 1
        if (port == 2) dx = (dx > 1) ? 4'd1 : dx;          // from the east: dest x <= 1
        if (port == 1 || port == 3) dx = 4'd1;             // from north / south: already in column 1
        if (port == 1) dy = (dy < 1) ? 4'd1 : dy;
        if (port == 3) dy = (dy > 1) ? 4'd1 : dy;
        mk = {dx, dy, c, 23'b0, 32'(idv)};
    endfunction
    initial begin
        if (!$value$plusargs("N=%d", n) || !$value$plusargs("OUT=%s", fo)) $fatal(1, "args");
        if (!$value$plusargs("ACC=%d", acc)) acc = 100;
        if (!$value$plusargs("BLOCK0=%d", block0)) block0 = 0;
        if (!$value$plusargs("INJ=%d", inj)) inj = 60;
        f = $fopen(fo, "w");
        for (i = 0; i < 5; i++) pv[i] = 2'b00;
        #12 rst_n = 1;
        for (cyc = 0; cyc < n; cyc++) begin
            @(negedge clk);
            // inputs: one pending flit per (port, class) (an upstream router with one queue per class); each cycle a
            // port presents a pending flit whose input FIFO has space (credit-style: the presented flit is accepted).
            // The same source model is used for both routers.
            for (i = 0; i < 5; i++) begin
                for (c = 0; c < 2; c++)
                    if (!pv[i][c] && ($urandom(seed) % 200) < inj) begin pf[i][c] = mk(i, id, c); id = id + 1; pv[i][c] = 1; end
                in_valid[i] = 0;
                for (c2 = 0; c2 < 2; c2++) begin
                    c = (c2 + cyc) % 2;
`ifdef BASE
                    if (!in_valid[i] && pv[i][c] && in_ready[i]) begin in_valid[i] = 1; in_flit[i*FW +: FW] = pf[i][c]; end
`else
                    if (!in_valid[i] && pv[i][c] && in_ready[i*V + c]) begin in_valid[i] = 1; in_flit[i*FW +: FW] = pf[i][c]; end
`endif
                end
            end
`ifdef BASE
            for (i = 0; i < 5; i++) begin
                fl = out_flit[i*FW +: FW];
                out_ready[i] = (($urandom(seed) % 100) < acc) && !(block0 && i == 0 && fl[FW-9] == 1'b0);
            end
`else
            for (i = 0; i < 5*V; i++) out_ready[i] = (($urandom(seed) % 100) < acc) && !(block0 && i == 0);
`endif
            #4;                                       // settled, before the edge: sample the handshakes
            take = '0;
            for (i = 0; i < 5; i++) begin
                fl = in_flit[i*FW +: FW];
`ifdef BASE
                if (in_valid[i] && in_ready[i]) begin $fdisplay(f, "IN %0d %016h", i, fl); take[i] = 1; end
`else
                if (in_valid[i] && in_ready[i*V + 32'(fl[FW-9])]) begin $fdisplay(f, "IN %0d %016h", i, fl); take[i] = 1; end
`endif
                fl = out_flit[i*FW +: FW];
`ifdef BASE
                if (out_valid[i] && out_ready[i]) $fdisplay(f, "OUT %0d %016h", i, fl);
`else
                if (out_valid[i] && out_ready[i*V + 32'(fl[FW-9])]) $fdisplay(f, "OUT %0d %016h", i, fl);
`endif
            end
            @(posedge clk); #1;
            for (i = 0; i < 5; i++) if (take[i]) pv[i][in_flit[i*FW + FW - 9]] = 0;
            in_valid = '0;
        end
        $fdisplay(f, "END %0d", dropped); $fclose(f); $finish;
    end
endmodule
