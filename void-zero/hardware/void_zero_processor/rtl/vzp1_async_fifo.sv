// VZP-1 — dual-clock FIFO (write clock wclk, read clock rclk), gray-coded pointers through two-flop synchronisers.
// Depth 2**A entries of W bits. Standard construction (written for this project): binary pointers with one extra wrap
// bit; full / empty compare the local gray pointer with the synchronised remote one, so both flags are conservative
// (full may stay high and empty may stay high one to three cycles longer than necessary, never the other way round).
// wfree = entries certainly free (for a ready output with margin). Resets: wrst_n / rrst_n asynchronous assertion,
// each released synchronously in its own domain by the caller; both sides must be reset together.
// Memory: flip-flops (16 x 8 bits in VZP-1), no SRAM macro.
module vzp1_async_fifo #(
    parameter int W = 8,
    parameter int A = 4
) (
    input  logic         wclk,
    input  logic         wrst_n,
    input  logic         wen,
    input  logic [W-1:0] wdata,
    output logic         wfull,
    output logic [A:0]   wfree,
    input  logic         rclk,
    input  logic         rrst_n,
    input  logic         ren,
    output logic [W-1:0] rdata,
    output logic         rempty
);
    localparam int D = 1 << A;
    logic [W-1:0] mem [D];
    logic [A:0] wb, wg, rb, rg;                  // binary / gray pointers
    logic [A:0] rg_w1, rg_w2, wg_r1, wg_r2;      // synchronised remote gray pointers
    function automatic logic [A:0] b2g(input logic [A:0] b); b2g = b ^ (b >> 1); endfunction
    function automatic logic [A:0] g2b(input logic [A:0] g);
        logic [A:0] b;
        b[A] = g[A];
        for (int i = A - 1; i >= 0; i--) b[i] = b[i + 1] ^ g[i];
        g2b = b;
    endfunction
    // write side
    logic [A:0] wb_n;
    assign wb_n  = wb + (A+1)'(wen && !wfull);
    assign wfull = (wg == {~rg_w2[A:A-1], rg_w2[A-2:0]});
    assign wfree = (A+1)'(D) - (wb - g2b(rg_w2));
    always_ff @(posedge wclk or negedge wrst_n)
        if (!wrst_n) begin wb <= '0; wg <= '0; rg_w1 <= '0; rg_w2 <= '0; end
        else begin wb <= wb_n; wg <= b2g(wb_n); rg_w1 <= rg; rg_w2 <= rg_w1; end
    always_ff @(posedge wclk) if (wen && !wfull) mem[wb[A-1:0]] <= wdata;
    // read side (rdata = head entry, combinational from the array; valid while !rempty)
    logic [A:0] rb_n;
    assign rb_n   = rb + (A+1)'(ren && !rempty);
    assign rempty = (rg == wg_r2);
    assign rdata  = mem[rb[A-1:0]];
    always_ff @(posedge rclk or negedge rrst_n)
        if (!rrst_n) begin rb <= '0; rg <= '0; wg_r1 <= '0; wg_r2 <= '0; end
        else begin rb <= rb_n; rg <= b2g(rb_n); wg_r1 <= wg; wg_r2 <= wg_r1; end
`ifdef VZP1_FIFO_FORMAL
    // Proof harness (formal/fv_vzp1_async_fifo.sv instantiates this with two arbitrary clocks; both resets asserted
    // together at the start and then released for good). Reference counters nw / nr count accepted writes / reads.
    logic [5:0] nw, nr;
    always_ff @(posedge wclk or negedge wrst_n) if (!wrst_n) nw <= '0; else if (wen && !wfull) nw <= nw + 6'd1;
    always_ff @(posedge rclk or negedge rrst_n) if (!rrst_n) nr <= '0; else if (ren && !rempty) nr <= nr + 6'd1;
    (* anyconst *) logic [5:0] k;                    // the tracked word: the k-th write
    logic [W-1:0] kv;
    logic         kw;
    always_ff @(posedge wclk or negedge wrst_n)
        if (!wrst_n) begin kw <= 1'b0; kv <= '0; end
        else if (wen && !wfull && nw == k) begin kw <= 1'b1; kv <= wdata; end
    function automatic logic [A:0] dist(input logic [A:0] hi, input logic [A:0] lo); dist = hi - lo; endfunction
    always_comb if (wrst_n && rrst_n) begin
        // properties
        assert (6'(nw - nr) <= 6'(D));                              // P1 no overflow / underflow
        if (!wfull) assert (6'(nw - nr) < 6'(D));                   // P2 flags conservative
        if (!rempty) assert (nw != nr);
        if (!rempty && nr == k) assert (kw && rdata == kv);         // P3 the k-th word read is the k-th written
        assert (32'(wfree) <= D - 32'(6'(nw - nr)));                // wfree never over-reports
        // strengthening invariants (make the properties inductive)
        assert (nr <= nw);                                          // reference counters do not wrap
        assert (nw[A:0] == wb && nr[A:0] == rb);
        assert (wg == b2g(wb) && rg == b2g(rb));
        assert (dist(g2b(rg_w1), g2b(rg_w2)) <= dist(rb, g2b(rg_w2)));     // rb >= rg_w1 >= rg_w2 (in order)
        assert (dist(rb, g2b(rg_w2)) <= dist(rb, wb - (A+1)'(D)));           // rg_w2 >= wb - D
        assert (dist(g2b(wg_r1), g2b(wg_r2)) <= dist(wb, g2b(wg_r2)));     // wb >= wg_r1 >= wg_r2 >= rb
        assert (dist(wb, g2b(wg_r2)) <= dist(wb, rb));
        assert (kw == (nw > k));
        if (kw && 6'(k - nr) < 6'(nw - nr)) assert (mem[k[A-1:0]] == kv);
    end
    always_comb assume (nw < 6'd60);                                 // counters stay inside their range
`endif
endmodule
