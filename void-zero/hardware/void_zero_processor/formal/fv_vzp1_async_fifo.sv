// FORMAL harness: rtl/vzp1_async_fifo.sv (properties and invariants in its `ifdef VZP1_FIFO_FORMAL block) with two
// independent, arbitrary clocks (yosys clk2fflogic: each clock is a free input sampled on the solver's global step,
// so any interleaving and any frequency ratio of the two clocks' edges is explored) and arbitrary wen / ren / wdata.
// Properties: P1 occupancy never exceeds the depth (no overflow / underflow); P2 !wfull => room, !rempty => data
// (flags conservative); P3 data integrity and order (the k-th word written is the k-th word read, k arbitrary);
// wfree never over-reports. Depth 4 (A = 2), W = 4 for the proof; the RTL is parameter-generic.
module fv_vzp1_async_fifo (
    input logic wclk, rclk, wen, ren,
    input logic [3:0] wdata
);
    (* gclk *) logic gclk;
    logic [2:0] t = 0;
    always_ff @(posedge gclk) if (t != 3'd7) t <= t + 3'd1;
    logic rst_n;
    assign rst_n = t >= 3'd2;                         // both resets asserted at the start, then released for good
    logic [3:0] rdata;
    logic wfull, rempty;
    logic [2:0] wfree;
    vzp1_async_fifo #(.W(4), .A(2)) dut(.wclk, .wrst_n(rst_n), .wen, .wdata, .wfull, .wfree, .rclk, .rrst_n(rst_n),
        .ren, .rdata, .rempty);
endmodule
