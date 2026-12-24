// VOID ZERO PROCESSOR memory-area study, FORMAL (bounded): rtl/sram/vz_sram_1p.sv (IHP macros tiled in width, stacked
// in depth, bit mask, address zero-extension / truncation) against a plain reference array. Any sequence of reads,
// masked writes and idle cycles: after every read, dout equals the reference word. The macro models return a FREE value
// (anyseq) on every cycle without a read, so the proof also shows no hidden reliance on output hold.
module fv_sram_1p #(parameter int DEPTH = 256, parameter int WIDTH = 72, parameter int MAXMD = 64) (input logic clk);
    localparam int AW = $clog2(DEPTH);
    (* anyseq *) logic en, we;
    (* anyseq *) logic [AW-1:0] addr;
    (* anyseq *) logic [WIDTH-1:0] din, bm;
    logic [WIDTH-1:0] dout;
    vz_sram_1p #(.DEPTH(DEPTH), .WIDTH(WIDTH), .MAXMD(MAXMD)) dut(.clk(clk), .en(en), .we(we), .addr(addr), .din(din),
        .bm(bm), .dout(dout), .tst_i(16'd0), .tst_o());
    logic [WIDTH-1:0] ref_m [DEPTH];
    logic [WIDTH-1:0] rq;
    logic rd_q = 1'b0;
    always_ff @(posedge clk) begin
        if (we) ref_m[addr] <= (ref_m[addr] & ~bm) | (din & bm);
        rd_q <= en && !we;
        if (en && !we) rq <= ref_m[addr];
    end
    always_comb if (rd_q) assert (dout == rq);
endmodule
