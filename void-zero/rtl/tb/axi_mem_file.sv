// Testbench AXI4 read slave backed by a binary file (byte address = file offset), DW = 256 or 32 bits.
// Accepts up to DEPTH bursts (multiple outstanding, in-order responses), random AR / R backpressure (+GAP=<percent>),
// DECERR beyond the file size. Little-endian beats (byte k of the beat = rdata[8k+7:8k]).
// +LAT=<cycles>: the first beat of a burst is returned no earlier than LAT cycles after its AR handshake (memory latency
// model; bursts accepted back to back overlap their latencies, which is what multiple outstanding requests exploit).
module axi_mem_file #(parameter int DW = 256, parameter int DEPTH = 8) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic [31:0]   araddr,
    input  logic [7:0]    arlen,
    input  logic          arvalid,
    output logic          arready,
    output logic [DW-1:0] rdata,
    output logic [1:0]    rresp,
    output logic          rlast,
    output logic          rvalid,
    input  logic          rready
);
    localparam int NB = DW / 8;
    integer fd, fsize, gap, seed, cnt, wp, rp, lat, now;
    logic [31:0] qa [0:DEPTH-1];
    integer      qt [0:DEPTH-1];
    logic [7:0]  ql [0:DEPTH-1];
    logic [7:0]  beat;
    logic [DW-1:0] v;
    string fn;
    initial begin
        if (!$value$plusargs("EXT=%s", fn)) $fatal(1, "+EXT=<binary image> missing");
        fd = $fopen(fn, "rb");
        if (fd == 0) $fatal(1, "cannot open %s", fn);
        void'($fseek(fd, 0, 2)); fsize = $ftell(fd);
        if (!$value$plusargs("GAP=%d", gap)) gap = 0;
        if (!$value$plusargs("LAT=%d", lat)) lat = 0;
        seed = 11;
    end
    logic ar_ok = 1'b1;
    integer seed2 = 23;
    always @(negedge clk) ar_ok = (gap == 0) || (($urandom(seed2) % 100) >= gap);
    assign arready = (cnt < DEPTH) && ar_ok;
    task automatic load(input logic [31:0] a);
        integer k, r;
        logic [DW-1:0] t;
        if (a + NB > fsize) begin rdata <= '0; rresp <= 2'd3; end
        else begin
            void'($fseek(fd, a, 0)); r = $fread(v, fd);
            for (k = 0; k < NB; k++) t[8*k +: 8] = v[DW-1-8*k -: 8];
            rdata <= t; rresp <= 2'd0;                     // non-blocking: no race with the master's sampling
        end
    endtask
    logic rvn;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin cnt = 0; wp = 0; rp = 0; beat = 0; now = 0; rvalid <= 1'b0; rlast <= 1'b0; end
        else begin
            now = now + 1;
            if (arvalid && arready) begin qa[wp] = araddr; ql[wp] = arlen; qt[wp] = now; wp = (wp + 1) % DEPTH; cnt = cnt + 1; end
            rvn = rvalid;
            if (rvalid && rready) begin                    // beat consumed
                if (rlast) begin rp = (rp + 1) % DEPTH; cnt = cnt - 1; beat = 0; end
                else beat = beat + 1;
                rvn = 1'b0;
            end
            if (!rvn && cnt > 0 && (beat != 0 || now >= qt[rp] + lat) && (gap == 0 || ($urandom(seed) % 100) >= gap)) begin
                load(qa[rp] + 32'(beat) * NB);
                rlast <= (beat == ql[rp]);
                rvn = 1'b1;
            end
            rvalid <= rvn;
        end
    end
endmodule
