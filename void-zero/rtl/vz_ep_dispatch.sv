// VOID ZERO — streaming (barrier-free) expert-parallel dispatch queue.
//
// Input: a stream of descriptors {last, tag, slot, expert}: "token slot `slot` of micro-batch `tag` needs routed
// expert `expert`"; `last` marks the final descriptor of a micro-batch (for one layer).
// Each descriptor is steered to engine (expert % N) — the VOID EP placement — through a per-engine FIFO.
// Engines pop descriptors (eng_valid / eng_ready) and later report completion (done_valid, done_tag) per descriptor.
// In-flight work per engine (popped, not yet done) is bounded by MAXPEND credits (bounded pending sends).
// A micro-batch completes (mb_done pulse, mb_tag) as soon as its `last` descriptor has been accepted and every one of
// its descriptors is done — independently of other micro-batches: no global per-layer barrier.
// Ordering: per engine, FIFO order of acceptance.  Back-pressure: in_ready low while the target FIFO is full.
// Design idea from the StreamEP principle (barrier-free EP); implementation is VOID's own.
module vz_ep_dispatch #(
    parameter int N       = 4,      // engines (power of two)
    parameter int EW      = 10,     // expert id width (Kimi: 896 experts)
    parameter int SW      = 8,      // token-slot width
    parameter int TW      = 3,      // micro-batch tag width (2**TW micro-batches in flight)
    parameter int DEPTH   = 8,      // FIFO depth per engine (power of two)
    parameter int MAXPEND = 4,      // credits: max popped-but-not-done descriptors per engine
    parameter int CW      = 12      // outstanding-count width per tag
) (
    input  logic                 clk,
    input  logic                 rst,
    // descriptor input
    input  logic                 in_valid,
    output logic                 in_ready,
    input  logic [EW-1:0]        in_expert,
    input  logic [SW-1:0]        in_slot,
    input  logic [TW-1:0]        in_tag,
    input  logic                 in_last,
    // engine side (one port per engine)
    output logic [N-1:0]         eng_valid,
    input  logic [N-1:0]         eng_ready,
    output logic [N*EW-1:0]      eng_expert,     // engine e: bits [e*EW +: EW]
    output logic [N*SW-1:0]      eng_slot,
    output logic [N*TW-1:0]      eng_tag,
    input  logic [N-1:0]         done_valid,
    input  logic [N*TW-1:0]      done_tag,
    // micro-batch completion
    output logic                 mb_done,
    output logic [TW-1:0]        mb_tag,
    // status
    output logic [N*$clog2(MAXPEND+1)-1:0] inflight,
    output logic                 err
);
    localparam int NB = $clog2(N);
    localparam int DB = $clog2(DEPTH);
    localparam int NT = 1 << TW;
    localparam int PW = $clog2(MAXPEND + 1);
    localparam logic [PW-1:0] MAXPC = MAXPEND[PW-1:0];

    // ------------------------------------------------------------------ per-engine FIFOs
    logic [EW+SW+TW-1:0] mem [N*DEPTH];
    logic [DB:0] wp [N], rp [N];
    logic [PW-1:0] inf [N];
    logic [N-1:0] full, empty;
    logic [NB-1:0] tgt;
    assign tgt = in_expert[NB-1:0];

    always_comb begin
        for (int e = 0; e < N; e++) begin
            full[e]  = (wp[e][DB] != rp[e][DB]) && (wp[e][DB-1:0] == rp[e][DB-1:0]);
            empty[e] = (wp[e] == rp[e]);
        end
    end

    // a tag may be reused only after its previous micro-batch completed
    logic [NT-1:0] open_last;                    // `last` accepted, waiting for completion
    assign in_ready = !full[tgt] && !open_last[in_tag];
    wire acc = in_valid && in_ready;

    logic [N-1:0] pop;
    always_comb begin
        for (int e = 0; e < N; e++) begin
            eng_valid[e] = !empty[e] && (inf[e] < MAXPC);
            {eng_tag[e*TW +: TW], eng_slot[e*SW +: SW], eng_expert[e*EW +: EW]} = mem[{NB'(e), rp[e][DB-1:0]}];
            pop[e] = eng_valid[e] && eng_ready[e];
            inflight[e*PW +: PW] = inf[e];
        end
    end

    // ------------------------------------------------------------------ outstanding count per tag
    logic [CW-1:0] outst [NT];
    logic [CW-1:0] nxt [NT];
    always_comb begin
        for (int t = 0; t < NT; t++) begin
            nxt[t] = outst[t];
            if (acc && in_tag == TW'(t)) nxt[t] = nxt[t] + 1'b1;
            for (int e = 0; e < N; e++)
                if (done_valid[e] && done_tag[e*TW +: TW] == TW'(t)) nxt[t] = nxt[t] - 1'b1;
        end
    end

    // one completion reported per cycle (lowest tag first); others wait a cycle
    logic [NT-1:0] fin;
    logic          fin_any;
    logic [TW-1:0] fin_tag;
    always_comb begin
        fin_any = 1'b0;
        fin_tag = '0;
        for (int t = NT - 1; t >= 0; t--) begin           // lowest tag wins
            fin[t] = open_last[t] && (outst[t] == '0);
            if (fin[t]) begin fin_any = 1'b1; fin_tag = TW'(t); end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            for (int e = 0; e < N; e++) begin wp[e] <= '0; rp[e] <= '0; inf[e] <= '0; end
            for (int t = 0; t < NT; t++) outst[t] <= '0;
            open_last <= '0; mb_done <= 1'b0; mb_tag <= '0; err <= 1'b0;
        end else begin
            if (acc) begin
                mem[{tgt, wp[tgt][DB-1:0]}] <= {in_tag, in_slot, in_expert};
                wp[tgt] <= wp[tgt] + 1'b1;
            end
            for (int e = 0; e < N; e++) begin
                if (pop[e]) rp[e] <= rp[e] + 1'b1;
                case ({pop[e], done_valid[e]})
                    2'b10: inf[e] <= inf[e] + 1'b1;
                    2'b01: begin
                        if (inf[e] == '0) err <= 1'b1;                 // completion without work
                        inf[e] <= inf[e] - 1'b1;
                    end
                    default: ;
                endcase
            end
            for (int t = 0; t < NT; t++) outst[t] <= nxt[t];
            mb_done <= fin_any;
            if (fin_any) begin
                mb_tag <= fin_tag;
                open_last[fin_tag] <= 1'b0;
            end
            if (acc && in_last) open_last[in_tag] <= 1'b1;
        end
    end

`ifdef FORMAL
    localparam logic [DB:0] DEPTHC = DEPTH[DB:0];
    // Safety invariants (proved by k-induction, rtl/formal/fv_ep_dispatch.ys).
    // sh_inf: independent reference count of popped-but-not-done descriptors per engine (wide, cannot wrap first).
    logic [7:0] sh_inf [N];
    always_ff @(posedge clk) begin
        for (int e = 0; e < N; e++)
            if (rst) sh_inf[e] <= '0;
            else sh_inf[e] <= sh_inf[e] + {7'd0, pop[e]} - {7'd0, done_valid[e]};
    end
    always_comb begin
        if (!rst) begin
            for (int e = 0; e < N; e++) begin
                // environment contract: an engine reports a completion only for work it really holds
                assume (!done_valid[e] || sh_inf[e] != 8'd0);
                assert ({5'd0, inf[e]} == sh_inf[e]);                   // credit counter is exact
                assert (inf[e] <= MAXPC);                               // credits never exceeded
                assert ((wp[e] - rp[e]) <= DEPTHC);                     // FIFO never over-filled
                assert (!(pop[e] && inf[e] == MAXPC));                  // no pop without a credit
                assert (!full[e] || !(acc && tgt == NB'(e)));          // no write into a full FIFO
                assert (!(pop[e] && empty[e]));                         // no pop from an empty FIFO
            end
            assert (!err);                                              // no completion-without-work
            assert (!fin_any || open_last[fin_tag]);                    // completion only for a closed micro-batch
        end
    end
`endif
endmodule
