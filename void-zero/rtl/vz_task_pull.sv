// VOID ZERO — dynamic task-pull dispatcher (VOID Adaptive Compute, directive 2026-12-05 f).
//
// Hardware counterpart of tools/vz_parallel_exec.py sched="dynamic": logical workers (weight-stationary shard
// owners) are TASKS; physical units pull the next task from ONE queue only while they are idle, so a slow or
// congested unit simply pulls fewer tasks (load rebalancing without a central scheduler decision per task).
//
// The host (or the compiler's schedule) loads task ids in issue order (largest estimated work first = LPT) through
// load_valid / load_ready.  Each cycle at most one idle, requesting unit is granted the head task (round-robin among
// requesters, so no unit starves); the unit is busy until it pulses done.  `seal` marks the end of the task list;
// all_done rises when the list is sealed, the queue is empty and no unit is busy.
// Error flag (sticky): done from a unit that is not busy.  load_ready is low while the queue is full.
module vz_task_pull #(
    parameter int P  = 4,           // physical units (power of two)
    parameter int TW = 11,          // task id width (Kimi: up to 1600 logical workers -> 11 bits)
    parameter int QW = 4            // queue depth = 2**QW
) (
    input  logic            clk,
    input  logic            rst,
    // task list
    input  logic            load_valid,
    output logic            load_ready,
    input  logic [TW-1:0]   load_task,
    input  logic            seal,
    // physical units
    input  logic [P-1:0]    req,          // unit wants a task (ignored while busy)
    output logic [P-1:0]    gnt,          // one-hot grant pulse
    output logic [TW-1:0]   gnt_task,     // task id with the grant
    input  logic [P-1:0]    done,         // unit finished its task
    output logic [P-1:0]    busy,
    output logic            all_done,
    output logic [15:0]     issued,       // tasks granted so far
    output logic            err
);
    localparam int PB = (P > 1) ? $clog2(P) : 1;
    localparam int QD = 1 << QW;
    logic [TW-1:0] q [QD];
    logic [QW:0]   head, tail;            // extra bit: full / empty
    logic          sealed;
    logic [PB-1:0] rr;                    // round-robin pointer: first unit considered this cycle

    wire [QW:0] count = tail - head;
    wire        empty = (count == 0);
    wire        full  = (count == QD[QW:0]);
    assign load_ready = !full;
    wire        push  = load_valid && !full;

    // round-robin pick among idle requesters
    logic [P-1:0] cand;
    logic         pick_v;
    logic [PB-1:0] pick;
    always_comb begin
        cand   = req & ~busy;
        pick_v = 1'b0;
        pick   = '0;
        for (int k = 0; k < P; k++) begin
            logic [PB-1:0] u;
            u = rr + k[PB-1:0];
            if (!pick_v && cand[u]) begin
                pick_v = 1'b1;
                pick   = u;
            end
        end
    end
    wire grant = pick_v && !empty;

    always_comb begin
        gnt = '0;
        if (grant) gnt[pick] = 1'b1;
    end
    assign gnt_task = q[head[QW-1:0]];
    assign all_done = sealed && empty && (busy == '0);

    always_ff @(posedge clk) begin
        if (rst) begin
            head <= '0; tail <= '0; sealed <= 1'b0; rr <= '0; busy <= '0; issued <= '0; err <= 1'b0;
        end else begin
            if (push) begin
                q[tail[QW-1:0]] <= load_task;
                tail <= tail + 1'b1;
            end
            if (seal) sealed <= 1'b1;
            if ((done & ~busy) != '0) err <= 1'b1;
            busy <= (busy & ~done) | gnt;
            if (grant) begin
                head   <= head + 1'b1;
                issued <= issued + 1'b1;
                rr     <= pick + 1'b1;
            end
        end
    end

`ifdef FORMAL
    // ---- safety invariants, for ANY req / done / load behaviour (done only from busy units is assumed: the
    // completion contract; the err flag covers violations in simulation)
    logic [16:0] loaded;                  // tasks accepted (shadow counter)
    wire  [16:0] iss17 = {1'b0, issued};
    wire  [16:0] cnt17 = {{(16 - QW){1'b0}}, count};
    always_ff @(posedge clk)
        if (rst) loaded <= '0;
        else if (push) loaded <= loaded + 1'b1;
    always_comb begin
        assume ((done & ~busy) == '0);
        if (!rst) begin
            assert ($onehot0(gnt));                              // at most one grant per cycle
            assert ((gnt & ~(req & ~busy)) == '0);               // only to an idle, requesting unit
            assert (!(gnt != '0 && empty));                      // only when a task exists
            assert (count <= QD[QW:0]);                          // queue never over / under-flows
            assert (iss17 + cnt17 == loaded);                    // conservation: every loaded task issued once
            assert (!err);
            assert (!(all_done && busy != '0));
        end
    end
    always_ff @(posedge clk) assume (loaded < 17'h0FFFF);       // counter width bound for the proof
`endif
endmodule
