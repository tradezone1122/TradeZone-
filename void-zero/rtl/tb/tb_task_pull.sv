// Testbench for rtl/vz_task_pull.sv: task durations (cycles on a unit of speed 1) from a hex file (+TASKS=, +NTASK=),
// in issue order; unit u runs a task in dur * SLOW cycles if u == +SLOWU= else dur cycles (+SLOW=, default 1).
// Units request whenever idle.  Logs "G <unit> <task> <cycle>" per grant, "D <unit> <cycle>" per completion,
// "END <cycles> issued <n> err <e>".  Cycles are HDL-SIM; no clock-frequency claim.
`timescale 1ns/1ps
module tb_task_pull;
    localparam int P = 4, TW = 11, QW = 4;
    logic clk = 0, rst = 1;
    always #5 clk = ~clk;
    logic load_valid, load_ready, seal; logic [TW-1:0] load_task;
    logic [P-1:0] req, gnt, done, busy; logic [TW-1:0] gnt_task;
    logic all_done, err; logic [15:0] issued;
    vz_task_pull #(.P(P), .TW(TW), .QW(QW)) dut (.*);

    logic [31:0] dur [0:2047];
    int ntask, slowu, slow, li, cyc;
    int left [P];
    initial begin
        string f;
        if (!$value$plusargs("TASKS=%s", f)) $fatal(1, "no TASKS");
        if (!$value$plusargs("NTASK=%d", ntask)) $fatal(1, "no NTASK");
        if (!$value$plusargs("SLOWU=%d", slowu)) slowu = -1;
        if (!$value$plusargs("SLOW=%d", slow)) slow = 1;
        $readmemh(f, dur);
        li = 0; cyc = 0;
        for (int u = 0; u < P; u++) left[u] = 0;
        repeat (3) @(posedge clk);
        rst = 0;
    end
    // host: load task ids 0..ntask-1 in order, then seal
    always_comb begin
        load_valid = !rst && li < ntask;
        load_task  = li[TW-1:0];
        seal       = !rst && li >= ntask;
        req        = rst ? '0 : ~busy;
    end
    always_ff @(posedge clk) begin
        if (!rst) begin
            cyc <= cyc + 1;
            if (load_valid && load_ready) li <= li + 1;
        end
    end
    // units: count down the running task; done pulse when it reaches 1
    always_comb for (int u = 0; u < P; u++) done[u] = busy[u] && left[u] == 1;
    always_ff @(posedge clk) begin
        if (!rst) for (int u = 0; u < P; u++) begin
            if (gnt[u]) begin
                left[u] <= dur[gnt_task] * ((u == slowu) ? slow : 1);
                $display("G %0d %0d %0d", u, gnt_task, cyc);
            end else if (busy[u] && left[u] > 0) begin
                left[u] <= left[u] - 1;
                if (left[u] == 1) $display("D %0d %0d", u, cyc);
            end
        end
    end
    always_ff @(posedge clk) begin
        if (!rst && all_done && li >= ntask) begin
            $display("END %0d issued %0d err %0d", cyc, issued, err);
            $finish;
        end
        if (cyc > 2000000) begin $display("TIMEOUT"); $finish; end
    end
endmodule
