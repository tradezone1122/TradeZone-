// Testbench for rtl/vz_ep_dispatch.sv: descriptors from a hex file (+DESC=, +NDESC=), engines modelled with random
// ready and random completion latency (+SEED=, +MAXLAT=).  Logs every pop "P <eng> <expert> <slot> <tag> <cycle>",
// every completion "C <tag> <cycle>", every accepted input "A <idx> <cycle>", max inflight, err, total cycles.
`timescale 1ns/1ps
module tb_ep_dispatch;
    localparam int N = 4, EW = 10, SW = 8, TW = 3, DEPTH = 8, MAXPEND = 4;
    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    logic in_valid, in_ready, in_last;
    logic [EW-1:0] in_expert; logic [SW-1:0] in_slot; logic [TW-1:0] in_tag;
    logic [N-1:0] eng_valid, eng_ready, done_valid;
    logic [N*EW-1:0] eng_expert; logic [N*SW-1:0] eng_slot; logic [N*TW-1:0] eng_tag, done_tag;
    logic mb_done; logic [TW-1:0] mb_tag;
    localparam int PW = $clog2(MAXPEND+1);
    logic [N*PW-1:0] inflight;
    logic err;

    vz_ep_dispatch #(.N(N), .EW(EW), .SW(SW), .TW(TW), .DEPTH(DEPTH), .MAXPEND(MAXPEND)) dut (.*);

    logic [31:0] desc [0:65535];          // {last[31], tag[30:28], slot[27:20], expert[9:0]}
    int ndesc, seed, maxlat, idx, cyc, maxinf;
    localparam int RB = 8;                // ring per engine (>= MAXPEND + 1)
    int lat [N][RB];
    logic [TW-1:0] tg [N][RB];
    int hd [N], cnt [N];

    initial begin
        string f;
        if (!$value$plusargs("DESC=%s", f)) $fatal(1, "no DESC");
        if (!$value$plusargs("NDESC=%d", ndesc)) $fatal(1, "no NDESC");
        if (!$value$plusargs("SEED=%d", seed)) seed = 1;
        if (!$value$plusargs("MAXLAT=%d", maxlat)) maxlat = 6;
        $readmemh(f, desc);
        void'($urandom(seed));
        idx = 0; cyc = 0; maxinf = 0;
        repeat (3) @(posedge clk);
        rst = 0;
    end

    always_comb begin
        in_valid = !rst && idx < ndesc;
        {in_last, in_tag, in_slot} = {desc[idx][31], desc[idx][30:28], desc[idx][27:20]};
        in_expert = desc[idx][EW-1:0];
    end

    // engines: random ready; completion after a random latency, at most one per engine per cycle (FIFO order)
    always_ff @(posedge clk) begin
        if (rst) begin
            eng_ready <= '0;
        end else begin
            for (int e = 0; e < N; e++) eng_ready[e] <= ($urandom % 4) != 0;
        end
    end
    always_comb begin
        for (int e = 0; e < N; e++) begin
            done_valid[e] = cnt[e] > 0 && lat[e][hd[e]] <= 0;
            done_tag[e*TW +: TW] = cnt[e] > 0 ? tg[e][hd[e]] : '0;
        end
    end
    always_ff @(posedge clk) begin
        if (rst) begin
            for (int e = 0; e < N; e++) begin hd[e] <= 0; cnt[e] <= 0; end
        end else begin
            cyc <= cyc + 1;
            if (in_valid && in_ready) begin
                $display("A %0d %0d", idx, cyc);
                idx <= idx + 1;
            end
            for (int e = 0; e < N; e++) begin
                int h, c;
                h = hd[e]; c = cnt[e];
                if (done_valid[e]) begin h = (h + 1) % RB; c = c - 1; end
                for (int i = 0; i < c; i++) lat[e][(h + i) % RB] = lat[e][(h + i) % RB] - 1;
                if (eng_valid[e] && eng_ready[e]) begin
                    $display("P %0d %0d %0d %0d %0d", e, eng_expert[e*EW +: EW], eng_slot[e*SW +: SW], eng_tag[e*TW +: TW], cyc);
                    lat[e][(h + c) % RB] = 1 + ($urandom % maxlat);
                    tg[e][(h + c) % RB] = eng_tag[e*TW +: TW];
                    c = c + 1;
                end
                hd[e] <= h; cnt[e] <= c;
                if (int'(inflight[e*PW +: PW]) > maxinf) maxinf = int'(inflight[e*PW +: PW]);
            end
            if (mb_done) $display("C %0d %0d", mb_tag, cyc);
            if (err) begin $display("ERR %0d", cyc); $finish; end
            if (cyc > 200000) begin $display("TIMEOUT"); $finish; end
        end
    end

    // finish once all input accepted and every queue drained for a while
    int idle;
    always_ff @(posedge clk) begin
        if (rst) idle <= 0;
        else if (idx >= ndesc && eng_valid == '0 && cnt[0] == 0 && cnt[1] == 0 && cnt[2] == 0 && cnt[3] == 0) begin
            idle <= idle + 1;
            if (idle == 20) begin
                $display("END %0d maxinflight %0d", cyc, maxinf);
                $finish;
            end
        end else idle <= 0;
    end
endmodule
