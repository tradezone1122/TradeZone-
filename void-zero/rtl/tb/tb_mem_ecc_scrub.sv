// A9: scrubbing testbench of rtl/vz_mem_ecc.sv (compile with -DSCRUB_ON=0/1). ROUNDS rounds: one single-bit soft error
// in each of HITS distinct words, then an idle window (random host writes in its first half, read port free) of two
// patrol sweeps, then random reads. Golden: accumulated flip mask per word; with SCRUB = 1 every single flip is gone
// after the window (model: masks of popcount 1 cleared), with SCRUB = 0 flips accumulate across rounds. Each read is
// checked against the mask popcount: 0 exact, 1 exact + corrected, 2 uncorrectable (>= 3 not checked, counted).
`ifndef SCRUB_ON
`define SCRUB_ON 1
`endif
module tb_mem_ecc_scrub;
    localparam int K = 32, AW = 7, R = `VZ_ECC_R(K), N = K + R + 1, W = 1 << AW;
    localparam int ROUNDS = 12, HITS = 24;
    logic clk = 0, rst_n = 0, we = 0, re = 0, f_we = 0, cor, unc;
    logic [AW-1:0] wa, ra, f_addr;
    logic [K-1:0] wd, rd;
    logic [N-1:0] f_mask;
    logic [31:0] nc, nu, ns;
    vz_mem_ecc #(.K(K), .AW(AW), .SCRUB(`SCRUB_ON)) dut(.clk(clk), .rst_n(rst_n), .we(we), .wa(wa), .wd(wd), .re(re),
        .ra(ra), .rd(rd), .corrected(cor), .uncorrectable(unc), .n_corrected(nc), .n_uncorrectable(nu), .f_we(f_we),
        .f_addr(f_addr), .f_mask(f_mask), .n_scrubbed(ns));
    always #1 clk = ~clk;
    logic [K-1:0] gold [0:W-1];
    logic [N-1:0] msk [0:W-1];
    logic         used [0:W-1];
    int bad = 0, n_reads = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0, injected = 0, writes = 0, i, j, a, b, rnd, pc;
    task automatic rd_check(input int ad);
        @(negedge clk); re = 1; ra = ad[AW-1:0]; @(negedge clk); re = 0;
        n_reads++; pc = $countones(msk[ad]);
        if (pc == 0) begin r0++; if (rd !== gold[ad] || cor || unc) bad++; end
        else if (pc == 1) begin r1++; if (rd !== gold[ad] || !cor || unc) bad++; if (`SCRUB_ON) msk[ad] = '0; end
        else if (pc == 2) begin r2++; if (!unc || cor) bad++; end
        else r3++;
    endtask
    initial begin
        #3 rst_n = 1;
        for (i = 0; i < W; i++) begin @(negedge clk); we = 1; wa = i[AW-1:0]; wd = $urandom; gold[i] = wd; msk[i] = '0; end
        @(negedge clk); we = 0;
        for (rnd = 0; rnd < ROUNDS; rnd++) begin
            for (i = 0; i < W; i++) used[i] = 0;
            for (j = 0; j < HITS; j++) begin
                do a = $urandom % W; while (used[a]);
                used[a] = 1; b = $urandom % N; f_mask = '0; f_mask[b] = 1'b1;
                @(negedge clk); f_we = 1; f_addr = a[AW-1:0];
                @(negedge clk); f_we = 0; msk[a] = msk[a] ^ f_mask; injected++;
            end
            for (i = 0; i < 2 * W + 8; i++) begin       // idle window: two patrol sweeps, host writes in the first half
                @(negedge clk);
                if (i < W && ($urandom % 8) == 0) begin
                    a = $urandom % W; we = 1; wa = a[AW-1:0]; wd = $urandom; gold[a] = wd; msk[a] = '0; writes++;
                end else we = 0;
            end
            @(negedge clk); we = 0;
            if (`SCRUB_ON) for (i = 0; i < W; i++) if ($countones(msk[i]) == 1) msk[i] = '0;
            for (i = 0; i < 300; i++) rd_check($urandom % W);
        end
        @(negedge clk);
        $display("RESULT scrub=%0d reads=%0d clean=%0d single=%0d double=%0d multi=%0d injected=%0d writes=%0d n_corrected=%0d n_uncorrectable=%0d n_scrubbed=%0d bad=%0d",
                 `SCRUB_ON, n_reads, r0, r1, r2, r3, injected, writes, nc, nu, ns, bad);
        $finish;
    end
endmodule
