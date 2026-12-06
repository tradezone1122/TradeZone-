// A9: self-checking testbench of rtl/vz_mem_ecc.sv. Random writes / reads against a golden array; soft errors injected
// with +FAULTS=<n> per phase: phase 1 single-bit flips (every read must return the written data with corrected = 1 on
// hit words), phase 2 double-bit flips in distinct positions (every hit read must flag uncorrectable).
module tb_mem_ecc;
    localparam int K = 32, AW = 8, R = `VZ_ECC_R(K), N = K + R + 1;
    logic clk = 0, rst_n = 0, we = 0, re = 0, f_we = 0, cor, unc;
    logic [AW-1:0] wa, ra, f_addr;
    logic [K-1:0] wd, rd;
    logic [N-1:0] f_mask;
    logic [31:0] nc, nu;
    vz_mem_ecc #(.K(K), .AW(AW)) dut(.clk(clk), .rst_n(rst_n), .we(we), .wa(wa), .wd(wd), .re(re), .ra(ra), .rd(rd),
        .corrected(cor), .uncorrectable(unc), .n_corrected(nc), .n_uncorrectable(nu), .f_we(f_we), .f_addr(f_addr),
        .f_mask(f_mask));
    always #1 clk = ~clk;
    logic [K-1:0] gold [0:(1 << AW) - 1];
    int hit [0:(1 << AW) - 1];                      // 0 clean, 1 single flip, 2 double flip
    int bad = 0, n_reads = 0, n_cor = 0, n_unc = 0, i, b1, b2, a, ph;
    task automatic rd_check(input int ad);
        @(negedge clk); re = 1; ra = ad[AW-1:0]; @(negedge clk); re = 0;
        n_reads++;
        if (hit[ad] == 0 && (rd !== gold[ad] || cor || unc)) bad++;
        if (hit[ad] == 1) begin if (rd !== gold[ad] || !cor || unc) bad++; n_cor++; end
        if (hit[ad] == 2) begin if (!unc || cor) bad++; n_unc++; end
    endtask
    initial begin
        #3 rst_n = 1;
        for (i = 0; i < (1 << AW); i++) begin              // fill
            @(negedge clk); we = 1; wa = i[AW-1:0]; wd = $urandom; gold[i] = wd; hit[i] = 0;
        end
        @(negedge clk); we = 0;
        for (i = 0; i < 2000; i++) rd_check($urandom % (1 << AW));
        for (ph = 1; ph <= 2; ph++) begin
            for (i = 0; i < 40; i++) begin                  // inject
                a = $urandom % (1 << AW);
                if (hit[a] == 0) begin
                    b1 = $urandom % N; b2 = (b1 + 1 + $urandom % (N - 1)) % N;
                    f_mask = '0; f_mask[b1] = 1'b1; if (ph == 2) f_mask[b2] = 1'b1;
                    @(negedge clk); f_we = 1; f_addr = a[AW-1:0];
                    @(negedge clk); f_we = 0; hit[a] = ph;
                end
            end
            for (i = 0; i < 3000; i++) rd_check($urandom % (1 << AW));
            for (i = 0; i < (1 << AW); i++)                 // rewrite: the array is clean again
                if (hit[i] != 0) begin @(negedge clk); we = 1; wa = i[AW-1:0]; wd = $urandom; gold[i] = wd; hit[i] = 0; end
            @(negedge clk); we = 0;
        end
        for (i = 0; i < 2000; i++) rd_check($urandom % (1 << AW));
        @(negedge clk);
        $display("RESULT reads=%0d single_hit_reads=%0d double_hit_reads=%0d n_corrected=%0d n_uncorrectable=%0d bad=%0d",
                 n_reads, n_cor, n_unc, nc, nu, bad);
        $finish;
    end
endmodule
