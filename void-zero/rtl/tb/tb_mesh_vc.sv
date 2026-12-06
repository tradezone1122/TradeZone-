// A6 testbench: X x Y VC mesh, per node one injection queue per VC (+TRAF: flit ((n*V)+v)*NPER + i), the injector
// picks round-robin among VCs whose queue is non-empty and whose local VC FIFO has space. Ejection ready per (node, VC)
// with probability +EJ %, except (node +BN, VC +BV) which is never ready when +BN >= 0 (a stalled class).
// Prints "EJ node flit cycle"; stops when +EXPECT flits were ejected or after +MAXC cycles.
module tb_mesh_vc;
    parameter int X = 4, Y = 4, V = 2, ECC = 0;
    localparam int N = X * Y, FW = 64;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic [N-1:0] inj_valid = '0, ej_valid;
    logic [N*V-1:0] inj_ready, ej_ready = '0;
    logic [N*FW-1:0] inj_flit = '0, ej_flit;
    logic [31:0] dropped, ecc_corrected, ecc_uncorrectable;
    // A9: +FAULT=k flips k random wires (k = 1 or 2) of one random link every +FPER cycles (0 = never)
    logic fault_en = 1'b0;
    logic [15:0] fault_link = '0;
    logic [FW + $clog2(FW + 1 + $clog2(FW + 1)):0] fault_mask = '0;
    localparam int EW = FW + $clog2(FW + 1 + $clog2(FW + 1)) + 1;
    integer nflt = 0, fper = 0, n_inj_f = 0;
    vz_mesh_vc #(.X(X), .Y(Y), .FW(FW), .DA(2), .V(V), .ECC(ECC)) dut(.*);
    logic [FW-1:0] traf [0:65535];
    integer nper, seed, pinj, pej, bn, bv, expect_n, maxc, sent [0:N*V-1], cur [0:N-1], last [0:N-1];
    integer cyc = 0, n_ej = 0;
    string tf;
    always @(posedge clk) begin
        cyc <= cyc + 1;
        for (int n = 0; n < N; n++) begin
            if (ej_valid[n] && ej_ready[n*V + ej_flit[n*FW + FW-9]]) begin
                $display("EJ %0d %016h %0d", n, ej_flit[n*FW +: FW], cyc);
                n_ej = n_ej + 1;
            end
            if (inj_valid[n] && inj_ready[n*V + cur[n]]) begin
                sent[n*V + cur[n]] = sent[n*V + cur[n]] + 1;
                last[n] = cur[n];
            end
        end
    end
    always @(negedge clk) if (rst_n && nflt > 0 && fper > 0) begin
        int a, b;
        fault_en = (($urandom(seed) % fper) == 0);
        fault_link = 16'($urandom(seed) % (4 * N));
        a = $urandom(seed) % EW;
        b = (a + 1 + ($urandom(seed) % (EW - 1))) % EW;
        fault_mask = '0;
        fault_mask[a] = 1'b1;
        if (nflt > 1) fault_mask[b] = 1'b1;
    end
    always @(negedge clk) if (rst_n)
        for (int n = 0; n < N; n++) begin
            for (int v = 0; v < V; v++)
                ej_ready[n*V + v] = (n == bn && v == bv) ? 1'b0 : (($urandom(seed) % 100) < pej);
            inj_valid[n] = 1'b0;
            if (($urandom(seed) % 100) < pinj)
                for (int k = 1; k <= V; k++) begin
                    int v; v = (last[n] + k) % V;
                    if (!inj_valid[n] && sent[n*V + v] < nper && inj_ready[n*V + v]) begin
                        inj_valid[n] = 1'b1; cur[n] = v; inj_flit[n*FW +: FW] = traf[(n*V + v) * nper + sent[n*V + v]];
                    end
                end
        end
    initial begin
        if (!$value$plusargs("TRAF=%s", tf) || !$value$plusargs("NPER=%d", nper) || !$value$plusargs("SEED=%d", seed) ||
            !$value$plusargs("INJ=%d", pinj) || !$value$plusargs("EJ=%d", pej) || !$value$plusargs("BN=%d", bn) ||
            !$value$plusargs("BV=%d", bv) || !$value$plusargs("EXPECT=%d", expect_n) || !$value$plusargs("MAXC=%d", maxc))
            $fatal(1, "args");
        void'($value$plusargs("FAULT=%d", nflt));
        void'($value$plusargs("FPER=%d", fper));
        $readmemh(tf, traf);
        for (int i = 0; i < N*V; i++) sent[i] = 0;
        for (int n = 0; n < N; n++) begin cur[n] = 0; last[n] = V - 1; end
        #12 rst_n = 1;
        while (n_ej + dropped < expect_n && cyc <= maxc) @(negedge clk);
        repeat (50) @(negedge clk);
        $display("RESULT cycles=%0d ejected=%0d dropped=%0d corrected=%0d uncorrectable=%0d", cyc, n_ej, dropped,
                 ecc_corrected, ecc_uncorrectable);
        $finish;
    end
endmodule
