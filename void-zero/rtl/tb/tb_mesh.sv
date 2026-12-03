// H8 testbench: random traffic on an X x Y mesh. +TRAF=<hex flits per node, node-major, NPER per node> +NPER=<n>
// +SEED=<n> +INJ=<injection probability %> +EJ=<ejection-ready probability %>. Every ejected flit is printed with the
// node and cycle; the checker (tools/vz_vpu.py) verifies delivery, order and hop latency.
module tb_mesh;
    parameter int X = 4, Y = 4;
    localparam int N = X * Y, FW = 64;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic [N-1:0] inj_valid = '0, inj_ready, ej_valid, ej_ready = '0;
    logic [N*FW-1:0] inj_flit = '0, ej_flit;
    logic [31:0] dropped;
    vz_mesh #(.X(X), .Y(Y), .FW(FW), .DA(2)) dut(.*);
    logic [FW-1:0] traf [0:65535];
    integer nper, seed, pinj, pej, sent [0:N-1], cyc = 0, total = 0, n_ej = 0;
    string tf;
    always @(posedge clk) begin
        cyc <= cyc + 1;
        for (int n = 0; n < N; n++)
            if (ej_valid[n] && ej_ready[n]) begin
                $display("EJ %0d %016h %0d", n, ej_flit[n*FW +: FW], cyc);
                n_ej = n_ej + 1;
            end
        for (int n = 0; n < N; n++)
            if (inj_valid[n] && inj_ready[n]) begin
                $display("INJ %0d %0d %0d", n, sent[n], cyc);
                sent[n] = sent[n] + 1;
            end
    end
    always @(negedge clk) if (rst_n)
        for (int n = 0; n < N; n++) begin
            ej_ready[n] = ($urandom(seed) % 100) < pej;
            if (sent[n] < nper && (inj_valid[n] || ($urandom(seed) % 100) < pinj)) begin
                inj_valid[n] = 1'b1; inj_flit[n*FW +: FW] = traf[n * nper + sent[n]];
            end else inj_valid[n] = 1'b0;
        end
    initial begin
        if (!$value$plusargs("TRAF=%s", tf) || !$value$plusargs("NPER=%d", nper) || !$value$plusargs("SEED=%d", seed) ||
            !$value$plusargs("INJ=%d", pinj) || !$value$plusargs("EJ=%d", pej)) $fatal(1, "args");
        $readmemh(tf, traf);
        for (int n = 0; n < N; n++) sent[n] = 0;
        #12 rst_n = 1;
        total = 0;
        while (!(total == N * nper && n_ej + dropped == N * nper) && cyc <= 2000000) begin
            @(negedge clk);
            total = 0;
            for (int n = 0; n < N; n++) total = total + sent[n];
        end
        repeat (5) @(negedge clk);
        $display("RESULT cycles=%0d ejected=%0d dropped=%0d", cyc, n_ej, dropped);
        $finish;
    end
endmodule
