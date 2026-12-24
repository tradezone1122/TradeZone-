// Self-checking testbench: rtl/vzp1_link.sv (chip side) <-> rtl/vzp1_link_fpga.sv (FPGA side) + test memory,
// two unrelated clocks (+cp core period, +lp link period, ns; +seed). Three concurrent masters (weights reads, DMA write +
// read-back, CPU write + read-back) with random back-pressure; then error phases: out-of-range, response CRC
// corruption, mute (timeout -> ERROR -> CTRL.RESET recovery), wrong sequence number (protocol error -> recovery).
// Prints "FAIL ..." on any mismatch and "STAT key value" lines; ends with "DONE errors=N". Pin bytes are written to
// +trace=<file> for the independent Python reference check (tools/vzp1_link_model.py).
`timescale 1ns/1ps
module tb_vzp1_link #(
    parameter int  QW   = 256,
    parameter int  N    = 40
);
    localparam int MAW = 14;                       // 64 KiB test memory
    localparam int WPB = QW / 32;
    // clock periods (ns) and seed are run-time plusargs: +cp=<real> +lp=<real> +seed=<int>
    real CP = 10.0, LP = 7.3;
    int  SEED = 1;
    initial begin
        if ($value$plusargs("cp=%f", CP)) ; if ($value$plusargs("lp=%f", LP)) ; if ($value$plusargs("seed=%d", SEED)) ;
    end
    logic clk = 0, lk_clk = 0, rst_n = 1;                 // reset asserted at #1 (a real edge for async resets)
    initial begin #0.001; forever #(CP / 2) clk = ~clk; end
    initial begin #0.001; forever #(LP / 2) lk_clk = ~lk_clk; end
    int errors = 0;
    int seed_v;
    function automatic logic [31:0] pat(input int wa); pat = (wa * 32'h9E3779B1) ^ 32'h5A5A0000 ^ (wa >> 3); endfunction
    function automatic int rnd(input int n); rnd = $urandom % n; endfunction

    // ---------------------------------------------------------------- DUT
    logic [31:0] w_araddr; logic [7:0] w_arlen; logic w_arvalid, w_arready, w_rlast, w_rvalid, w_rready;
    logic [QW-1:0] w_rdata; logic [1:0] w_rresp;
    logic [31:0] d_araddr, d_awaddr, d_wdata, d_rdata; logic [7:0] d_arlen, d_awlen;
    logic d_arvalid, d_arready, d_rlast, d_rvalid, d_rready, d_awvalid, d_awready, d_wlast, d_wvalid, d_wready;
    logic d_bvalid, d_bready; logic [1:0] d_rresp, d_bresp; logic [3:0] d_wstrb;
    logic c_req, c_we, c_ack, c_err; logic [31:0] c_addr, c_wdata, c_rdata;
    logic r_sel, r_we; logic [2:0] r_addr; logic [31:0] r_wdata, r_rdata; logic irq;
    logic lk_rst; logic [7:0] tx_d, rx_d; logic tx_v, tx_rdy, rx_v, rx_rdy;
    logic m_en, m_we, m_ready, m_rvalid; logic [MAW-1:0] m_addr; logic [31:0] m_wdata, m_rdata;
    logic t_crc_flip = 0, t_mute = 0, t_seq_flip = 0; logic [31:0] f_nreq, f_nerr;
    vzp1_link #(.QW(QW)) u_chip(
        .clk, .rst_n, .w_araddr, .w_arlen, .w_arvalid, .w_arready, .w_rdata, .w_rresp, .w_rlast, .w_rvalid, .w_rready,
        .d_araddr, .d_arlen, .d_arvalid, .d_arready, .d_rdata, .d_rresp, .d_rlast, .d_rvalid, .d_rready,
        .d_awaddr, .d_awlen, .d_awvalid, .d_awready, .d_wdata, .d_wstrb, .d_wlast, .d_wvalid, .d_wready,
        .d_bresp, .d_bvalid, .d_bready, .c_req, .c_we, .c_addr, .c_wdata, .c_ack, .c_rdata, .c_err,
        .r_sel, .r_we, .r_addr, .r_wdata, .r_rdata, .irq,
        .lk_clk, .lk_rst_o(lk_rst), .lk_tx_d(tx_d), .lk_tx_v(tx_v), .lk_tx_rdy(tx_rdy),
        .lk_rx_d(rx_d), .lk_rx_v(rx_v), .lk_rx_rdy(rx_rdy));
    vzp1_link_fpga #(.MAW(MAW)) u_fpga(
        .lk_clk, .lk_rst, .rst(!rst_n), .lk_tx_d(tx_d), .lk_tx_v(tx_v), .lk_tx_rdy(tx_rdy),
        .lk_rx_d(rx_d), .lk_rx_v(rx_v), .lk_rx_rdy(rx_rdy),
        .m_en, .m_we, .m_addr, .m_wdata, .m_ready, .m_rdata, .m_rvalid, .t_crc_flip, .t_mute, .t_seq_flip,
        .n_req(f_nreq), .n_err(f_nerr));

    // ---------------------------------------------------------------- FPGA test memory (random ready, latency 2)
    logic [31:0] mem [1 << MAW];
    logic [31:0] p1, p2; logic v1, v2;
    always_ff @(posedge lk_clk) begin
        m_ready <= ($urandom % 4) != 0;
        v1 <= 1'b0;
        if (m_en && m_ready) begin
            if (m_we) mem[m_addr] <= m_wdata;
            else begin v1 <= 1'b1; p1 <= mem[m_addr]; end
        end
        v2 <= v1; p2 <= p1;
    end
    assign m_rvalid = v2; assign m_rdata = p2;

    // ---------------------------------------------------------------- pin trace
    int tf; string tfn;
    // recorded from reset release on (before that the pins are in reset; with random initial state a simulator
    // shows the pre-reset value until the first clock edge)
    always @(posedge lk_clk) if (tf != 0 && rst_n) begin
        if (lk_rst) $fwrite(tf, "X\n");
        else begin
            if (tx_v) $fwrite(tf, "T %02x\n", tx_d);
            if (rx_v) $fwrite(tf, "R %02x\n", rx_d);
        end
    end

    // ---------------------------------------------------------------- register access
    task automatic reg_wr(input int a, input logic [31:0] v);
        @(negedge clk); r_sel = 1; r_we = 1; r_addr = 3'(a); r_wdata = v; @(negedge clk); r_sel = 0; r_we = 0;
    endtask
    task automatic reg_rd(input int a, output logic [31:0] v);
        @(negedge clk); r_addr = 3'(a); #0.1 v = r_rdata;
    endtask

    // ---------------------------------------------------------------- masters
    int n_ok_w = 0, n_ok_d = 0, n_ok_c = 0, n_slv_seen = 0;
    // weights read: returns 1 if all beats OK and data exact; any SLVERR -> 0 (data then only checked to be zero
    // when every beat is an error)
    task automatic w_read(input int waddr, input int nb, input bit expect_ok, output bit ok, output int nslv);
        int b; logic [QW-1:0] want;
        ok = 1; nslv = 0;
        @(negedge clk); w_araddr = 32'(waddr); w_arlen = 8'(nb - 1); w_arvalid = 1;
        do @(posedge clk); while (!w_arready);
        @(negedge clk); w_arvalid = 0;
        for (b = 0; b < nb; b++) begin
            w_rready = 0;
            repeat (rnd(3)) @(negedge clk);
            w_rready = 1;
            do @(posedge clk); while (!w_rvalid);
            for (int k = 0; k < WPB; k++) want[32*k +: 32] = pat(waddr / 4 + b * WPB + k);
            if (w_rresp != 0) begin nslv++; ok = 0; end
            else if (w_rdata !== want) begin ok = 0; if (expect_ok) begin errors++; $display("FAIL w data addr %0h beat %0d", waddr, b); end end
            if (w_rlast !== (b == nb - 1)) begin errors++; $display("FAIL w rlast beat %0d of %0d", b, nb); end
            @(negedge clk);
        end
        w_rready = 0;
        if (expect_ok && !ok) begin errors++; $display("FAIL w read %0h not OK (slverr %0d)", waddr, nslv); end
    endtask
    task automatic d_write(input int a, input int n, input int s, output bit ok);
        @(negedge clk); d_awaddr = 32'(a); d_awlen = 8'(n - 1); d_awvalid = 1;
        fork
            begin do @(posedge clk); while (!d_awready); @(negedge clk); d_awvalid = 0; end
            begin
                for (int i = 0; i < n; i++) begin
                    d_wvalid = 0; repeat (rnd(3)) @(negedge clk);
                    d_wdata = 32'(s + i) * 32'h01000193; d_wstrb = 4'hF; d_wlast = (i == n - 1); d_wvalid = 1;
                    do @(posedge clk); while (!d_wready);
                    @(negedge clk); d_wvalid = 0;
                end
            end
        join
        d_bready = 1;
        do @(posedge clk); while (!d_bvalid);
        ok = d_bresp == 0;
        @(negedge clk); d_bready = 0;
    endtask
    task automatic d_read(input int a, input int n, input int s, input bit chk, output bit ok);
        ok = 1;
        @(negedge clk); d_araddr = 32'(a); d_arlen = 8'(n - 1); d_arvalid = 1;
        do @(posedge clk); while (!d_arready);
        @(negedge clk); d_arvalid = 0;
        for (int i = 0; i < n; i++) begin
            d_rready = 0; repeat (rnd(3)) @(negedge clk); d_rready = 1;
            do @(posedge clk); while (!d_rvalid);
            if (d_rresp != 0) ok = 0;
            else if (chk && d_rdata !== 32'(s + i) * 32'h01000193) begin ok = 0; errors++; $display("FAIL d data %0h+%0d", a, i); end
            if (d_rlast !== (i == n - 1)) begin errors++; $display("FAIL d rlast"); end
            @(negedge clk);
        end
        d_rready = 0;
    endtask
    task automatic c_access(input bit we, input int a, input logic [31:0] v, output logic [31:0] q, output bit ok);
        @(negedge clk); c_req = 1; c_we = we; c_addr = 32'(a); c_wdata = v; @(negedge clk); c_req = 0;
        do @(posedge clk); while (!c_ack);
        q = c_rdata; ok = !c_err;
    endtask

    task automatic run_traffic(input int n);
        fork
            begin : W
                bit ok; int ns;
                for (int i = 0; i < n; i++) begin
                    w_read((rnd(32768 / (QW / 8) - 4)) * (QW / 8), 1 + rnd(4), 1, ok, ns);
                    if (ok) n_ok_w++;
                end
            end
            begin : D
                bit ok; int a, l, s;
                for (int i = 0; i < n; i++) begin
                    a = 32'h8000 + 4 * rnd(4096 - 16); l = 1 + rnd(16); s = rnd(1 << 20);
                    d_write(a, l, s, ok); if (!ok) begin errors++; $display("FAIL d write %0h", a); end
                    d_read(a, l, s, 1, ok); if (!ok) begin errors++; $display("FAIL d read %0h", a); end
                    else n_ok_d++;
                end
            end
            begin : C
                bit ok; int a; logic [31:0] v, q;
                for (int i = 0; i < n; i++) begin
                    a = 32'hC000 + 4 * rnd(4096); v = $urandom;
                    c_access(1, a, v, q, ok); if (!ok) begin errors++; $display("FAIL c write"); end
                    c_access(0, a, 0, q, ok);
                    if (!ok || q !== v) begin errors++; $display("FAIL c read %0h got %0h want %0h ok %0d", a, q, v, ok); end
                    else n_ok_c++;
                end
            end
        join
    endtask

    task automatic wait_status(input logic [31:0] mask, input logic [31:0] want, input int lim, output bit got);
        logic [31:0] s;
        got = 0;
        for (int i = 0; i < lim && !got; i++) begin reg_rd(2, s); if ((s & mask) == want) got = 1; end
    endtask

    initial begin
        logic [31:0] s, q; bit ok, got; int ns, slv0;
        $timeformat(-9, 0, "", 0);
        seed_v = SEED; void'($urandom(seed_v));
        if (!$value$plusargs("trace=%s", tfn)) tfn = "";
        tf = 0; if (tfn != "") tf = $fopen(tfn, "w");  // (no ternary: verilator 5.020 code-gen bug)
        for (int i = 0; i < (1 << MAW); i++) mem[i] = pat(i);
        {w_arvalid, w_rready, d_arvalid, d_rready, d_awvalid, d_wvalid, d_bready, c_req, r_sel, r_we} = '0;
        w_araddr = 0; w_arlen = 0; d_araddr = 0; d_arlen = 0; d_awaddr = 0; d_awlen = 0; d_wdata = 0; d_wstrb = 0;
        d_wlast = 0; c_we = 0; c_addr = 0; c_wdata = 0; r_addr = 0; r_wdata = 0;
        #1 rst_n = 0;
        repeat (5) @(negedge clk); rst_n = 1;
        reg_rd(0, s); if (s != 32'h565A4C4B) begin errors++; $display("FAIL id %h", s); end
        wait_status(32'h1, 32'h1, 200, got); if (!got) begin errors++; $display("FAIL not running after reset"); end
        reg_wr(3, 3000);                                  // TIMEOUT for the test (core cycles)
        // P1: concurrent traffic
        run_traffic(N);
        $display("STAT p1_w_ok %0d", n_ok_w); $display("STAT p1_d_ok %0d", n_ok_d); $display("STAT p1_c_ok %0d", n_ok_c);
        reg_rd(2, s); if (s[1]) begin errors++; $display("FAIL error after P1 status %h", s); end
        reg_rd(5, q); if (q != 0) begin errors++; $display("FAIL slverr count %0d after P1", q); end
        $display("STAT t_p1_ns %0t", $time);
        // P2: out of range (FPGA status 2) -> SLVERR, link stays up
        c_access(0, 32'h10000, 0, q, ok); if (ok) begin errors++; $display("FAIL c out-of-range not an error"); end
        d_read(32'hFFF8, 4, 0, 0, ok); if (ok) begin errors++; $display("FAIL d out-of-range read not an error"); end
        d_write(32'h10000, 3, 0, ok); if (ok) begin errors++; $display("FAIL d out-of-range write not an error"); end
        c_access(0, 32'h2, 0, q, ok); if (ok) begin errors++; $display("FAIL misaligned not an error"); end
        reg_rd(2, s); if (s[1]) begin errors++; $display("FAIL P2 entered ERROR"); end
        reg_rd(5, q); $display("STAT p2_slverr %0d", q); if (q != 4) begin errors++; $display("FAIL p2 slverr %0d != 4", q); end
        run_traffic(4);
        $display("STAT t_p2_ns %0t", $time);
        // P3: response CRC corruption
        t_crc_flip = 1;
        c_access(0, 32'hC000, 0, q, ok); if (ok) begin errors++; $display("FAIL crc: c ok"); end
        w_read(0, 2, 0, ok, ns); if (ok || ns != 1) begin errors++; $display("FAIL crc: w ok %0d nslv %0d", ok, ns); end
        t_crc_flip = 0;
        reg_rd(6, q); $display("STAT p3_crc %0d", q); if (q != 2) begin errors++; $display("FAIL n_crc %0d", q); end
        reg_rd(2, s); if (s[1]) begin errors++; $display("FAIL P3 entered ERROR"); end
        run_traffic(4);
        $display("STAT t_p3_ns %0t", $time);
        // P4: FPGA stops answering -> timeout -> ERROR; every access errors; recovery
        reg_rd(5, slv0);
        t_mute = 1;
        w_read(64, 3, 0, ok, ns); if (ok || ns == 0) begin errors++; $display("FAIL mute: w ok"); end
        reg_rd(2, s); $display("STAT p4_status %0h", s);
        if (!s[1] || s[3:2] != 1 || !irq) begin errors++; $display("FAIL mute: status %h irq %0d", s, irq); end
        c_access(0, 32'hC000, 0, q, ok); if (ok) begin errors++; $display("FAIL in ERROR c ok"); end
        d_read(32'h8000, 5, 0, 0, ok); if (ok) begin errors++; $display("FAIL in ERROR d ok"); end
        t_mute = 0;
        reg_wr(1, 1);
        wait_status(32'h13, 32'h1, 2000, got); if (!got) begin errors++; $display("FAIL no recovery from timeout"); end
        run_traffic(6);
        $display("STAT t_p4_ns %0t", $time);
        // P5: wrong sequence number -> protocol error -> recovery
        t_seq_flip = 1;
        c_access(0, 32'hC004, 0, q, ok); if (ok) begin errors++; $display("FAIL seq: c ok"); end
        t_seq_flip = 0;
        reg_rd(2, s); $display("STAT p5_status %0h", s);
        if (!s[1] || s[3:2] != 2) begin errors++; $display("FAIL seq: status %h", s); end
        reg_wr(1, 1);
        wait_status(32'h13, 32'h1, 2000, got); if (!got) begin errors++; $display("FAIL no recovery from protocol error"); end
        run_traffic(6);
        $display("STAT t_p5_ns %0t", $time);
        reg_rd(4, q); $display("STAT n_req %0d", q);
        reg_rd(5, q); $display("STAT n_slverr %0d", q);
        $display("STAT fpga_n_req %0d", f_nreq);
        $display("STAT w_ok %0d", n_ok_w); $display("STAT d_ok %0d", n_ok_d); $display("STAT c_ok %0d", n_ok_c);
        $display("STAT time_ns %0t", $time);
        if (tf != 0) $fclose(tf);
        $display("DONE errors=%0d", errors);
        $finish;
    end
    initial begin #1; #(CP * 4000000); $display("FAIL global timeout"); $display("DONE errors=999"); $finish; end
endmodule
