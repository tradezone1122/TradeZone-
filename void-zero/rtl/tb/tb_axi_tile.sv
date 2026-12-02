// Testbench for rtl/vz_axi_tile.sv (H1.3 board wrapper). Vectors from tools/vz_hdl.py (same files as tb_tile_epi):
//   +DIR writes.hex / cmd.hex / expect.hex, +NW +NE, +SEED, +GAP=<pct> idle cycles on the load stream,
//   +BP=<pct> rs_tready low (result backpressure), +HOLD=1 sets the HOLD register for 40 cycles during the QMV.
// Everything goes through the AXI interfaces only. Checks (counted in "checks"): ID / CAPS, SLVERR on unmapped
// read and write, done interrupt + W1C, result stream tlast, load stream back-pressured while busy, START while busy
// -> wrapper error, illegal command -> error interrupt + tile err_code, CLRERR, reset during a QMV + re-run.
// Prints "RESULT pass=<n> fail=<n> cycles=<n> checks=<ok>/<n>".
`timescale 1ns/1ps
module tb_axi_tile #(parameter int EPI = 2);
    localparam int LANES = 4, BANK_AW = 11, ACT_AW = 6, OUT_AW = 10;
    logic aclk = 0, aresetn = 0;
    always #1 aclk = ~aclk;

    logic s_awvalid = 0, s_awready, s_wvalid = 0, s_wready, s_bvalid, s_bready = 1, s_arvalid = 0, s_arready, s_rvalid, s_rready = 1;
    logic [7:0] s_awaddr = 0, s_araddr = 0; logic [31:0] s_wdata = 0, s_rdata; logic [1:0] s_bresp, s_rresp;
    logic ld_tvalid = 0, ld_tready; logic [511:0] ld_tdata = 0; logic [17:0] ld_tuser = 0;
    logic rs_tvalid, rs_tready = 1, rs_tlast; logic [31:0] rs_tdata; logic irq;

    vz_axi_tile #(.EPI(EPI), .LANES(LANES), .BANK_AW(BANK_AW), .ACT_AW(ACT_AW), .OUT_AW(OUT_AW)) dut (.*);

    logic [531:0] writes [0:16383];
    logic [43:0]  cmdv   [0:0];
    logic [47:0]  expv   [0:16383];
    int nw, ne, seed = 1, gap = 0, bp = 0, hold = 0, pass_n = 0, fail_n = 0, chk_ok = 0, chk_n = 0;
    logic [31:0] cycles;
    string dir;

    // result stream backpressure
    always @(negedge aclk) rs_tready = (bp == 0) || (($urandom % 100) >= bp);

    task automatic check(input logic ok, input string what);
        chk_n++;
        if (ok) chk_ok++; else $display("CHECK FAIL %s", what);
    endtask

    task automatic axi_wr(input logic [7:0] a, input logic [31:0] d, output logic [1:0] resp);
        @(negedge aclk);
        s_awvalid = 1; s_awaddr = a; s_wvalid = 1; s_wdata = d;
        do @(posedge aclk); while (!(s_awready && s_wready));
        @(negedge aclk); s_awvalid = 0; s_wvalid = 0;
        while (!s_bvalid) @(negedge aclk);
        resp = s_bresp;
        @(negedge aclk);
    endtask

    task automatic wr(input logic [7:0] a, input logic [31:0] d);
        logic [1:0] r;
        axi_wr(a, d, r);
        if (r != 2'b00) $display("CHECK FAIL write 0x%h resp %0d", a, r);
    endtask

    task automatic axi_rd(input logic [7:0] a, output logic [31:0] d, output logic [1:0] resp);
        @(negedge aclk);
        s_arvalid = 1; s_araddr = a;
        do @(posedge aclk); while (!s_arready);
        @(negedge aclk); s_arvalid = 0;
        while (!s_rvalid) @(negedge aclk);
        d = s_rdata; resp = s_rresp;
        @(negedge aclk);
    endtask

    task automatic rd(input logic [7:0] a, output logic [31:0] d);
        logic [1:0] r;
        axi_rd(a, d, r);
    endtask

    task automatic load_all();
        for (int i = 0; i < nw; i++) begin
            @(negedge aclk);
            while (gap > 0 && ($urandom % 100) < gap) begin ld_tvalid = 0; @(negedge aclk); end
            ld_tvalid = 1; ld_tdata = writes[i][511:0];
            ld_tuser = {writes[i][529], writes[i][528], writes[i][527:512]};
            do @(posedge aclk); while (!ld_tready);
        end
        @(negedge aclk); ld_tvalid = 0;
    endtask

    task automatic run_qmv(input logic use_hold);
        logic [31:0] st;
        wr(8'h10, cmdv[0][39:24]); wr(8'h14, cmdv[0][23:8]); wr(8'h18, cmdv[0][7:0]);
        wr(8'h08, 32'h1);
        if (use_hold) begin
            wr(8'h30, 1); repeat (40) @(negedge aclk);
            rd(8'h0C, st); check(st[0] == 1'b1, "busy while held");
            wr(8'h30, 0);
        end
        while (!irq) @(negedge aclk);
    endtask

    // read back all expected values: one RB_START per lane, RB_COUNT = words of that lane
    task automatic readback(output int ok, output int bad);
        int maxw [LANES];
        logic [31:0] got [LANES][2**OUT_AW];
        ok = 0; bad = 0;
        for (int l = 0; l < LANES; l++) maxw[l] = 0;
        for (int i = 0; i < ne; i++) begin
            int l, w; l = expv[i][47:32] >> OUT_AW; w = expv[i][47:32] & (2**OUT_AW - 1);
            if (w + 1 > maxw[l]) maxw[l] = w + 1;
        end
        for (int l = 0; l < LANES; l++) begin
            int n; logic lastok; n = 0; lastok = 1;
            if (maxw[l] != 0) begin
                wr(8'h28, l << OUT_AW); wr(8'h2C, maxw[l]); wr(8'h08, 32'h4);
                while (n < maxw[l]) begin
                    @(posedge aclk);
                    if (rs_tvalid && rs_tready) begin
                        got[l][n] = rs_tdata;
                        if (rs_tlast != (n == maxw[l] - 1)) lastok = 0;
                        n++;
                    end
                end
                check(lastok, "tlast on the last result word only");
            end
        end
        for (int i = 0; i < ne; i++) begin
            int l, w; l = expv[i][47:32] >> OUT_AW; w = expv[i][47:32] & (2**OUT_AW - 1);
            if (got[l][w] === expv[i][31:0]) ok++;
            else begin bad++; if (bad < 10) $display("MISMATCH addr=%h got=%h expected=%h", expv[i][47:32], got[l][w], expv[i][31:0]); end
        end
    endtask

    initial begin
        logic [31:0] v; logic [1:0] resp; int ok2, bad2;
        if (!$value$plusargs("DIR=%s", dir)) dir = ".";
        if ($value$plusargs("SEED=%d", seed)) void'($urandom(seed));
        void'($value$plusargs("NW=%d", nw)); void'($value$plusargs("NE=%d", ne));
        void'($value$plusargs("GAP=%d", gap)); void'($value$plusargs("BP=%d", bp)); void'($value$plusargs("HOLD=%d", hold));
        $readmemh({dir, "/writes.hex"}, writes);
        $readmemh({dir, "/cmd.hex"}, cmdv);
        $readmemh({dir, "/expect.hex"}, expv);
        #5 aresetn = 1;
        // ---------------- identification, unmapped addresses
        rd(8'h00, v); check(v == 32'h565A_0001, "ID");
        rd(8'h04, v); check(v[7:0] == LANES && v[12:8] == BANK_AW && v[17:13] == ACT_AW && v[22:18] == OUT_AW && v[25:24] == EPI, "CAPS");
        axi_rd(8'h40, v, resp); check(resp == 2'b10, "SLVERR on unmapped read");
        axi_wr(8'h44, 0, resp); check(resp == 2'b10, "SLVERR on unmapped write");
        // ---------------- load, run, interrupt, read back
        load_all();
        wr(8'h20, 32'h3);
        run_qmv(hold != 0);
        rd(8'h24, v); check(v[1:0] == 2'b01, "IRQ_STAT done only");
        rd(8'h0C, v); check(v[9] && v[7:4] == 0 && !v[0] && !v[8], "STATUS done, no error, idle");
        rd(8'h1C, cycles);
        wr(8'h24, 32'h1); @(negedge aclk); check(!irq, "irq cleared by W1C");
        readback(pass_n, fail_n);
        // ---------------- load stream back-pressured while busy; START while busy -> wrapper error
        wr(8'h08, 32'h1);
        @(negedge aclk); ld_tvalid = 1; ld_tuser = 18'h1_0000; repeat (3) @(negedge aclk);
        check(!ld_tready, "load stream back-pressured while busy");
        ld_tvalid = 0;
        wr(8'h08, 32'h1);
        rd(8'h0C, v); check(v[8], "START while busy -> wrapper error");
        while (v[0]) rd(8'h0C, v);
        rd(8'h24, v); check(v[1], "error interrupt for the wrapper error");
        wr(8'h08, 32'h2); repeat (3) @(negedge aclk); wr(8'h24, 32'h3);
        rd(8'h0C, v); check(!v[8] && v[7:4] == 0 && !irq, "CLRERR clears the wrapper error");
        // ---------------- illegal command (rows = 0) -> tile error 2 + error interrupt
        wr(8'h14, 0); wr(8'h08, 32'h1); repeat (4) @(negedge aclk);
        rd(8'h0C, v); check(v[7:4] == 4'd2 && irq, "rows = 0 rejected: err 2 + irq");
        wr(8'h08, 32'h2); repeat (3) @(negedge aclk); wr(8'h24, 32'h3);
        rd(8'h0C, v); check(v[7:4] == 0 && !irq, "CLRERR clears the tile error");
        // ---------------- reset during a QMV, then re-run and read back again
        wr(8'h10, cmdv[0][39:24]); wr(8'h14, cmdv[0][23:8]); wr(8'h08, 32'h1);
        repeat (5) @(negedge aclk);
        aresetn = 0; @(negedge aclk); aresetn = 1; @(negedge aclk);
        rd(8'h0C, v); check(v[0] == 0 && v[7:4] == 0 && !irq, "idle and no error after reset");
        wr(8'h20, 32'h3);
        run_qmv(1'b0);
        readback(ok2, bad2);
        check(ok2 == ne && bad2 == 0, "results identical after reset + re-run");
        $display("RESULT pass=%0d fail=%0d cycles=%0d checks=%0d/%0d", pass_n, fail_n, cycles, chk_ok, chk_n);
        $finish;
    end
    initial begin #50000000 $display("RESULT TIMEOUT"); $finish; end
endmodule
