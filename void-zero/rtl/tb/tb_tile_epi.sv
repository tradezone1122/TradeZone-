// Testbench for vz_tile with the on-tile epilogue (EPI = 1). Vectors from tools/vz_hdl.py tile --epi / random --epi:
//   +DIR=<dir>  writes.hex {sel[3:0] (bit0 wr_sel, bit1 wr_meta), addr[15:0], data[511:0]}   cmd.hex {op, wbase, rows, groups}
//               expect.hex {addr[15:0], fp32 bits[31:0]} (one value per row, bit-exact)     +NW=<writes> +NE=<expected>
// Afterwards a fixed list of error / protocol checks runs. Prints "RESULT pass=<n> fail=<n> cycles=<n> errtests=<ok>/<n>".
// H1.1: parameter EPI (1 = vz_epi_lane, 2 = pipelined vz_epi_pipe; iverilog -P tb_tile_epi.EPI=2).
//   +STALL=<pct> (0..99) asserts the tile's stall input on a random <pct>% of cycles (seed +SEED=<n>) for the whole run;
//   +RSTTEST=1 adds a reset in the middle of a running QMV: afterwards the tile must be idle with no error, and a
//   re-issued QMV must reproduce every expected value (memories are not cleared by reset). Counted in errtests.
`timescale 1ns/1ps
module tb_tile_epi #(parameter int EPI = 1);
    localparam int LANES = 4, BANK_AW = 11, ACT_AW = 6, OUT_AW = 10;
    logic clk = 0, rst_n = 0, stall = 0;
    int stall_pct = 0, seed = 1, rsttest = 0, stalled = 0, stalled_main = 0; logic [31:0] main_cycles;
    always #1 clk = ~clk;

    logic wr_valid = 0, wr_sel = 0, wr_meta = 0; logic [15:0] wr_addr = 0; logic [511:0] wr_data = 0; logic [3:0] wr_n = 0;
    logic cmd_valid = 0, cmd_ready; logic [3:0] cmd_op = 0; logic [15:0] cmd_wbase = 0, cmd_rows = 0; logic [7:0] cmd_groups = 0;
    logic busy, done; logic [3:0] err_code; logic [31:0] perf_cycles;
    logic [15:0] rd_addr = 0; logic signed [31:0] rd_data;

    vz_tile #(.EPI(EPI), .LANES(LANES), .BANK_AW(BANK_AW), .ACT_AW(ACT_AW), .OUT_AW(OUT_AW)) dut (.*, .tst_i(16'd0), .tst_o());

    logic [531:0] writes [0:16383];
    logic [43:0]  cmdv   [0:0];
    logic [47:0]  expv   [0:16383];
    int nw, ne, pass_n = 0, fail_n = 0, err_ok = 0, err_n = 0;
    string dir;

    task automatic issue(input logic [3:0] op, input logic [15:0] wb, input logic [15:0] rows, input logic [7:0] gr);
        // valid is held until the tile accepts it at a rising edge (cmd_ready can drop while the tile is stalled)
        logic acc;
        @(negedge clk);
        cmd_valid = 1; cmd_op = op; cmd_wbase = wb; cmd_rows = rows; cmd_groups = gr;
        do begin @(posedge clk); acc = cmd_ready; end while (!acc);
        @(negedge clk); cmd_valid = 0;
    endtask

    task automatic expect_err(input logic [3:0] code, input string what);
        err_n++;
        @(negedge clk);
        if (err_code == code) err_ok++;
        else $display("ERRTEST FAIL %s: err_code=%0d expected %0d", what, err_code, code);
        issue(4'd2, 0, 0, 0);                    // OP_CLRERR
        @(negedge clk);
        if (err_code != 0) $display("ERRTEST FAIL clear after %s", what);
    endtask

    always @(negedge clk) begin
        stall = (stall_pct > 0) && (($urandom % 100) < stall_pct);
        if (stall && busy) stalled++;
    end

    task automatic readback(output int ok, output int bad);
        ok = 0; bad = 0;
        for (int i = 0; i < ne; i++) begin
            rd_addr = expv[i][47:32];
            @(negedge clk); @(negedge clk);
            if (rd_data === $signed(expv[i][31:0])) ok++;
            else begin
                bad++;
                if (bad < 10) $display("MISMATCH addr=%h got=%h expected=%h", rd_addr, rd_data, expv[i][31:0]);
            end
        end
    endtask

    initial begin
        int ok2, bad2;
        if (!$value$plusargs("DIR=%s", dir)) dir = ".";
        if ($value$plusargs("SEED=%d", seed)) void'($urandom(seed));
        if (!$value$plusargs("STALL=%d", stall_pct)) stall_pct = 0;
        if (!$value$plusargs("RSTTEST=%d", rsttest)) rsttest = 0;
        if (!$value$plusargs("NW=%d", nw)) nw = 0;
        if (!$value$plusargs("NE=%d", ne)) ne = 0;
        $readmemh({dir, "/writes.hex"}, writes);
        $readmemh({dir, "/cmd.hex"}, cmdv);
        $readmemh({dir, "/expect.hex"}, expv);
        #5 rst_n = 1;
        // ---------------- DMA writes
        for (int i = 0; i < nw; i++) begin
            @(negedge clk);
            wr_valid = 1; wr_sel = writes[i][528]; wr_meta = writes[i][529]; wr_addr = writes[i][527:512]; wr_data = writes[i][511:0];
        end
        @(negedge clk); wr_valid = 0; wr_meta = 0;
        if (err_code != 0) $display("unexpected err_code %0d after writes", err_code);
        // ---------------- QMV
        issue(cmdv[0][43:40], cmdv[0][39:24], cmdv[0][23:8], cmdv[0][7:0]);
        @(negedge clk);
        if (err_code != 0) begin
            $display("RESULT rejected err=%0d pass=0 fail=%0d cycles=0 errtests=0/0", err_code, ne);
            $finish;
        end
        while (!done) @(negedge clk);
        stalled_main = stalled;                      // stalled busy cycles of the main QMV only (= perf_cycles window)
        main_cycles = perf_cycles;
        @(negedge clk);
        // ---------------- read back and compare
        readback(pass_n, fail_n);
        $display("STALLED cycles=%0d", stalled_main);
        // ---------------- reset in the middle of a running QMV
        if (rsttest != 0) begin
            issue(cmdv[0][43:40], cmdv[0][39:24], cmdv[0][23:8], cmdv[0][7:0]);
            repeat (7) @(negedge clk);
            err_n++;
            if (!busy) $display("ERRTEST FAIL reset test: QMV finished before the reset");
            rst_n = 0; @(negedge clk); rst_n = 1; @(negedge clk);
            if (!busy && err_code == 0 && !done && cmd_ready | stall) err_ok++;
            else $display("ERRTEST FAIL reset: busy=%0d err=%0d done=%0d", busy, err_code, done);
            issue(cmdv[0][43:40], cmdv[0][39:24], cmdv[0][23:8], cmdv[0][7:0]);
            while (!done) @(negedge clk);
            @(negedge clk);
            readback(ok2, bad2);
            err_n++;
            if (ok2 == ne && bad2 == 0) err_ok++; else $display("ERRTEST FAIL after reset: %0d/%0d", ok2, ne);
        end
        // ---------------- error / protocol checks (bounds-safe hardware behaviour)
        issue(4'd9, 0, 1, 1);                            expect_err(4'd1, "illegal opcode");
        issue(4'd1, 0, 0, 1);                            expect_err(4'd2, "zero rows");
        issue(4'd1, 0, 4, 0);                            expect_err(4'd2, "zero groups");
        issue(4'd1, 0, 4, 8'(2**ACT_AW + 1));            expect_err(4'd3, "groups > activation buffer");
        issue(4'd1, 16'(2**BANK_AW - 1), 8, 2);          expect_err(4'd4, "weight window outside the bank");
        issue(4'd1, 0, 16'(LANES * 2**OUT_AW + 1), 1);   expect_err(4'd5, "rows exceed the result buffer");
        @(negedge clk); wr_valid = 1; wr_sel = 0; wr_addr = 16'hFFFF; @(negedge clk); wr_valid = 0;
                                                         expect_err(4'd7, "write outside the bank");
        @(negedge clk); wr_valid = 1; wr_sel = 1; wr_addr = 16'(2**ACT_AW); @(negedge clk); wr_valid = 0;
                                                         expect_err(4'd7, "write outside the activation buffer");
        // write while busy: start a legal QMV (reuses the loaded data), write during it, result must be unchanged
        issue(cmdv[0][43:40], cmdv[0][39:24], cmdv[0][23:8], cmdv[0][7:0]);
        wr_valid = 1; wr_sel = 1; wr_addr = 0; wr_data = '1; @(negedge clk); wr_valid = 0;
        while (!done) @(negedge clk);
        expect_err(4'd6, "write while busy");
        rd_addr = expv[0][47:32]; @(negedge clk); @(negedge clk);
        err_n++; if (rd_data === $signed(expv[0][31:0])) err_ok++; else $display("ERRTEST FAIL busy write corrupted data");
        $display("RESULT pass=%0d fail=%0d cycles=%0d errtests=%0d/%0d", pass_n, fail_n, main_cycles, err_ok, err_n);
        $finish;
    end
    initial begin #50000000 $display("RESULT TIMEOUT"); $finish; end
endmodule
