// Testbench for vz_tile with the on-tile epilogue (EPI = 1). Vectors from tools/vz_hdl.py tile --epi / random --epi:
//   +DIR=<dir>  writes.hex {sel[3:0] (bit0 wr_sel, bit1 wr_meta), addr[15:0], data[511:0]}   cmd.hex {op, wbase, rows, groups}
//               expect.hex {addr[15:0], fp32 bits[31:0]} (one value per row, bit-exact)     +NW=<writes> +NE=<expected>
// Afterwards a fixed list of error / protocol checks runs. Prints "RESULT pass=<n> fail=<n> cycles=<n> errtests=<ok>/<n>".
`timescale 1ns/1ps
module tb_tile_epi;
    localparam int LANES = 4, BANK_AW = 11, ACT_AW = 6, OUT_AW = 10;
    logic clk = 0, rst_n = 0;
    always #1 clk = ~clk;

    logic wr_valid = 0, wr_sel = 0, wr_meta = 0; logic [15:0] wr_addr = 0; logic [511:0] wr_data = 0;
    logic cmd_valid = 0, cmd_ready; logic [3:0] cmd_op = 0; logic [15:0] cmd_wbase = 0, cmd_rows = 0; logic [7:0] cmd_groups = 0;
    logic busy, done; logic [3:0] err_code; logic [31:0] perf_cycles;
    logic [15:0] rd_addr = 0; logic signed [31:0] rd_data;

    vz_tile #(.EPI(1), .LANES(LANES), .BANK_AW(BANK_AW), .ACT_AW(ACT_AW), .OUT_AW(OUT_AW)) dut (.*);

    logic [531:0] writes [0:16383];
    logic [43:0]  cmdv   [0:0];
    logic [47:0]  expv   [0:16383];
    int nw, ne, pass_n = 0, fail_n = 0, err_ok = 0, err_n = 0;
    string dir;

    task automatic issue(input logic [3:0] op, input logic [15:0] wb, input logic [15:0] rows, input logic [7:0] gr);
        @(negedge clk);
        while (!cmd_ready) @(negedge clk);
        cmd_valid = 1; cmd_op = op; cmd_wbase = wb; cmd_rows = rows; cmd_groups = gr;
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

    initial begin
        if (!$value$plusargs("DIR=%s", dir)) dir = ".";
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
        @(negedge clk);
        // ---------------- read back and compare
        for (int i = 0; i < ne; i++) begin
            rd_addr = expv[i][47:32];
            @(negedge clk); @(negedge clk);
            if (rd_data === $signed(expv[i][31:0])) pass_n++;
            else begin
                fail_n++;
                if (fail_n < 10) $display("MISMATCH addr=%h got=%h expected=%h", rd_addr, rd_data, expv[i][31:0]);
            end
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
        $display("RESULT pass=%0d fail=%0d cycles=%0d errtests=%0d/%0d", pass_n, fail_n, perf_cycles, err_ok, err_n);
        $finish;
    end
    initial begin #50000000 $display("RESULT TIMEOUT"); $finish; end
endmodule
