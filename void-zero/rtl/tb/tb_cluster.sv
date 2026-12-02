// Testbench for vz_cluster: everything goes through the NoC from the host port (node 0).
//   +DIR: packets.hex {dest, type, addr[31:0], data[511:0]} in send order; expect.hex {src, addr[31:0], dot[31:0]};
//   rdbk.hex: words per lane to read back for each tile. +NP +NE +NT.
// Phases: send all packets (writes + one CMD per tile) -> wait for NT DONE packets (err must be 0) -> RDBK each tile ->
// collect RESULT packets -> compare. Also sends one unknown-type packet and one illegal CMD (must answer DONE err=1).
// Prints "RESULT pass= fail= cycles=<total> compute=<first CMD .. last DONE>".
`timescale 1ns/1ps
module tb_cluster #(parameter int EPI = 0);   // EPI != 0: on-tile epilogue, fp32 RESULT per row (H1.2)
    localparam int FW = 556, MAXNT = 8;
    logic clk = 0, rst_n = 0;
    always #1 clk = ~clk;
    logic hv = 0, hr, ev, er; logic [FW-1:0] hf = '0, ef; logic [MAXNT*16-1:0] perr;
    int nt;

    vz_cluster #(.NT(4), .FW(FW), .EPI(EPI)) dut (.clk(clk), .rst_n(rst_n), .host_inj_valid(hv), .host_inj_flit(hf),
        .host_inj_ready(hr), .host_ej_valid(ev), .host_ej_flit(ef), .host_ej_ready(er), .proto_err(perr[4*16-1:0]));

    logic [551:0] pk  [0:65535];
    logic [67:0]  exv [0:65535];
    logic [15:0]  rdn [0:MAXNT-1];
    int n_rd, np, ne, pass_n = 0, fail_n = 0, n_done = 0, n_res = 0, bad_done = 0;
    longint t_first_cmd = -1, t_last_done = 0, cyc = 0;
    logic signed [31:0] got [0:MAXNT*8192-1];        // [tile][lane, word]
    logic               gotv [0:MAXNT*8192-1];
    string dir;

    assign er = 1'b1;                                    // host always accepts
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (ev && er) begin
            if (ef[547:544] == 4'd6) begin
                n_done++; t_last_done = cyc;
                if (ef[3:0] != 0) bad_done++;
            end else if (ef[547:544] == 4'd5) begin
                got[ef[551:548] * 8192 + ef[524:512]] = $signed(ef[31:0]); gotv[ef[551:548] * 8192 + ef[524:512]] = 1; n_res++;
            end
        end
    end

    task automatic send(input logic [3:0] dest, input logic [3:0] typ, input logic [31:0] addr, input logic [511:0] data);
        @(negedge clk);
        hv = 1; hf = '0; hf[FW-1 -: 4] = dest; hf[FW-5 -: 4] = 4'd0; hf[547:544] = typ; hf[543:512] = addr; hf[511:0] = data;
        @(posedge clk); while (!hr) @(posedge clk);
        @(negedge clk); hv = 0;
    endtask

    initial begin
        if (!$value$plusargs("DIR=%s", dir)) dir = ".";
        void'($value$plusargs("NP=%d", np)); void'($value$plusargs("NE=%d", ne)); void'($value$plusargs("NT=%d", nt));
        $readmemh({dir, "/packets.hex"}, pk);
        $readmemh({dir, "/expect.hex"}, exv);
        $readmemh({dir, "/rdbk.hex"}, rdn);
        #5 rst_n = 1;
        for (int i = 0; i < np; i++) begin
            if (pk[i][547:544] == 4'd3 && t_first_cmd < 0) t_first_cmd = cyc;   // note: EPI metadata precedes the CMDs
            send(pk[i][551:548], pk[i][547:544], pk[i][543:512], pk[i][511:0]);
        end
        while (n_done < nt) @(negedge clk);
        // robustness: unknown packet type (consumed, counted) and an illegal opcode (DONE with err 1)
        send(4'd1, 4'd15, 0, '0);
        send(4'd2, 4'd3, 0, 512'(44'h9_0000_0001_01));
        // H1.2: an epilogue-metadata packet that must be dropped and counted at tile 2: with EPI = 0 the type is
        // unknown; with EPI != 0 its address is >= 2^16
        if (EPI == 0) send(4'd2, 4'd8, 0, '0); else send(4'd2, 4'd7, 32'h0001_0000, '0);
        while (n_done < nt + 1) @(negedge clk);
        // read back
        n_rd = 0;
        for (int t = 0; t < nt; t++) begin send(4'(t + 1), 4'd4, 0, 512'(rdn[t])); n_rd += 4 * rdn[t]; end
        while (n_res < n_rd) @(negedge clk);             // 4 lanes per tile, padding words of masked rows included
        for (int i = 0; i < ne; i++) begin
            int k; k = exv[i][67:64] * 8192 + exv[i][44:32];
            if (gotv[k] === 1'b1 && got[k] === $signed(exv[i][31:0])) pass_n++;
            else begin fail_n++; if (fail_n < 10) $display("MISMATCH src=%0d addr=%h", exv[i][67:64], exv[i][63:32]); end
        end
        if (bad_done != 1) $display("PROTO FAIL: %0d DONE packets with error (expected exactly 1)", bad_done);
        if (perr[15:0] != 1) $display("PROTO FAIL: tile 1 protocol error count %0d (expected 1)", perr[15:0]);
        if (perr[31:16] != 1) $display("PROTO FAIL: tile 2 protocol error count %0d (expected 1)", perr[31:16]);
        $display("RESULT pass=%0d fail=%0d cycles=%0d compute=%0d proto=%0d", pass_n,
                 fail_n + (bad_done != 1) + (perr[15:0] != 1) + (perr[31:16] != 1), cyc, t_last_done - t_first_cmd, perr[15:0]);
        $finish;
    end
    initial begin #400000000 $display("RESULT TIMEOUT"); $finish; end
endmodule
