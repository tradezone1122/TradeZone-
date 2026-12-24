// Copy of rtl/tb/tb_qmv_unit.sv with the unit parameters MEM / LANES / BANK_AW / MXF exposed (memory-area study).
// A5 testbench: QMV unit + data memory (behavioural, 1-cycle read) + file-backed AXI weight memory.
//   +MEM=<data memory hex> +DESC=<word address> +OUT=<dump> +EXT=<binary weight image> [+GAP=%]
module tb_qmv_unit_mem #(parameter int MEM = 0, parameter int LANES = 16, parameter int BANK_AW = 12, parameter int MXF = 0);
    localparam int AW = 16, N = 1 << AW;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic start = 0, busy, done; logic [3:0] err; logic [31:0] desc;
    logic mem_we; logic [31:0] mem_wa, mem_wd, mem_ra, mem_rd;
    logic [31:0] araddr; logic [7:0] arlen; logic [2:0] arsize; logic [1:0] arburst, rresp; logic arvalid, arready, rlast, rvalid, rready;
    logic [255:0] rdata; logic [31:0] n_beats, max_out, tcyc;
    vz_qmv_unit #(.MEM(MEM), .LANES(LANES), .BANK_AW(BANK_AW), .MXF(MXF)) dut(.clk(clk), .rst_n(rst_n), .start(start), .desc(desc), .busy(busy), .done(done), .err(err),
        .mem_we(mem_we), .mem_wa(mem_wa), .mem_wd(mem_wd), .mem_ra(mem_ra), .mem_rd(mem_rd), .m_araddr(araddr),
        .m_arlen(arlen), .m_arsize(arsize), .m_arburst(arburst), .m_arvalid(arvalid), .m_arready(arready), .m_rdata(rdata),
        .m_rresp(rresp), .m_rlast(rlast), .m_rvalid(rvalid), .m_rready(rready), .n_beats(n_beats),
        .max_outstanding(max_out), .tile_cycles(tcyc), .tst_i(16'd0), .tst_o());
    axi_mem_file #(.DW(256)) ext(.clk(clk), .rst_n(rst_n), .araddr(araddr), .arlen(arlen), .arvalid(arvalid),
        .arready(arready), .rdata(rdata), .rresp(rresp), .rlast(rlast), .rvalid(rvalid), .rready(rready));
    logic [31:0] mem [0:N-1];
    always @(posedge clk) begin mem_rd <= mem[mem_ra[AW-1:0]]; if (mem_we) mem[mem_wa[AW-1:0]] <= mem_wd; end
    integer f, j, cyc, nd, d;
    string memf, outf;
    initial begin
        if (!$value$plusargs("MEM=%s", memf) || !$value$plusargs("OUT=%s", outf) || !$value$plusargs("NDESC=%d", nd)) $fatal(1, "args");
        $readmemh(memf, mem);
        #12 rst_n = 1;
        for (d = 0; d < nd; d++) begin
            if (!$value$plusargs($sformatf("D%0d=%%d", d), desc)) $fatal(1, "desc");
            @(negedge clk); cyc = 0; start = 1; @(negedge clk); start = 0;
            while (!done) begin @(negedge clk); cyc = cyc + 1; end
            $display("QMV %0d err=%0d cycles=%0d beats=%0d max_outstanding=%0d tile_cycles=%0d", d, err, cyc, n_beats,
                     max_out, tcyc);
        end
        f = $fopen(outf, "w");
        for (j = 0; j < N; j++) $fdisplay(f, "%08h", mem[j]);
        $fclose(f);
        $finish;
    end
endmodule
