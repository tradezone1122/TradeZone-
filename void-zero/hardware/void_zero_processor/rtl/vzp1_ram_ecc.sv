// VZP-1 — SECDED-protected single-port data RAM in an IHP SRAM macro (vz_sram_1p: 2**AW x (K + R + 1) bits; VZP-1:
// 1024 x 39 in one RM_IHPSG13_1P_1024x64 macro). Same codec as rtl/vz_mem_ecc.sv (rtl/vz_ecc_secded.sv, reused, not
// changed); a separate module because the macro has ONE port: rtl/vz_mem_ecc.sv reads and writes in the same cycle
// (its patrol scrubber reads while the host writes), which a single-port macro cannot do.
// Rules: at most one of we / re per cycle (the SoC interconnect issues one access at a time; a sub-word store is a read
//   cycle followed by a write cycle). rd / corrected / uncorrectable are valid in the cycle after re only (macro output
//   is undefined otherwise) - the same contract the SoC already follows for vz_mem_ecc.
// Scrubbing (SCRUB = 1): write-back of a corrected word in the next free cycle (cancelled if the word was written
//   meanwhile; uncorrectable words never written back); patrol reads of a sweeping pointer in cycles where the port is
//   free (no re, no we, no write-back). n_scrubbed counts write-backs.
// MBIST: tst_i / tst_o of vz_sram_1p (VZP-1 MBIST group "cpu RAM"). Fault injection for tests: by hierarchical
//   access to the macro model (rtl/sram/ihp_sram_models.sv mem / stuck_*), not through ports.
// compile after rtl/vz_ecc_secded.sv
module vzp1_ram_ecc #(
    parameter int K  = 32,
    parameter int AW = 10,
    parameter int SCRUB = 1,
    parameter int R  = `VZ_ECC_R(K),
    parameter int N  = K + R + 1
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic          re,
    input  logic [AW-1:0] addr,
    input  logic [K-1:0]  wd,
    output logic [K-1:0]  rd,
    output logic          corrected,
    output logic          uncorrectable,
    output logic [31:0]   n_corrected,
    output logic [31:0]   n_uncorrectable,
    output logic [31:0]   n_scrubbed,
    input  logic [15:0]   tst_i,
    output logic          tst_o
);
    logic [N-1:0] wcode, rcode, scode, din;
    logic         rv, pv, wbp, stale, pre, wb, m_en, m_we;
    logic [AW-1:0] rq, sp, ma;
    vz_ecc_enc #(.K(K)) enc(.data(wd), .code(wcode));
    vz_ecc_dec #(.K(K)) dec(.code(rcode), .data(rd), .corrected(corrected), .uncorrectable(uncorrectable));
    vz_ecc_enc #(.K(K)) senc(.data(rd), .code(scode));
    // write-back pending: a corrected read (host or patrol) in the previous cycle, word not rewritten since
    assign wbp = (SCRUB != 0) && (rv || pv) && corrected && !uncorrectable && !stale;
    assign wb  = wbp && !we && !re;
    assign pre = (SCRUB != 0) && !we && !re && !wb;
    assign m_en = we || re || wb || pre;
    assign m_we = we || wb;
    assign ma   = we || re ? addr : wb ? rq : sp;
    assign din  = we ? wcode : scode;
    vz_sram_1p #(.DEPTH(1 << AW), .WIDTH(N)) u_mem(.clk, .en(m_en), .we(m_we), .addr(ma), .din, .bm('1), .dout(rcode),
        .tst_i, .tst_o);
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            rv <= 1'b0; pv <= 1'b0; sp <= '0; rq <= '0; stale <= 1'b0;
            n_corrected <= '0; n_uncorrectable <= '0; n_scrubbed <= '0;
        end else begin
            rv <= re; pv <= pre;
            if (re || pre) rq <= ma;
            // a pending write-back that loses the port is dropped (the patrol finds the word again on its next pass)
            stale <= 1'b0;
            if (pre) sp <= sp + 1'b1;
            if (wb) n_scrubbed <= n_scrubbed + 32'd1;
            if (rv && corrected)     n_corrected <= n_corrected + 32'd1;
            if (rv && uncorrectable) n_uncorrectable <= n_uncorrectable + 32'd1;
        end
endmodule
