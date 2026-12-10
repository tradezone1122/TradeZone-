// VOID ZERO RTL — A9: SECDED-protected data memory (one write port, one read port, read latency 1), the shape of the
// engine's SRAM-like data memories. Every K-bit word is stored as its K + R + 1-bit SECDED codeword (rtl/vz_ecc_secded.sv):
// a single flipped bit in a stored word is corrected on read (corrected = 1), two flipped bits are detected
// (uncorrectable = 1, data not trusted). Counters count reads of each kind. Fault injection (verification only):
// f_we XORs f_mask into the stored codeword at f_addr (a soft error in the array); tie f_we = 0 in a design.
// SCRUB = 0 (default, unchanged): no scrubbing, a corrected word stays wrong in the array until rewritten.
// SCRUB = 1: (a) write-back - a read that needed a correction writes the corrected codeword back the next cycle;
// (b) patrol - on every cycle with re = 0 the read port reads the next address of a sweeping pointer, and a correctable
// error found there is written back too. A write-back uses the single write port only when we = 0 (a host write wins;
// the word is fixed on a later pass) and is cancelled when that word was written since it was read (no stale data).
// Uncorrectable words are never written back. rd / corrected / uncorrectable also reflect patrol reads (the read port
// is shared), so a user samples them only the cycle after its own re; counters count re reads only; n_scrubbed counts
// write-backs. A single-bit error is removed within one patrol sweep (2**AW idle cycles), so two flips in the same word
// at different times are corrected instead of becoming uncorrectable (tests/test_rtl_mem_ecc.py).
// compile after rtl/vz_ecc_secded.sv (it defines VZ_ECC_R and the codec modules)
module vz_mem_ecc #(
    parameter int K  = 32,
    parameter int AW = 10,
    parameter int SCRUB = 0,
    parameter int R  = `VZ_ECC_R(K),
    parameter int N  = K + R + 1
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic [AW-1:0] wa,
    input  logic [K-1:0]  wd,
    input  logic          re,                   // read enable (counters count enabled reads only)
    input  logic [AW-1:0] ra,
    output logic [K-1:0]  rd,
    output logic          corrected,
    output logic          uncorrectable,
    output logic [31:0]   n_corrected,
    output logic [31:0]   n_uncorrectable,
    input  logic          f_we,
    input  logic [AW-1:0] f_addr,
    input  logic [N-1:0]  f_mask,
    output logic [31:0]   n_scrubbed
);
    logic [N-1:0] mem [0:(1 << AW) - 1];
    logic [N-1:0] wcode, rcode, scode;
    logic         rv, pv, stale;
    logic [AW-1:0] rq, sp;
    vz_ecc_enc #(.K(K)) enc(.data(wd), .code(wcode));
    vz_ecc_dec #(.K(K)) dec(.code(rcode), .data(rd), .corrected(corrected), .uncorrectable(uncorrectable));
    vz_ecc_enc #(.K(K)) senc(.data(rd), .code(scode));                           // re-encoded corrected word
    wire           pre = (SCRUB != 0) && !re;                                     // patrol read on a free read port
    wire [AW-1:0]  rax = re ? ra : sp;
    wire           wb  = (SCRUB != 0) && (rv || pv) && corrected && !stale && !we;
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wcode;
        else if (wb) mem[rq] <= scode ^ ((f_we && f_addr == rq) ? f_mask : '0);      // a soft error can hit it at once
        if (f_we && !(we && wa == f_addr) && !(wb && rq == f_addr)) mem[f_addr] <= mem[f_addr] ^ f_mask;
        if (re || pre) rcode <= mem[rax];
        rq <= rax;
        stale <= we && wa == rax;                                                 // word rewritten while being read
    end
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin rv <= 1'b0; pv <= 1'b0; sp <= '0; n_corrected <= '0; n_uncorrectable <= '0; n_scrubbed <= '0; end
        else begin
            rv <= re;
            pv <= pre;
            if (pre) sp <= sp + 1'b1;
            if (wb) n_scrubbed <= n_scrubbed + 32'd1;
            if (rv && corrected)     n_corrected <= n_corrected + 32'd1;
            if (rv && uncorrectable) n_uncorrectable <= n_uncorrectable + 32'd1;
        end
endmodule
