// VOID ZERO RTL — A9: SECDED-protected data memory (one write port, one read port, read latency 1), the shape of the
// engine's SRAM-like data memories. Every K-bit word is stored as its K + R + 1-bit SECDED codeword (rtl/vz_ecc_secded.sv):
// a single flipped bit in a stored word is corrected on read (corrected = 1), two flipped bits are detected
// (uncorrectable = 1, data not trusted). Counters count reads of each kind. Fault injection (verification only):
// f_we XORs f_mask into the stored codeword at f_addr (a soft error in the array); tie f_we = 0 in a design.
// No scrubbing: a corrected word stays wrong in the array until rewritten (stated; a scrub port is future work).
// compile after rtl/vz_ecc_secded.sv (it defines VZ_ECC_R and the codec modules)
module vz_mem_ecc #(
    parameter int K  = 32,
    parameter int AW = 10,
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
    input  logic [N-1:0]  f_mask
);
    logic [N-1:0] mem [0:(1 << AW) - 1];
    logic [N-1:0] wcode, rcode;
    logic         rv;
    vz_ecc_enc #(.K(K)) enc(.data(wd), .code(wcode));
    vz_ecc_dec #(.K(K)) dec(.code(rcode), .data(rd), .corrected(corrected), .uncorrectable(uncorrectable));
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wcode;
        if (f_we && !(we && wa == f_addr)) mem[f_addr] <= mem[f_addr] ^ f_mask;
        if (re) rcode <= mem[ra];
    end
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin rv <= 1'b0; n_corrected <= '0; n_uncorrectable <= '0; end
        else begin
            rv <= re;
            if (rv && corrected)     n_corrected <= n_corrected + 32'd1;
            if (rv && uncorrectable) n_uncorrectable <= n_uncorrectable + 32'd1;
        end
endmodule
