// VOID ZERO — A9 reliability: SECDED (single-error-correct, double-error-detect) Hamming code, any data width K.
//
// Codeword = K data bits + R Hamming check bits + 1 overall parity bit (K = 64 -> 72 bits, the standard (72,64) cost
// of 12.5 %; K = 32 -> 39; K = 256 -> 266).  Positions 1..K+R: check bits at powers of two, data in the rest
// (classic Hamming layout); bit 0 of the codeword vector is the overall parity over all other bits.
//
//   vz_ecc_enc : data -> codeword (combinational)
//   vz_ecc_dec : codeword -> data, corrected (exactly one bit flipped, now repaired), uncorrectable (two bits flipped,
//                or a syndrome outside the codeword); data is passed through unchanged when uncorrectable.
//
// Proven (rtl/formal/fv_ecc.ys, Yosys SAT over ALL data words and ALL error positions): no error -> data out == data in,
// no flags; any one flipped bit -> data out == data in, corrected = 1, uncorrectable = 0; any two flipped bits ->
// uncorrectable = 1 (never silently mis-corrected).  Used by vz_link_ecc.sv (mesh links) and for SRAM words.
`define VZ_ECC_R(K) ($clog2((K) + 1 + $clog2((K) + 1)))   // smallest R with 2^R >= K + R + 1 (checked K = 2 .. 4096)

module vz_ecc_enc #(
    parameter int K = 64,
    parameter int R = `VZ_ECC_R(K),
    parameter int N = K + R + 1
) (
    input  logic [K-1:0] data,
    output logic [N-1:0] code
);
    always_comb begin
        logic [N-1:0] c;
        int d;
        c = '0;
        d = 0;
        for (int p = 1; p < N; p++)                       // data into the non-power-of-two positions
            if ((p & (p - 1)) != 0) begin
                c[p] = data[d];
                d++;
            end
        for (int i = 0; i < R; i++) begin                 // check bit 2^i = XOR of the positions with bit i set
            logic x;
            x = 1'b0;
            for (int p = 1; p < N; p++)
                if (((p >> i) & 1) != 0 && p != (1 << i)) x ^= c[p];
            c[1 << i] = x;
        end
        c[0] = ^c[N-1:1];                                 // overall parity
        code = c;
    end
endmodule

module vz_ecc_dec #(
    parameter int K = 64,
    parameter int R = `VZ_ECC_R(K),
    parameter int N = K + R + 1
) (
    input  logic [N-1:0] code,
    output logic [K-1:0] data,
    output logic         corrected,
    output logic         uncorrectable
);
    always_comb begin
        logic [R-1:0] s;
        logic         pe;
        logic [N-1:0] c;
        int d;
        s = '0;
        for (int i = 0; i < R; i++) begin
            logic x;
            x = 1'b0;
            for (int p = 1; p < N; p++)
                if (((p >> i) & 1) != 0) x ^= code[p];
            s[i] = x;
        end
        pe = ^code;                                       // 1 = an odd number of bits flipped
        c = code;
        corrected = 1'b0;
        uncorrectable = 1'b0;
        if (pe) begin
            if ({{(32 - R){1'b0}}, s} < N) begin                        // single error at position s (s = 0: the parity bit itself)
                c[s] = ~c[s];
                corrected = 1'b1;
            end else
                uncorrectable = 1'b1;                     // syndrome outside the word: >= 3 errors
        end else if (s != '0)
            uncorrectable = 1'b1;                         // even number of errors (two): detected, not corrected
        data = '0;
        d = 0;
        for (int p = 1; p < N; p++)
            if ((p & (p - 1)) != 0) begin
                data[d] = c[p];
                d++;
            end
    end
endmodule
