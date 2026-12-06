// A9 formal harness: SECDED properties for ALL data words and ALL one / two bit error positions (combinational, SAT).
module fv_ecc #(parameter int K = 64) (
    input logic [K-1:0] data,
    input logic [`VZ_ECC_R(K)+K:0] m1, m2,   // error masks (free; each one-hot = one flipped bit, any position)
    input logic [1:0]   nerr                  // 0, 1 or 2 flipped bits
);
    localparam int R = `VZ_ECC_R(K);
    localparam int N = K + R + 1;
    logic [N-1:0] code, bad, e1, e2;
    logic [K-1:0] q;
    logic corr, unc;
    vz_ecc_enc #(.K(K)) enc (.data(data), .code(code));
    assign e1 = (nerr >= 1) ? m1 : '0;
    assign e2 = (nerr == 2) ? m2 : '0;
    assign bad = code ^ e1 ^ e2;
    vz_ecc_dec #(.K(K)) dec (.code(bad), .data(q), .corrected(corr), .uncorrectable(unc));
    always_comb begin
        assume ($onehot(m1) && $onehot(m2) && m1 != m2 && nerr <= 2);
        if (nerr == 0) assert (q == data && !corr && !unc);
        if (nerr == 1) assert (q == data && corr && !unc);
        if (nerr == 2) assert (unc && !corr);
    end
endmodule
