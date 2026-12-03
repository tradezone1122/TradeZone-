// VOID ZERO RTL — A5: correctly rounded fp32 division and float -> int rounding (included inside a module body).
// Used by the activation quantiser of rtl/vz_qmv_unit.sv, which must reproduce src/vz_qgemm.c quant_act exactly:
//   s = mx / 127.f ; inv = 1.f / s ; q = lrintf(x * inv)   (IEEE division, round to nearest even)
// fp_div: round to nearest even; flush-to-zero like rtl/vz_fp32.svh (subnormal inputs = 0, subnormal results -> 0);
//   x/0 = Inf (x finite nonzero), 0/0, Inf/Inf, NaN -> NaN (0x7FC00000). Combinational long division (no timing claim;
//   a real implementation iterates it over ~26 cycles — it is used once per 64 activations).
// f2i_rne: nearest integer, ties to even (lrintf in the default rounding mode), for |x| < 2^30.

function automatic logic [31:0] fp_div(input logic [31:0] a, input logic [31:0] b);
    logic        s;
    logic [7:0]  ea, eb;
    logic [23:0] ma, mb;
    logic [49:0] num;
    logic [25:0] q;
    logic [23:0] rem;
    logic [24:0] mant;
    logic signed [10:0] e;
    logic        g, st, up;
    logic [31:0] r;
    s  = a[31] ^ b[31];
    ea = a[30:23]; eb = b[30:23];
    if ((ea == 8'hFF && a[22:0] != 0) || (eb == 8'hFF && b[22:0] != 0)) r = 32'h7FC00000;
    else if (ea == 8'hFF) r = (eb == 8'hFF) ? 32'h7FC00000 : {s, 8'hFF, 23'b0};
    else if (eb == 8'hFF) r = {s, 31'b0};
    else if (eb == 8'd0) r = (ea == 8'd0) ? 32'h7FC00000 : {s, 8'hFF, 23'b0};
    else if (ea == 8'd0) r = {s, 31'b0};
    else begin
        ma = {1'b1, a[22:0]};
        mb = {1'b1, b[22:0]};
        e  = 11'(ea) - 11'(eb) + 11'sd127;
        num = 50'(ma) << 25;
        if (ma < mb) begin num = 50'(ma) << 26; e = e - 11'sd1; end
        // num / mb in [2^25, 2^26) after the >= normalisation: q[25] = 1
        q   = 26'(num / 50'(mb));
        rem = 24'(num % 50'(mb));
        g   = q[1];
        st  = q[0] | (rem != 24'd0);
        mant = {1'b0, q[25:2]};
        up  = g & (st | mant[0]);
        mant = mant + 25'(up);
        if (mant[24]) begin mant = mant >> 1; e = e + 11'sd1; end
        if (e >= 11'sd255)    r = {s, 8'hFF, 23'b0};
        else if (e <= 11'sd0) r = {s, 31'b0};
        else                  r = {s, e[7:0], mant[22:0]};
    end
    fp_div = r;
endfunction

function automatic logic signed [31:0] f2i_rne(input logic [31:0] x);
    logic [7:0]  ex;
    logic [23:0] m;
    logic signed [10:0] e;
    logic [31:0] ip, rem, half;
    logic [5:0]  sh;
    logic signed [31:0] v;
    ex = x[30:23];
    m  = {1'b1, x[22:0]};
    e  = 11'(ex) - 11'sd127;
    if (ex == 8'd0) v = 0;
    else if (e >= 11'sd23) v = 32'(m) << (e - 11'sd23);
    else if (e < -11'sd2) v = 0;                               // |x| < 0.25
    else begin
        sh   = 6'(11'sd23 - e);                                // 1 .. 25
        ip   = 32'(m) >> sh;
        rem  = 32'(m) & ((32'd1 << sh) - 32'd1);
        half = 32'd1 << (sh - 6'd1);
        v    = $signed(ip + 32'((rem > half) || (rem == half && ip[0])));
    end
    f2i_rne = x[31] ? -v : v;
endfunction
