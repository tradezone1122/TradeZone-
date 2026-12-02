// VOID ZERO RTL — IEEE-754 binary32 arithmetic for the tile epilogue (included inside a module body).
// Semantics (documented, mirrored bit-for-bit by tools/vz_hdl.py fp_* reference):
//   * round to nearest, ties to even;
//   * flush-to-zero: subnormal inputs are treated as signed zero, results below 2^-126 become signed zero;
//   * overflow gives a signed infinity; Inf/NaN inputs give NaN (0x7FC00000) — they do not occur in the epilogue;
//   * i2f is exact for |x| < 2^24 (tile dots are |dot| <= 121920 < 2^17);
//   * f16_to_f32 is exact for every finite binary16 value (subnormals included).
// No timing claims: these are combinational functions; a real implementation would pipeline them.

function automatic logic [31:0] f16_to_f32(input logic [15:0] h);
    logic [31:0] r;
    logic [9:0]  m;
    integer      p;
    r = {h[15], 31'b0};
    m = h[9:0];
    if (h[14:10] == 5'd31)
        r = {h[15], 8'hFF, (m != 0) ? 23'h400000 : 23'h0};
    else if (h[14:10] != 0)
        r = {h[15], 8'(32'(h[14:10]) - 15 + 127), m, 13'b0};
    else if (m != 0) begin
        p = 0;
        for (int i = 0; i < 10; i++) if (m[i]) p = i;                 // leading one
        r = {h[15], 8'(p - 24 + 127), 23'((32'(m) << (23 - p)) & 32'h7FFFFF)};
    end
    f16_to_f32 = r;
endfunction

function automatic logic [31:0] i2f(input logic signed [31:0] x);
    logic [31:0] a, r;
    integer      p;
    a = x[31] ? 32'(-x) : 32'(x);
    r = 32'b0;
    if (a != 0) begin
        p = 0;
        for (int i = 0; i < 24; i++) if (a[i]) p = i;
        r = {x[31], 8'(p + 127), 23'((a << (23 - p)) & 32'h7FFFFF)};
    end
    i2f = r;
endfunction

function automatic logic [31:0] fp_mul(input logic [31:0] a, input logic [31:0] b);
    logic        s, gd, st;
    logic [47:0] p;
    logic [23:0] m;
    logic [24:0] mr;
    integer      e;
    logic [31:0] r;
    s = a[31] ^ b[31];
    if (a[30:23] == 8'hFF || b[30:23] == 8'hFF) r = 32'h7FC00000;
    else if (a[30:23] == 0 || b[30:23] == 0) r = {s, 31'b0};
    else begin
        p = 48'({1'b1, a[22:0]}) * 48'({1'b1, b[22:0]});
        e = 32'(a[30:23]) + 32'(b[30:23]) - 127;
        if (p[47]) begin m = p[47:24]; gd = p[23]; st = |p[22:0]; e = e + 1; end
        else       begin m = p[46:23]; gd = p[22]; st = |p[21:0]; end
        mr = {1'b0, m} + {24'b0, gd & (st | m[0])};
        if (mr[24]) begin mr = mr >> 1; e = e + 1; end
        if (e >= 255)    r = {s, 8'hFF, 23'b0};
        else if (e <= 0) r = {s, 31'b0};
        else             r = {s, 8'(e), mr[22:0]};
    end
    fp_mul = r;
endfunction

function automatic logic [31:0] fp_add(input logic [31:0] a_in, input logic [31:0] b_in);
    // synthesis-friendly form: fixed-width barrel shifts and a priority encoder (no data-dependent loop bounds)
    logic [31:0] a, b, r;
    logic [26:0] ma, mb, mask;     // 1.23 mantissa + guard, round, sticky
    logic [27:0] x;
    logic [24:0] mr;
    logic [7:0]  d8;
    logic [4:0]  dsh, lz;
    logic signed [10:0] e;
    logic        s, st, zero;
    // flush subnormal inputs
    a = (a_in[30:23] == 0) ? {a_in[31], 31'b0} : a_in;
    b = (b_in[30:23] == 0) ? {b_in[31], 31'b0} : b_in;
    if (b[30:0] > a[30:0]) begin r = a; a = b; b = r; end          // |a| >= |b|
    s    = a[31];
    e    = 11'(a[30:23]);
    d8   = a[30:23] - b[30:23];
    dsh  = (d8 >= 8'd27) ? 5'd26 : d8[4:0];
    ma   = {1'b1, a[22:0], 3'b0};
    mb   = {1'b1, b[22:0], 3'b0};
    mask = (27'd1 << dsh) - 27'd1;
    st   = |(mb & mask);
    if (d8 >= 8'd27) mb = 27'd1;                                    // only the sticky bit survives
    else             mb = (mb >> dsh) | {26'b0, st};
    zero = 1'b0;
    lz   = 5'd0;
    if (a[31] == b[31]) begin
        x = {1'b0, ma} + {1'b0, mb};
        if (x[27]) begin x = (x >> 1) | {27'b0, x[0]}; e = e + 11'sd1; end
    end else begin
        x = {1'b0, ma} - {1'b0, mb};
        zero = (x == 28'd0);
        for (int i = 0; i < 27; i++) if (x[i]) lz = 5'(26 - i);      // leading zeros above bit 26 (last = highest bit)
        x = x << lz;
        e = e - 11'(lz);
    end
    mr = {1'b0, x[26:3]} + {24'b0, x[2] & (x[1] | x[0] | x[3])};
    if (mr[24]) begin mr = mr >> 1; e = e + 11'sd1; end
    if (a[30:23] == 8'hFF || b[30:23] == 8'hFF) r = 32'h7FC00000;
    else if (a[30:0] == 0 && b[30:0] == 0)      r = {a[31] & b[31], 31'b0};
    else if (b[30:0] == 0)                      r = a;            // |a| >= |b|, so a is the non-zero one
    else if (zero)                              r = 32'b0;        // exact cancellation -> +0
    else if (e >= 11'sd255)                     r = {s, 8'hFF, 23'b0};
    else if (e <= 11'sd0)                       r = {s, 31'b0};
    else                                        r = {s, e[7:0], mr[22:0]};
    fp_add = r;
endfunction

// ---------------------------------------------------------------------------------------------------------------
// H1.1: fp_add split into three pipeline stages (same arithmetic as fp_add, partitioned at register boundaries):
//   fpa_s3(fpa_s2(fpa_s1(a, b))) == fp_add(a, b) for every input (checked by tb_fp op 4 / tools/vz_hdl.py fp).
//   S1: flush subnormals, order |a| >= |b|, align b              -> {mb[26:0], nan, b_zero, b_sign, a[31:0]}   62 bits
//   S2: add / subtract the aligned mantissas, carry renormalise  -> {zero, e[10:0], x[27:0], nan, b_zero, b_sign, a} 75 bits
//   S3: leading-zero count, normalise, round to nearest even, special-case select                -> binary32
function automatic logic [61:0] fpa_s1(input logic [31:0] a_in, input logic [31:0] b_in);
    logic [31:0] a, b, r;
    logic [26:0] mb, mask;
    logic [7:0]  d8;
    logic [4:0]  dsh;
    logic        st, nan;
    a = (a_in[30:23] == 0) ? {a_in[31], 31'b0} : a_in;
    b = (b_in[30:23] == 0) ? {b_in[31], 31'b0} : b_in;
    if (b[30:0] > a[30:0]) begin r = a; a = b; b = r; end
    d8   = a[30:23] - b[30:23];
    dsh  = (d8 >= 8'd27) ? 5'd26 : d8[4:0];
    mb   = {1'b1, b[22:0], 3'b0};
    mask = (27'd1 << dsh) - 27'd1;
    st   = |(mb & mask);
    if (d8 >= 8'd27) mb = 27'd1;
    else             mb = (mb >> dsh) | {26'b0, st};
    nan  = (a[30:23] == 8'hFF) || (b[30:23] == 8'hFF);
    fpa_s1 = {mb, nan, (b[30:0] == 0), b[31], a};
endfunction

function automatic logic [74:0] fpa_s2(input logic [61:0] p);
    logic [31:0] a;
    logic [26:0] ma, mb;
    logic [27:0] x;
    logic signed [10:0] e;
    logic        zero;
    a  = p[31:0];
    mb = p[61:35];
    ma = {1'b1, a[22:0], 3'b0};
    e  = 11'(a[30:23]);
    zero = 1'b0;
    if (a[31] == p[32]) begin
        x = {1'b0, ma} + {1'b0, mb};
        if (x[27]) begin x = (x >> 1) | {27'b0, x[0]}; e = e + 11'sd1; end
    end else begin
        x = {1'b0, ma} - {1'b0, mb};
        zero = (x == 28'd0);
    end
    fpa_s2 = {zero, e, x, p[34:0]};
endfunction

function automatic logic [31:0] fpa_s3(input logic [74:0] p);
    logic [31:0] a, r;
    logic [27:0] x;
    logic [24:0] mr;
    logic [4:0]  lz;
    logic signed [10:0] e;
    logic        zero, nan, bz, bs;
    a = p[31:0]; bs = p[32]; bz = p[33]; nan = p[34];
    x = p[62:35]; e = p[73:63]; zero = p[74];
    lz = 5'd0;                                                      // 0 after an addition (bit 26 set)
    for (int i = 0; i < 27; i++) if (x[i]) lz = 5'(26 - i);
    x = x << lz;
    e = e - 11'(lz);
    mr = {1'b0, x[26:3]} + {24'b0, x[2] & (x[1] | x[0] | x[3])};
    if (mr[24]) begin mr = mr >> 1; e = e + 11'sd1; end
    if (nan)                               r = 32'h7FC00000;
    else if (a[30:0] == 0 && bz)           r = {a[31] & bs, 31'b0};
    else if (bz)                           r = a;
    else if (zero)                         r = 32'b0;
    else if (e >= 11'sd255)                r = {a[31], 8'hFF, 23'b0};
    else if (e <= 11'sd0)                  r = {a[31], 31'b0};
    else                                   r = {a[31], e[7:0], mr[22:0]};
    fpa_s3 = r;
endfunction
