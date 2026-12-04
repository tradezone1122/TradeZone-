// VOID ZERO RTL — VPU micro-op ALU (shared by rtl/vz_vpu_simd.sv and the A3 fused sigmoid pipeline in rtl/vz_moe.sv,
// so both compute the same bits by construction). Needs vz_fp32.svh (fp_mul / fp_add) included before it.
// Micro-ops (tools/vz_vpu.py UOPS): 0 FMUL 1 FADD 2 FSUB 3 FMAX 4 FMIN 5 ISUB 6 ISHR1 7 AND 8 XOR 9 LDEX 10 MOV.
function automatic logic [31:0] ua_fkey(input logic [31:0] x);
    ua_fkey = x[31] ? ~x : (x | 32'h80000000);
endfunction
function automatic logic [31:0] ua_ldex(input logic [31:0] x, input logic [31:0] nn);
    logic signed [33:0] e;
    logic [31:0] rr;
    e = 34'(x[30:23]) + 34'($signed(nn));
    if (x[30:23] == 8'd0)       rr = x;
    else if (e <= 34'sd0)       rr = {x[31], 31'b0};
    else if (e >= 34'sd255)     rr = {x[31], 8'hFF, 23'b0};
    else                        rr = {x[31], e[7:0], x[22:0]};
    ua_ldex = rr;
endfunction
function automatic logic [31:0] ua_alu(input logic [3:0] o, input logic [31:0] A, input logic [31:0] B);
    case (o)
        4'd0:  ua_alu = fp_mul(A, B);
        4'd1:  ua_alu = fp_add(A, B);
        4'd2:  ua_alu = fp_add(A, B ^ 32'h80000000);
        4'd3:  ua_alu = (ua_fkey(A) > ua_fkey(B)) ? A : B;
        4'd4:  ua_alu = (ua_fkey(A) < ua_fkey(B)) ? A : B;
        4'd5:  ua_alu = A - B;
        4'd6:  ua_alu = A >> 1;
        4'd7:  ua_alu = A & B;
        4'd8:  ua_alu = A ^ B;
        4'd9:  ua_alu = ua_ldex(A, B);
        4'd10: ua_alu = A;
        default: ua_alu = 32'h0;
    endcase
endfunction
