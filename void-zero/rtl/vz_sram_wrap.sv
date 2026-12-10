// VOID ZERO RTL — C4: SRAM macro wrapper (1 write/read port, read latency 1) with a BIST port and rtl/vz_mbist.sv.
// The array below is a behavioural model; for an ASIC it is replaced by the SRAM compiler's macro (same port shape:
// CE, WE, A, D, Q) - that step needs a PDK and is not done. bist_mode selects the BIST controller's port; the functional
// port is ignored while it is set. Fault injection (verification only, tie f_kind = 0): 1 stuck-at f_bit of word f_a1
// at f_val, 2 transition fault (f_bit of f_a1 cannot rise if f_val = 1, cannot fall if f_val = 0), 3 / 5 idempotent
// coupling (a rising / falling transition of f_bit of f_a1 forces f_bit of f_a2 to f_val), 4 address decoder (address
// f_a1 accesses word f_a2).
module vz_sram_wrap #(
    parameter int AW = 8,
    parameter int DW = 32
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic          re,
    input  logic [AW-1:0] addr,
    input  logic [DW-1:0] wd,
    output logic [DW-1:0] rd,
    input  logic          bist_mode,
    input  logic          bist_start,
    output logic          bist_busy,
    output logic          bist_done,
    output logic          bist_fail,
    output logic [AW-1:0] bist_fail_addr,
    output logic [31:0]   bist_n_fail,
    input  logic [2:0]    f_kind,
    input  logic [AW-1:0] f_a1,
    input  logic [AW-1:0] f_a2,
    input  logic [$clog2(DW)-1:0] f_bit,
    input  logic          f_val
);
    logic          b_we, b_re;
    logic [AW-1:0] b_addr;
    logic [DW-1:0] b_wd;
    vz_mbist #(.AW(AW), .DW(DW)) mbist(.clk(clk), .rst_n(rst_n), .start(bist_mode && bist_start), .busy(bist_busy),
        .done(bist_done), .fail(bist_fail), .fail_addr(bist_fail_addr), .n_fail(bist_n_fail), .mem_we(b_we),
        .mem_re(b_re), .mem_addr(b_addr), .mem_wd(b_wd), .mem_rd(rd));
    wire           x_we   = bist_mode ? b_we : we;
    wire           x_re   = bist_mode ? b_re : re;
    wire [AW-1:0]  x_addr = bist_mode ? b_addr : addr;
    wire [DW-1:0]  x_wd   = bist_mode ? b_wd : wd;
    // ---- behavioural macro model (replace by the compiled macro) ----
    logic [DW-1:0] mem [0:(1 << AW) - 1];
    wire  [AW-1:0] pa = (f_kind == 3'd4 && x_addr == f_a1) ? f_a2 : x_addr;
    always_ff @(posedge clk) begin
        if (x_we) begin
            logic [DW-1:0] w;
            w = x_wd;
            if (f_kind == 3'd2 && pa == f_a1 && mem[pa][f_bit] != f_val) w[f_bit] = mem[pa][f_bit];
            mem[pa] <= w;
            if (((f_kind == 3'd3 && !mem[pa][f_bit] && x_wd[f_bit]) || (f_kind == 3'd5 && mem[pa][f_bit] && !x_wd[f_bit]))
                && pa == f_a1 && f_a2 != f_a1) mem[f_a2][f_bit] <= f_val;
        end
        if (x_re) begin
            rd <= mem[pa];
            if (f_kind == 3'd1 && pa == f_a1) rd[f_bit] <= f_val;
        end
    end
endmodule
