// VOID ZERO PROCESSOR — control CPU core v0: RV32I + the machine-mode subset of Zicsr needed for interrupts and traps.
// Written for this project (no external source copied). Multi-cycle, not pipelined: FETCH -> EXEC -> (MEM) -> FETCH.
// One bus master port (valid / ready request, rvalid response, any number of wait cycles), used for both instruction
// fetch and data. Its job in the SoC is control (boot, runtime, driving the VOID engines through the mesh host bridge),
// not throughput: the engines do the arithmetic.
//
// Implemented:
//   * all RV32I instructions (LUI AUIPC JAL JALR BRANCH LOAD STORE OP-IMM OP FENCE ECALL EBREAK); FENCE / FENCE.I / WFI
//     execute as no-operations (single hart, no caches in v0)
//   * CSRRW / CSRRS / CSRRC / CSRRWI / CSRRSI / CSRRCI on: mstatus (MIE bit 3, MPIE bit 7; MPP reads 3), mie (MEIE bit 11),
//     mip (MEIP bit 11, read-only = irq input), mtvec (direct mode only), mepc, mcause, mscratch, mtval,
//     mcycle / mcycleh, minstret / minstreth (read / write), mhartid (0), misa (RV32I, read-only)
//   * MRET; traps: instruction / load / store misaligned (0 / 4 / 6), illegal instruction (2), ECALL (11), EBREAK (3),
//     instruction / load / store access fault (1 / 5 / 7) when the bus answers err; machine external interrupt
//     (cause 0x8000000B) taken between instructions when mstatus.MIE & mie.MEIE & irq
//   * unknown CSR address -> illegal instruction
// Not implemented (documented): M / A / C extensions, user mode, PMP, vectored mtvec, timer / software interrupts
// (the SoC's interrupt controller routes every source to the one external interrupt).
// Verified against a Python instruction-set model in lock step (hardware/void_zero_processor/tools/rv32_iss.py,
// tests/test_hw_soc.py). HDL simulation only; no frequency claim.
module vz_rv32_core #(
    parameter logic [31:0] RESET_PC = 32'h0000_0000
) (
    input  logic        clk,
    input  logic        rst_n,
    // bus
    output logic        bus_valid,
    output logic [31:0] bus_addr,
    output logic        bus_we,
    output logic [3:0]  bus_be,
    output logic [31:0] bus_wdata,
    input  logic        bus_ready,      // request accepted this cycle
    input  logic        bus_rvalid,     // response (read data or write done) this cycle
    input  logic [31:0] bus_rdata,
    input  logic        bus_err,        // with bus_rvalid: access fault
    // machine external interrupt (level)
    input  logic        irq,
    // retirement trace (verification): one pulse per retired instruction or taken trap
    output logic        rvfi_valid,
    output logic [31:0] rvfi_pc,
    output logic [31:0] rvfi_insn,
    output logic [4:0]  rvfi_rd,
    output logic [31:0] rvfi_rd_wdata,
    output logic        rvfi_trap,
    output logic [31:0] rvfi_cause
);
    typedef enum logic [2:0] {S_FETCH, S_FWAIT, S_EXEC, S_MEM, S_MWAIT} st_t;
    st_t st;
    logic [31:0] pc, ir, x [1:31];
    logic [31:0] mstatus_mie, mstatus_mpie;   // single bits kept in bit 0
    logic        mie_meie;
    logic [31:0] mtvec, mepc, mcause, mscratch, mtval;
    logic [63:0] mcycle, minstret;
    // memory op being executed
    logic [31:0] m_addr; logic [4:0] m_rd; logic [2:0] m_f3; logic m_we;

    wire [6:0] opc = ir[6:0];
    wire [4:0] rd = ir[11:7], rs1 = ir[19:15], rs2 = ir[24:20];
    wire [2:0] f3 = ir[14:12];
    wire [6:0] f7 = ir[31:25];
    wire [31:0] a = (rs1 == 0) ? 32'd0 : x[rs1];
    wire [31:0] b = (rs2 == 0) ? 32'd0 : x[rs2];
    wire [31:0] imm_i = {{20{ir[31]}}, ir[31:20]};
    wire [31:0] imm_s = {{20{ir[31]}}, ir[31:25], ir[11:7]};
    wire [31:0] imm_b = {{19{ir[31]}}, ir[31], ir[7], ir[30:25], ir[11:8], 1'b0};
    wire [31:0] imm_u = {ir[31:12], 12'd0};
    wire [31:0] imm_j = {{11{ir[31]}}, ir[31], ir[19:12], ir[20], ir[30:21], 1'b0};

    function automatic logic [31:0] alu(input logic [2:0] fn, input logic alt, input logic [31:0] p, input logic [31:0] q);
        case (fn)
            3'd0: alu = alt ? p - q : p + q;
            3'd1: alu = p << q[4:0];
            3'd2: alu = {31'd0, $signed(p) < $signed(q)};
            3'd3: alu = {31'd0, p < q};
            3'd4: alu = p ^ q;
            3'd5: alu = alt ? 32'($signed(p) >>> q[4:0]) : p >> q[4:0];
            3'd6: alu = p | q;
            default: alu = p & q;
        endcase
    endfunction

    // CSR read
    logic csr_ok; logic [31:0] csr_r;
    wire [11:0] csr_a = ir[31:20];
    always_comb begin
        csr_ok = 1'b1; csr_r = 32'd0;
        case (csr_a)
            12'h300: csr_r = {19'd0, 2'b11, 3'd0, mstatus_mpie[0], 3'd0, mstatus_mie[0], 3'd0};
            12'h301: csr_r = 32'h4000_0100;                    // misa: MXL 1, I
            12'h304: csr_r = {20'd0, mie_meie, 11'd0};
            12'h305: csr_r = mtvec;
            12'h340: csr_r = mscratch;
            12'h341: csr_r = mepc;
            12'h342: csr_r = mcause;
            12'h343: csr_r = mtval;
            12'h344: csr_r = {20'd0, irq, 11'd0};
            12'hB00, 12'hC00: csr_r = mcycle[31:0];
            12'hB80, 12'hC80: csr_r = mcycle[63:32];
            12'hB02, 12'hC02: csr_r = minstret[31:0];
            12'hB82, 12'hC82: csr_r = minstret[63:32];
            12'hF14: csr_r = 32'd0;                           // mhartid
            12'hF11, 12'hF12, 12'hF13: csr_r = 32'd0;         // vendor / arch / imp id
            default: csr_ok = 1'b0;
        endcase
    end
    wire csr_ro = csr_a[11:10] == 2'b11;
    wire [31:0] csr_src = f3[2] ? {27'd0, rs1} : a;
    logic [31:0] csr_w;
    always_comb case (f3[1:0])
        2'b01: csr_w = csr_src;
        2'b10: csr_w = csr_r | csr_src;
        default: csr_w = csr_r & ~csr_src;
    endcase
    // a CSR write happens for CSRRW* always, for CSRRS* / CSRRC* only when rs1 / uimm != 0
    wire csr_wr = (f3[1:0] == 2'b01) || (rs1 != 5'd0);

    // decode legality and next state of one instruction (EXEC)
    logic        ill, br_take;
    always_comb begin
        ill = 1'b0;
        case (opc)
            7'b0110111, 7'b0010111, 7'b1101111: ill = 1'b0;
            7'b1100111: ill = f3 != 3'd0;
            7'b1100011: ill = f3 == 3'd2 || f3 == 3'd3;
            7'b0000011: ill = f3 == 3'd3 || f3 == 3'd6 || f3 == 3'd7;
            7'b0100011: ill = f3 > 3'd2;
            7'b0010011: ill = (f3 == 3'd1 && f7 != 7'd0) || (f3 == 3'd5 && f7 != 7'd0 && f7 != 7'h20);
            7'b0110011: ill = !(f7 == 7'd0 || (f7 == 7'h20 && (f3 == 3'd0 || f3 == 3'd5)));
            7'b0001111: ill = 1'b0;
            7'b1110011: begin
                if (f3 == 3'd0)
                    ill = !(ir == 32'h0000_0073 || ir == 32'h0010_0073 || ir == 32'h3020_0073 || ir == 32'h1050_0073);
                else
                    ill = f3 == 3'd4 || !csr_ok || (csr_ro && csr_wr);
            end
            default: ill = 1'b1;
        endcase
        case (f3)
            3'd0: br_take = a == b;
            3'd1: br_take = a != b;
            3'd4: br_take = $signed(a) < $signed(b);
            3'd5: br_take = $signed(a) >= $signed(b);
            3'd6: br_take = a < b;
            default: br_take = a >= b;
        endcase
    end

    wire irq_take = irq && mstatus_mie[0] && mie_meie;

    // load data alignment
    logic [31:0] ld;
    always_comb begin
        logic [31:0] s; s = bus_rdata >> (8 * m_addr[1:0]);
        case (m_f3)
            3'd0: ld = {{24{s[7]}}, s[7:0]};
            3'd1: ld = {{16{s[15]}}, s[15:0]};
            3'd4: ld = {24'd0, s[7:0]};
            3'd5: ld = {16'd0, s[15:0]};
            default: ld = s;
        endcase
    end

    // ---- next-state of one step (combinational); the always_ff below only applies it
    logic        n_trap, n_retire, n_wb, n_mem, n_mret, n_csrw, n_ir_ld, n_fwait;
    logic [31:0] n_cause, n_tval, n_epc, n_pc, n_wv, n_ea;
    always_comb begin
        n_trap = 1'b0; n_retire = 1'b0; n_wb = 1'b0; n_mem = 1'b0; n_mret = 1'b0; n_csrw = 1'b0;
        n_ir_ld = 1'b0; n_fwait = 1'b0;
        n_cause = 32'd0; n_tval = 32'd0; n_epc = pc; n_pc = pc + 32'd4; n_wv = 32'd0; n_ea = 32'd0;
        case (st)
            S_FETCH: begin
                if (irq_take) begin n_trap = 1'b1; n_cause = 32'h8000_000B; end
                else if (pc[1:0] != 2'b00) begin n_trap = 1'b1; n_cause = 32'd0; n_tval = pc; end
                else if (bus_ready) n_fwait = 1'b1;
            end
            S_FWAIT: if (bus_rvalid) begin
                if (bus_err) begin n_trap = 1'b1; n_cause = 32'd1; n_tval = pc; end
                else n_ir_ld = 1'b1;
            end
            S_EXEC: begin
                if (ill) begin n_trap = 1'b1; n_cause = 32'd2; n_tval = ir; end
                else begin
                    n_retire = 1'b1;
                    case (opc)
                        7'b0110111: begin n_wb = 1'b1; n_wv = imm_u; end
                        7'b0010111: begin n_wb = 1'b1; n_wv = pc + imm_u; end
                        7'b1101111: begin
                            n_wb = 1'b1; n_wv = pc + 32'd4; n_pc = pc + imm_j;
                            if (n_pc[1]) begin n_trap = 1'b1; n_cause = 32'd0; n_tval = n_pc; end
                        end
                        7'b1100111: begin
                            n_wb = 1'b1; n_wv = pc + 32'd4; n_pc = (a + imm_i) & ~32'd1;
                            if (n_pc[1]) begin n_trap = 1'b1; n_cause = 32'd0; n_tval = n_pc; end
                        end
                        7'b1100011: if (br_take) begin
                            n_pc = pc + imm_b;
                            if (n_pc[1]) begin n_trap = 1'b1; n_cause = 32'd0; n_tval = n_pc; end
                        end
                        7'b0000011, 7'b0100011: begin
                            n_ea = a + ((opc == 7'b0100011) ? imm_s : imm_i);
                            if ((f3[1:0] == 2'd1 && n_ea[0]) || (f3[1:0] == 2'd2 && n_ea[1:0] != 2'd0)) begin
                                n_trap = 1'b1; n_cause = (opc == 7'b0100011) ? 32'd6 : 32'd4; n_tval = n_ea;
                            end else n_mem = 1'b1;
                        end
                        7'b0010011: begin n_wb = 1'b1; n_wv = alu(f3, f3 == 3'd5 && f7[5], a, imm_i); end
                        7'b0110011: begin n_wb = 1'b1; n_wv = alu(f3, f7[5], a, b); end
                        7'b1110011: begin
                            if (f3 == 3'd0) begin
                                if (ir == 32'h0000_0073) begin n_trap = 1'b1; n_cause = 32'd11; end
                                else if (ir == 32'h0010_0073) begin n_trap = 1'b1; n_cause = 32'd3; n_tval = pc; end
                                else if (ir == 32'h3020_0073) begin n_mret = 1'b1; n_pc = mepc; end
                            end else begin
                                n_csrw = csr_wr; n_wb = 1'b1; n_wv = csr_r;
                            end
                        end
                        default: ;
                    endcase
                    if (n_trap || n_mem) begin n_retire = 1'b0; n_wb = 1'b0; n_mret = 1'b0; n_csrw = 1'b0; end
                end
            end
            S_MWAIT: if (bus_rvalid) begin
                if (bus_err) begin n_trap = 1'b1; n_cause = m_we ? 32'd7 : 32'd5; n_tval = m_addr; end
                else begin n_retire = 1'b1; n_wb = !m_we; n_wv = ld; end
            end
            default: ;
        endcase
    end
    wire [4:0] wb_r = (st == S_MWAIT) ? m_rd : rd;
    wire inc_ret = n_retire && !(n_csrw && (csr_a == 12'hB02 || csr_a == 12'hB82));

    // bus request
    always_comb begin
        bus_valid = 1'b0; bus_addr = pc; bus_we = 1'b0; bus_be = 4'hF; bus_wdata = 32'd0;
        if (st == S_FETCH) begin bus_valid = !irq_take && pc[1:0] == 2'b00; bus_addr = {pc[31:2], 2'b00}; end
        else if (st == S_MEM) begin
            bus_valid = 1'b1; bus_addr = {m_addr[31:2], 2'b00}; bus_we = m_we;
            bus_wdata = b << (8 * m_addr[1:0]);
            case (m_f3[1:0])
                2'd0: bus_be = 4'b0001 << m_addr[1:0];
                2'd1: bus_be = 4'b0011 << m_addr[1:0];
                default: bus_be = 4'hF;
            endcase
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_FETCH; pc <= RESET_PC; ir <= 32'h13;
            mstatus_mie <= 0; mstatus_mpie <= 0; mie_meie <= 0; mtvec <= 0; mepc <= 0; mcause <= 0;
            mscratch <= 0; mtval <= 0; mcycle <= 0; minstret <= 0;
            rvfi_valid <= 0; rvfi_trap <= 0; rvfi_cause <= 0; rvfi_pc <= 0; rvfi_insn <= 0; rvfi_rd <= 0;
            rvfi_rd_wdata <= 0; m_addr <= 0; m_rd <= 0; m_f3 <= 0; m_we <= 0;
        end else begin
            mcycle <= mcycle + 64'd1;
            if (inc_ret) minstret <= minstret + 64'd1;
            rvfi_valid <= n_trap || n_retire;
            rvfi_trap <= n_trap; rvfi_cause <= n_cause;
            rvfi_pc <= pc; rvfi_insn <= ir;
            rvfi_rd <= n_wb ? wb_r : 5'd0;
            rvfi_rd_wdata <= (n_wb && wb_r != 5'd0) ? n_wv : 32'd0;
            if (n_fwait) st <= S_FWAIT;
            if (n_ir_ld) begin ir <= bus_rdata; st <= S_EXEC; end
            if (st == S_EXEC) st <= n_mem ? S_MEM : S_FETCH;
            if (st == S_MEM && bus_ready) st <= S_MWAIT;
            if (st == S_MWAIT && bus_rvalid) st <= S_FETCH;
            if (n_mem) begin m_addr <= n_ea; m_rd <= rd; m_f3 <= f3; m_we <= opc == 7'b0100011; end
            if (n_retire) pc <= (st == S_MWAIT) ? pc + 32'd4 : n_pc;
            if (n_mret) begin mstatus_mie <= mstatus_mpie; mstatus_mpie <= 32'd1; end
            if (n_csrw) case (csr_a)
                12'h300: begin mstatus_mie <= {31'd0, csr_w[3]}; mstatus_mpie <= {31'd0, csr_w[7]}; end
                12'h304: mie_meie <= csr_w[11];
                12'h305: mtvec <= {csr_w[31:2], 2'b00};
                12'h340: mscratch <= csr_w;
                12'h341: mepc <= {csr_w[31:2], 2'b00};
                12'h342: mcause <= csr_w;
                12'h343: mtval <= csr_w;
                12'hB00: mcycle[31:0] <= csr_w;
                12'hB80: mcycle[63:32] <= csr_w;
                12'hB02: minstret[31:0] <= csr_w;
                12'hB82: minstret[63:32] <= csr_w;
                default: ;
            endcase
            if (n_trap) begin
                mepc <= n_epc; mcause <= n_cause; mtval <= n_tval;
                mstatus_mpie <= mstatus_mie; mstatus_mie <= 32'd0;
                pc <= {mtvec[31:2], 2'b00}; st <= S_FETCH;
            end
        end
    end
    // register file (no reset: x1..x31 start at 0 in simulation through the initial block, undefined in silicon)
    always_ff @(posedge clk) if (n_wb && wb_r != 5'd0) x[wb_r] <= n_wv;
    initial for (int i = 1; i < 32; i++) x[i] = 32'd0;
endmodule
