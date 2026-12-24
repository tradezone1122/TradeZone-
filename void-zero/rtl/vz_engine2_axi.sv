// VOID ZERO RTL (Q4, FPGA preparation) — generic board wrapper of the VZX-H v2 engine (rtl/vz_engine2.sv).
// Vendor-neutral: no PLL, no PCIe / DMA IP, no memory controller, no pins — the board top instantiates this wrapper and
// connects (docs/H1_BOARD_REQUIREMENTS.md §6, fpga/README.md):
//   * the AXI4-Lite slave to the host link (PCIe DMA IP's AXI-Lite master, or an embedded CPU);
//   * the two AXI4 masters to the external memory (DDR4 / HBM controller via an interconnect): weights (read only,
//     QWDW bits) and data DMA (read / write, DDW bits). Engine addresses are 32-bit; the wrapper adds a 64-bit base per
//     port (W_BASE / D_BASE registers) so the images can sit anywhere in a large board memory;
//   * irq (level) to the host interrupt.
// Single clock domain (aclk); aresetn active low, asynchronous assertion (the board top releases it synchronously).
//
// AXI4-Lite registers (32-bit, byte address [11:0]; full-word writes, wstrb ignored; unmapped -> SLVERR):
//   0x000 ID         RO  32'h565A_0003 ("VZ", engine2 wrapper v3: v2 + START_PC)
//   0x004 CAPS       RO  [4:0] log2 L  [9:5] AW  [14:10] IAW  [17:15] QACT_AW  [21:18] log2(QWDW/32)  [25:22] log2(DDW/32)
//                        [26] MFS  [27] VFP  [31:28] QOUTS
//   0x008 CTRL       WO  bit0 START (ignored with SLVERR while busy)  bit1 CLR (sticky DONE / IRQ_STAT / WERR)
//   0x00C STATUS     RO  [0] busy  [1] done (sticky)  [5:2] err_code  [9:6] qmv_err  [12:10] dma_err  [13] nonfinite
//                        [14] irq  [15] wrapper error (sticky: host access refused while busy)
//   0x010 PC  0x014 N_EXEC  0x018 CYCLES  0x01C VPU_CYC  0x020 QMV_CYC  0x024 DMA_CYC  0x028 ATT_CYC
//   0x02C QMV_BEATS  0x030 QMV_MAX_OUTSTANDING                                                  (all RO, engine counters)
//   0x034 IRQ_EN     RW  [0] done  [1] error           0x038 IRQ_STAT  R/W1C [0] done  [1] error (err_code != 0 at done)
//   0x040 MEM_ADDR   RW  data-memory word address (auto-increments after every MEM_DATA access)
//   0x044 MEM_DATA   RW  write: data memory[MEM_ADDR] <= wdata; read: data memory[MEM_ADDR] (engine idle only, else SLVERR)
//   0x048 IMEM_ADDR  RW  program address (auto-increments after every IMEM_D3 write)
//   0x04C IMEM_D0 .. 0x058 IMEM_D3  WO  instruction bits [31:0] .. [127:96]; the IMEM_D3 write commits the 128-bit word
//   0x060 W_BASE_LO  0x064 W_BASE_HI   RW  64-bit base added to every weight-port address
//   0x068 D_BASE_LO  0x06C D_BASE_HI   RW  64-bit base added to every DMA-port address (reads and writes)
//   0x070 START_PC   RW  [15:0] first instruction of the next run (resident programs: several programs stay loaded in
//                        the instruction memory and the host starts any of them); reset 0 = the v2 behaviour
// Host data / program access while the engine runs is refused (SLVERR, STATUS[15]); the engine itself would report
// error 12 for a host write while running — the wrapper never lets one through.
/* verilator lint_off UNUSEDSIGNAL */
module vz_engine2_axi #(
    parameter int L = 16, parameter int AW = 18, parameter int DMAX = 2048, parameter int IAW = 9,
    parameter int QACT_AW = 5, parameter int QMW = 1, parameter int QWDW = 256, parameter int QOUTS = 4, parameter int QMX = 0,
    parameter int VFP = 0, parameter int DDW = 32, parameter int MFS = 0,
    parameter int QLANES = 16, parameter int QBANK_AW = 12, parameter int QMEM = 0, parameter int QDIVW = 0, parameter int IMEM = 0,
    parameter int XU = 1                                                                            // VZP-1 (rtl/vz_engine2.sv)
) (
    input  logic            aclk,
    input  logic            aresetn,
    // AXI4-Lite slave
    input  logic [11:0]     s_awaddr,
    input  logic            s_awvalid,
    output logic            s_awready,
    input  logic [31:0]     s_wdata,
    input  logic [3:0]      s_wstrb,
    input  logic            s_wvalid,
    output logic            s_wready,
    output logic [1:0]      s_bresp,
    output logic            s_bvalid,
    input  logic            s_bready,
    input  logic [11:0]     s_araddr,
    input  logic            s_arvalid,
    output logic            s_arready,
    output logic [31:0]     s_rdata,
    output logic [1:0]      s_rresp,
    output logic            s_rvalid,
    input  logic            s_rready,
    // AXI4 read master: weights
    output logic [63:0]     mw_araddr,
    output logic [7:0]      mw_arlen,
    output logic [2:0]      mw_arsize,
    output logic [1:0]      mw_arburst,
    output logic            mw_arvalid,
    input  logic            mw_arready,
    input  logic [QWDW-1:0] mw_rdata,
    input  logic [1:0]      mw_rresp,
    input  logic            mw_rlast,
    input  logic            mw_rvalid,
    output logic            mw_rready,
    // AXI4 master: data DMA
    output logic [63:0]     md_araddr,
    output logic [7:0]      md_arlen,
    output logic [2:0]      md_arsize,
    output logic [1:0]      md_arburst,
    output logic            md_arvalid,
    input  logic            md_arready,
    input  logic [DDW-1:0]  md_rdata,
    input  logic [1:0]      md_rresp,
    input  logic            md_rlast,
    input  logic            md_rvalid,
    output logic            md_rready,
    output logic [63:0]     md_awaddr,
    output logic [7:0]      md_awlen,
    output logic [2:0]      md_awsize,
    output logic [1:0]      md_awburst,
    output logic            md_awvalid,
    input  logic            md_awready,
    output logic [DDW-1:0]  md_wdata,
    output logic [DDW/8-1:0] md_wstrb,
    output logic            md_wlast,
    output logic            md_wvalid,
    input  logic            md_wready,
    input  logic [1:0]      md_bresp,
    input  logic            md_bvalid,
    output logic            md_bready,
    output logic            irq,
    // memory test bus (VZP-1 MBIST, rtl/vz_engine2.sv tst_i / tst_o); tie tst_i to 0 when unused
    input  logic [15:0]     tst_i,
    output logic            tst_o
);
    // ------------------------------------------------------------ engine
    logic         imem_we, h_we, start, busy, done, nonfinite;
    logic [15:0]  imem_addr, pc;
    logic [127:0] imem_data;
    logic [31:0]  h_wa, h_wd, h_ra, h_rd;
    logic [3:0]   err_code, qmv_err;
    logic [2:0]   dma_err;
    logic [31:0]  n_exec, cycles, vpu_cycles, qmv_cycles, dma_cycles, att_cycles, qmv_beats, qmv_maxo;
    logic [31:0]  w_araddr, d_araddr, d_awaddr;
    vz_engine2 #(.L(L), .AW(AW), .DMAX(DMAX), .IAW(IAW), .QACT_AW(QACT_AW), .QMW(QMW), .QWDW(QWDW), .QOUTS(QOUTS),
                 .VFP(VFP), .DDW(DDW), .MFS(MFS), .QMX(QMX), .QLANES(QLANES), .QBANK_AW(QBANK_AW), .QMEM(QMEM), .QDIVW(QDIVW),
                 .IMEM(IMEM), .XU(XU)) eng (
        .clk(aclk), .rst_n(aresetn), .imem_we(imem_we), .imem_addr(imem_addr), .imem_data(imem_data), .h_we(h_we),
        .h_wa(h_wa), .h_wd(h_wd), .h_ra(h_ra), .h_rd(h_rd), .h_w2(1'b0), .h_wd2(32'd0), .h_rd2(),
        .start(start), .start_pc(start_pc), .busy(busy), .done(done),
        .err_code(err_code), .qmv_err(qmv_err), .dma_err(dma_err), .pc(pc), .n_exec(n_exec), .cycles(cycles),
        .vpu_cycles(vpu_cycles), .qmv_cycles(qmv_cycles), .dma_cycles(dma_cycles), .att_cycles(att_cycles),
        .qmv_beats(qmv_beats), .qmv_max_outstanding(qmv_maxo), .nonfinite(nonfinite),
        .w_araddr(w_araddr), .w_arlen(mw_arlen), .w_arsize(mw_arsize), .w_arburst(mw_arburst), .w_arvalid(mw_arvalid),
        .w_arready(mw_arready), .w_rdata(mw_rdata), .w_rresp(mw_rresp), .w_rlast(mw_rlast), .w_rvalid(mw_rvalid),
        .w_rready(mw_rready),
        .d_araddr(d_araddr), .d_arlen(md_arlen), .d_arsize(md_arsize), .d_arburst(md_arburst), .d_arvalid(md_arvalid),
        .d_arready(md_arready), .d_rdata(md_rdata), .d_rresp(md_rresp), .d_rlast(md_rlast), .d_rvalid(md_rvalid),
        .d_rready(md_rready), .d_awaddr(d_awaddr), .d_awlen(md_awlen), .d_awsize(md_awsize), .d_awburst(md_awburst),
        .d_awvalid(md_awvalid), .d_awready(md_awready), .d_wdata(md_wdata), .d_wstrb(md_wstrb), .d_wlast(md_wlast),
        .d_wvalid(md_wvalid), .d_wready(md_wready), .d_bresp(md_bresp), .d_bvalid(md_bvalid), .d_bready(md_bready), .tst_i(tst_i), .tst_o(tst_o));

    logic [63:0] w_base, d_base;
    logic [15:0] start_pc;
    assign mw_araddr = w_base + 64'(w_araddr);
    assign md_araddr = d_base + 64'(d_araddr);
    assign md_awaddr = d_base + 64'(d_awaddr);

    localparam logic [31:0] ID = 32'h565A_0003;
    localparam logic [31:0] CAPS = {4'(QOUTS), 1'(VFP), 1'(MFS), 4'($clog2(DDW / 32)), 4'($clog2(QWDW / 32)),
                                    3'(QACT_AW), 5'(IAW), 5'(AW), 5'($clog2(L))};

    // ------------------------------------------------------------ status / interrupt
    logic        done_st, werr;
    logic [1:0]  irq_en, irq_st;
    assign irq = |(irq_st & irq_en);
    logic [31:0] status;
    assign status = {16'b0, werr, irq, nonfinite, dma_err, qmv_err, err_code, done_st, busy};

    // ------------------------------------------------------------ registers
    logic [31:0] mem_addr, imem_a;
    logic [31:0] id0, id1, id2;

    // write channel: address and data accepted together, one response outstanding
    logic        wgo;
    assign wgo       = s_awvalid && s_wvalid && !s_bvalid;
    assign s_awready = wgo;
    assign s_wready  = wgo;

    // read channel: MEM_DATA needs one extra cycle (engine read latency 1)
    logic [1:0]  rpend;                         // MEM_DATA read in flight: 1 h_ra registered, 2 memory output valid
    assign s_arready = !s_rvalid && rpend == 2'd0;

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            s_bvalid <= 1'b0; s_bresp <= 2'b00; s_rvalid <= 1'b0; s_rdata <= '0; s_rresp <= 2'b00; rpend <= 2'd0;
            imem_we <= 1'b0; imem_addr <= '0; imem_data <= '0; h_we <= 1'b0; h_wa <= '0; h_wd <= '0; h_ra <= '0;
            start <= 1'b0; done_st <= 1'b0; werr <= 1'b0; irq_en <= '0; irq_st <= '0;
            mem_addr <= '0; imem_a <= '0; id0 <= '0; id1 <= '0; id2 <= '0; w_base <= '0; d_base <= '0; start_pc <= '0;
        end else begin
            imem_we <= 1'b0; h_we <= 1'b0; start <= 1'b0;
            if (done) begin
                done_st <= 1'b1; irq_st[0] <= 1'b1;
                if (err_code != 4'd0) irq_st[1] <= 1'b1;
            end
            // ---------------- writes
            if (s_bvalid && s_bready) s_bvalid <= 1'b0;
            if (wgo) begin
                s_bvalid <= 1'b1; s_bresp <= 2'b00;
                case (s_awaddr)
                    12'h008: begin
                        if (s_wdata[1]) begin done_st <= 1'b0; irq_st <= '0; werr <= 1'b0; end
                        if (s_wdata[0]) begin
                            if (busy || start) begin werr <= 1'b1; s_bresp <= 2'b10; end
                            else begin start <= 1'b1; done_st <= 1'b0; end
                        end
                    end
                    12'h034: irq_en <= s_wdata[1:0];
                    12'h038: irq_st <= irq_st & ~s_wdata[1:0];
                    12'h040: mem_addr <= s_wdata;
                    12'h044: if (busy || start) begin werr <= 1'b1; s_bresp <= 2'b10; end
                             else begin h_we <= 1'b1; h_wa <= mem_addr; h_wd <= s_wdata; mem_addr <= mem_addr + 32'd1; end
                    12'h048: imem_a <= s_wdata;
                    12'h04C: id0 <= s_wdata;
                    12'h050: id1 <= s_wdata;
                    12'h054: id2 <= s_wdata;
                    12'h058: if (busy || start) begin werr <= 1'b1; s_bresp <= 2'b10; end
                             else if (imem_a >= 32'(1 << IAW)) s_bresp <= 2'b10;      // beyond the program memory
                             else begin
                                 imem_we <= 1'b1; imem_addr <= imem_a[15:0]; imem_data <= {s_wdata, id2, id1, id0};
                                 imem_a <= imem_a + 32'd1;
                             end
                    12'h060: w_base[31:0]  <= s_wdata;
                    12'h064: w_base[63:32] <= s_wdata;
                    12'h068: d_base[31:0]  <= s_wdata;
                    12'h06C: d_base[63:32] <= s_wdata;
                    12'h070: if (busy || start) begin werr <= 1'b1; s_bresp <= 2'b10; end
                             else start_pc <= s_wdata[15:0];
                    default: s_bresp <= 2'b10;
                endcase
            end
            // ---------------- reads
            if (s_rvalid && s_rready) s_rvalid <= 1'b0;
            if (rpend == 2'd1) rpend <= 2'd2;                     // engine memory read issued (latency 1)
            else if (rpend == 2'd2) begin                        // MEM_DATA: engine read data valid now
                rpend <= 2'd0; s_rvalid <= 1'b1; s_rdata <= h_rd; s_rresp <= 2'b00; mem_addr <= mem_addr + 32'd1;
            end else if (s_arvalid && s_arready) begin
                s_rresp <= 2'b00;
                if (s_araddr == 12'h044) begin
                    if (busy || start) begin s_rvalid <= 1'b1; s_rdata <= '0; s_rresp <= 2'b10; werr <= 1'b1; end
                    else begin h_ra <= mem_addr; rpend <= 2'd1; end
                end else begin
                    s_rvalid <= 1'b1;
                    case (s_araddr)
                        12'h000: s_rdata <= ID;
                        12'h004: s_rdata <= CAPS;
                        12'h00C: s_rdata <= status;
                        12'h010: s_rdata <= {16'b0, pc};
                        12'h014: s_rdata <= n_exec;
                        12'h018: s_rdata <= cycles;
                        12'h01C: s_rdata <= vpu_cycles;
                        12'h020: s_rdata <= qmv_cycles;
                        12'h024: s_rdata <= dma_cycles;
                        12'h028: s_rdata <= att_cycles;
                        12'h02C: s_rdata <= qmv_beats;
                        12'h030: s_rdata <= qmv_maxo;
                        12'h034: s_rdata <= {30'b0, irq_en};
                        12'h038: s_rdata <= {30'b0, irq_st};
                        12'h040: s_rdata <= mem_addr;
                        12'h048: s_rdata <= imem_a;
                        12'h060: s_rdata <= w_base[31:0];
                        12'h064: s_rdata <= w_base[63:32];
                        12'h068: s_rdata <= d_base[31:0];
                        12'h06C: s_rdata <= d_base[63:32];
                        12'h070: s_rdata <= {16'b0, start_pc};
                        default: begin s_rdata <= '0; s_rresp <= 2'b10; end
                    endcase
                end
            end
        end
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
