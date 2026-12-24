// VOID ZERO RTL — compute tile: LANES QMV lanes, banked weight SRAM, activation buffer, result buffers, command
// decoder / control FSM, error reporting and a cycle counter.
//
// Memory map (host / DMA write port, one 512-bit word per cycle):
//   wr_sel = 0 : weight bank   wr_addr = {lane, word}  data[255:0] = 64 Q4 codes of one (row, group)
//   wr_sel = 1 : activation    wr_addr = group         data[511:0] = 64 int8 activations
// Weight layout ("bank controller" contract, row-striped over the lanes): row r, group g is stored in bank (r % LANES)
// at word  wbase + (r / LANES) * groups + g.  All lanes therefore read the same word address in the same cycle: no
// bank conflict by construction.
// Result buffer: result of row r, group g at {lane = r % LANES, word = (r / LANES) * groups + g}; rd port, 1-cycle.
//
// Commands (cmd_valid & cmd_ready):
//   OP_NOP = 0, OP_QMV = 1 (rows, groups, wbase), OP_CLRERR = 2. Anything else -> ERR_ILLEGAL_OP.
// Errors (sticky err_code, cleared by OP_CLRERR); a faulty command is rejected, no state changes:
//   1 illegal opcode   2 rows or groups zero   3 groups > activation buffer   4 weight window outside the bank
//   5 results do not fit the result buffer      6 write to bank / activations while busy (write dropped)
//   7 write address outside the bank / activation buffer (write dropped)
// LANES must be a power of two >= 2. Result reads outside the buffer return 0.
//
// EPI = 1 (final audit): on-tile epilogue. Per-(row, group) weight scale/min and per-group activation scale/sum are
// written with wr_meta = 1 (same addresses as the codes / activations):
//   wr_meta & wr_sel = 0 : data[15:0] = scale (f16), data[31:16] = min (f16)      of bank word wr_addr
//   wr_meta & wr_sel = 1 : data[31:0] = sx (f32),    data[63:32] = xs (f32)       of activation group wr_addr
// and each lane reduces its groups to ONE fp32 value per row (rtl/vz_fp32.svh; order in tools/vz_hdl.py epilogue_ref):
//   acc = sum_g dot_g * (s_g * sx_g),  off = sum_g m_g * xs_g  (sequential, group 0 first),  y = acc + off
// The result of row r is at {lane = r % LANES, word = r / LANES} (rows/LANES words instead of rows*groups/LANES).
// EPI = 0 keeps the integer-dot behaviour above unchanged (wr_meta writes are then ignored).
//
// EPI = 2 (H1.1): same memory map, commands, errors, results and bit-identical values as EPI = 1, with the pipelined
// epilogue rtl/vz_epi_pipe.sv (at most one fp32 multiply or one adder stage per register-to-register path). Its
// accumulator loop has a latency of IL = 3, so the issue order interleaves IL row blocks per group:
//   for each chunk of IL row blocks: for g in 0..groups-1: for k in 0..IL-1: (row block chunk*IL + k, group g)
// Row blocks beyond ceil(rows / LANES) in the last chunk are issued as bubbles (no memory effect, no result).
// Cycles: ceil(ceil(rows / LANES) / IL) * IL * groups + pipeline latency.
//
// Wide writes (P2; defaults MW = CW = 1 and wr_n = 0 give exactly the behaviour above). wr_n = number of entries
// of the write (0 or 1: one entry). All entries belong to ONE lane, at bank words wr_addr + i:
//   MW = 8 (EPI = 1 only): a weight-meta write (wr_meta & !wr_sel) carries up to 8 entries, wr_data[32*i +: 32].
//          Each lane's meta memory is split into 8 sub-banks by (word mod 8), so the entries land in different
//          sub-banks for any alignment: one write per cycle.
//   CW = 2: a code write (!wr_meta & !wr_sel) carries up to 2 entries, wr_data[256*i +: 256]; the code bank of
//          each lane is split into 2 sub-banks by word parity (the issue side reads one word per lane as before).
// A write with more entries than allowed, or whose last word is outside the lane's bank, is dropped (error 7).
//
// stall (H1.1, all EPI modes): 1 freezes the compute pipeline (issue, memory reads, lanes, epilogue, completion
// tracking); cmd_ready is 0 while stalled. The write port, its error checks, the read port and perf_cycles (which
// counts every busy cycle, stalled or not) are not affected. stall = 0 gives exactly the previous behaviour.
// MXF = 1 (Kimi K3.1 / D2, EPI = 1 only): OP_QMVX = 3 runs the same command on MXFP4 weights (OCP MX E2M1, block 32):
// the code words hold 64 E2M1 codes per (row, group) in the Q4 lane layout (byte j = {code j+32, code j}; block 0 =
// low nibbles, block 1 = high nibbles, rtl/vz_mx_lane.sv), the weight-meta word holds the two E8M0 block scales
// (bits 7:0 block 0, 15:8 block 1), and the epilogue computes y = sum_g sx_g * (dot0 * 2^(e0-128) + dot1 * 2^(e1-128))
// (rtl/vz_epi_lane.sv mx; no min term). MXF = 0 (default): opcode 3 is illegal (error 1) as before, nothing changes.
module vz_tile #(
    parameter int EPI     = 0,
    parameter int LANES   = 4,
    parameter int BANK_AW = 10,      // words per lane bank = 2**BANK_AW (32 B each)
    parameter int ACT_AW  = 6,       // activation groups   = 2**ACT_AW  (K <= 64 * 2**ACT_AW)
    parameter int OUT_AW  = 10,      // results per lane    = 2**OUT_AW
    parameter int MW      = 1,       // weight-meta write width (1 or 8; 8 only with EPI = 1)
    parameter int CW      = 1,       // weight-code write width (1 or 2)
    parameter int MXF     = 0,       // 1: OP_QMVX (MXFP4) supported (EPI = 1 only)
    parameter int MEM     = 0        // memory implementation (VOID ZERO PROCESSOR memory-area study, 2026-12-24):
                                     // 0 = flip-flop arrays (original, default); 1 = all tile memories in single-port
                                     // SRAM macros (hardware/void_zero_processor/rtl/sram/vz_sram_1p.sv); 2 = hybrid:
                                     // codes, weight meta, results in SRAM, activations + activation meta in flip-flops.
                                     // MEM != 0 needs EPI = 1, CW = 1, MW = 1. Same results and cycle counts (tested).
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               stall,
    // write port (DMA target)
    input  logic               wr_valid,
    input  logic               wr_sel,
    input  logic               wr_meta,
    input  logic [15:0]        wr_addr,
    input  logic [511:0]       wr_data,
    input  logic [3:0]         wr_n,          // entries in this write (0 / 1 = one; see "Wide writes")
    // command port
    input  logic               cmd_valid,
    output logic               cmd_ready,
    input  logic [3:0]         cmd_op,
    input  logic [15:0]        cmd_wbase,
    input  logic [15:0]        cmd_rows,
    input  logic [7:0]         cmd_groups,
    // status / sync
    output logic               busy,
    output logic               done,          // one-cycle pulse when a QMV has written all its results
    output logic [3:0]         err_code,      // 0 = no error
    output logic [31:0]        perf_cycles,   // cycles spent in the last QMV (issue to last write)
    // result read port
    input  logic [15:0]        rd_addr,
    output logic signed [31:0] rd_data,
    // memory test bus (MEM != 0: the SRAM macros' BIST ports, hardware/void_zero_processor/rtl/sram/vz_sram_1p.sv);
    // tie tst_i to 0 when unused. MEM = 0: ignored, tst_o = 0.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [15:0]        tst_i,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic               tst_o
);
    localparam int LB = (LANES > 1) ? $clog2(LANES) : 1;
    logic [3:0]       t_o;                        // memory test: mismatch of act / ameta / wmeta / result SRAMs
    logic [LANES-1:0] t_cw;                       //              mismatch of the per-lane code SRAMs
    if (MEM == 0) begin : g_tst0
        assign t_o = '0;
        assign t_cw = '0;
    end
    assign tst_o = (|t_o) || (|t_cw);
`ifndef SYNTHESIS
    initial if (MEM != 0 && (EPI != 1 || CW != 1 || MW != 1)) $fatal(1, "vz_tile: MEM != 0 needs EPI = 1, CW = 1, MW = 1");
`endif
    localparam logic [3:0] OP_NOP = 4'd0, OP_QMV = 4'd1, OP_CLRERR = 4'd2, OP_QMVX = 4'd3;
    logic is_qmv;                                  // QMV or (supported) QMVX
    assign is_qmv = (cmd_op == OP_QMV) || (cmd_op == OP_QMVX && MXF != 0 && EPI == 1);
    /* verilator lint_off UNUSEDSIGNAL */          // unused when EPI != 1 (MXFP4 is an EPI = 1 feature)
    logic fmt_r;                                   // format of the running command: 1 = MXFP4
    /* verilator lint_on UNUSEDSIGNAL */
    localparam int IL = 3;                         // EPI = 2 row interleave (= vz_epi_pipe accumulator latency)
    logic en;
    assign en = !stall;

    // ---------------------------------------------------------------- memories
    // weight codes: CW = 1 one bank per lane; CW = 2 two sub-banks per lane by word parity (g_cw below)
    logic [511:0]        actbuf [2**ACT_AW];

    // ---------------------------------------------------------------- command decode / checks
    logic [16:0] rb_count;                         // ceil(rows / LANES)
    logic [24:0] n_issue;                          // rb_count * groups
    assign rb_count = ({1'b0, cmd_rows} + 17'(LANES - 1)) >> LB;
    assign n_issue  = 25'(rb_count) * 25'(cmd_groups);

    logic wr_in_range;
    logic [3:0] wr_mcnt, wr_max;                   // entries of this write / allowed for its kind
    assign wr_mcnt = (wr_n == 4'd0) ? 4'd1 : wr_n;
    assign wr_max  = wr_sel ? 4'd1 : (wr_meta ? 4'(MW) : 4'(CW));
    assign wr_in_range = wr_sel ? (32'(wr_addr) < 32'(2**ACT_AW) && wr_mcnt == 4'd1) :
                         ((32'(wr_addr) < 32'(LANES * 2**BANK_AW)) && wr_mcnt <= wr_max &&
                          (32'(wr_addr[BANK_AW-1:0]) + 32'(wr_mcnt) <= 32'(2**BANK_AW)));

    logic [3:0] cmd_err;
    always_comb begin
        cmd_err = 4'd0;
        if (is_qmv) begin
            if (cmd_rows == 0 || cmd_groups == 0)                              cmd_err = 4'd2;
            else if ({1'b0, cmd_groups} > 9'(2**ACT_AW))                       cmd_err = 4'd3;
            else if (26'(cmd_wbase) + 26'(n_issue) > 26'(2**BANK_AW))          cmd_err = 4'd4;
            else if (EPI == 0 && n_issue > 25'(2**OUT_AW))                      cmd_err = 4'd5;
            else if (EPI != 0 && rb_count > 17'(2**OUT_AW))                     cmd_err = 4'd5;
        end else if (cmd_op != OP_NOP && cmd_op != OP_CLRERR)                   cmd_err = 4'd1;
    end

    // ---------------------------------------------------------------- control FSM (issue side)
    logic               issuing;
    logic [24:0]        idx, total;            // issue index = (rb, g) flattened, rb-major
    logic [7:0]         g, groups_r;
    logic [16:0]        rb;
    logic [15:0]        rows_r, wbase_r;
    logic [4:0]         inflight;              // issued but not yet completed (pipeline depth <= 12)
    // EPI = 2 issue state: chunk base row block / address, k = row block within the chunk, koff = k * groups
    logic [16:0]        crb, rb_count_r;
    logic [15:0]        cbase, koff;
    logic [1:0]         ik;
    logic [16:0]        irb;                   // row block of the slot being issued
    /* verilator lint_off UNUSEDSIGNAL */
    logic [15:0]        iaddr;                 // bank word of the slot being issued (low BANK_AW bits used)
    /* verilator lint_on UNUSEDSIGNAL */
    logic               islot;                 // slot carries a real row block (EPI = 2 bubbles: 0)
    logic               last_slot;

    assign cmd_ready = !busy && en;
    assign busy      = issuing || (inflight != 0);

    // pipeline stage 0 -> 1: memory read (registered), stage 1 -> 3: lanes
    logic                     s1_valid;
    logic [OUT_AW-1:0]        s1_idx;
    logic [LANES-1:0]         s1_mask;
    logic [LANES*256-1:0]     s1_codes;              // lane l = [256*l +: 256], one slice per lane bank (R4)
    logic [511:0]             s1_act;
    logic [LANES-1:0]         lane_ov;
    logic signed [31:0]       lane_dot [LANES];
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [31:0]       mx_lo [LANES];      // MXF: rtl/vz_mx_lane.sv dots (block 0 / block 1)
    logic signed [31:0]       mx_hi [LANES];
    /* verilator lint_on UNUSEDSIGNAL */
    logic [OUT_AW-1:0]        s2_idx, s3_idx;
    logic [LANES-1:0]         s2_mask, s3_mask;
    logic                     s1_first, s2_first, s3_first, s1_last, s2_last, s3_last;   // group 0 / last group
    logic [OUT_AW-1:0]        s1_rb, s2_rb, s3_rb;                                        // row block (EPI result word)
    logic                     s1_slot, s2_slot, s3_slot;                                  // EPI = 2: not a bubble

    generate
        if (EPI == 2) begin : g_iss2
            assign irb       = crb + 17'(ik);
            assign iaddr     = cbase + koff + 16'(g);
            assign islot     = irb < rb_count_r;
            assign last_slot = (g + 1 == groups_r) && (32'(ik) == IL - 1) && (crb + 17'(IL) >= rb_count_r);
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_iss;
            assign unused_iss = (^total) ^ (^wbase_r);
            /* verilator lint_on UNUSEDSIGNAL */
        end else begin : g_iss
            assign irb       = rb;
            assign iaddr     = wbase_r + idx[15:0];
            assign islot     = 1'b1;
            assign last_slot = (idx + 1 == total);
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_iss;
            assign unused_iss = (^rb_count_r) ^ (^crb) ^ (^cbase) ^ (^koff) ^ (^ik);
            /* verilator lint_on UNUSEDSIGNAL */
        end
    endgenerate

    logic [LANES-1:0] mask_now;
    always_comb
        for (int l = 0; l < LANES; l++) mask_now[l] = (32'(irb) * LANES + l) < 32'(rows_r);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            issuing <= 1'b0; fmt_r <= 1'b0; idx <= '0; total <= '0; g <= '0; rb <= '0; groups_r <= '0; rows_r <= '0; wbase_r <= '0;
            err_code <= 4'd0; s1_valid <= 1'b0; s1_idx <= '0; s1_mask <= '0;
            s1_first <= 1'b0; s1_last <= 1'b0; s1_rb <= '0; s1_slot <= 1'b0;
            crb <= '0; rb_count_r <= '0; cbase <= '0; koff <= '0; ik <= '0;
        end else begin
            if (en) s1_valid <= 1'b0;
            if (cmd_valid && cmd_ready) begin
                if (cmd_err != 0)               err_code <= cmd_err;
                else if (cmd_op == OP_CLRERR)   err_code <= 4'd0;
                else if (is_qmv) begin
                    fmt_r <= (cmd_op == OP_QMVX);
                    issuing <= 1'b1; idx <= '0; total <= n_issue; g <= '0; rb <= '0;
                    groups_r <= cmd_groups; rows_r <= cmd_rows; wbase_r <= cmd_wbase;
                    crb <= '0; rb_count_r <= rb_count; cbase <= cmd_wbase; koff <= '0; ik <= '0;
                end
            end
            if (wr_valid && busy)             err_code <= 4'd6;
            else if (wr_valid && !wr_in_range) err_code <= 4'd7;
            if (issuing && en) begin
                s1_valid <= 1'b1;
                s1_idx   <= idx[OUT_AW-1:0];
                s1_mask  <= mask_now;
                s1_first <= (g == 0);
                s1_last  <= (g + 1 == groups_r);
                s1_rb    <= irb[OUT_AW-1:0];
                s1_slot  <= islot;
                if (last_slot) issuing <= 1'b0;
                idx <= idx + 1;
                if (EPI == 2) begin
                    if (32'(ik) == IL - 1) begin
                        ik <= '0; koff <= '0;
                        if (g + 1 == groups_r) begin
                            g <= '0; crb <= crb + 17'(IL); cbase <= cbase + 16'(IL) * 16'(groups_r);
                        end else g <= g + 1;
                    end else begin
                        ik <= ik + 2'd1; koff <= koff + 16'(groups_r);
                    end
                end else begin
                    if (g + 1 == groups_r) begin g <= '0; rb <= rb + 1; end else g <= g + 1;
                end
            end
        end
    end

    // synchronous memory reads for the issue (one word per lane bank + one activation word)
    generate
        if (MEM == 1) begin : g_act_sram
            // single port: a write (only while idle) takes the port; otherwise read g every cycle (g is stable while
            // stalled, so no output hold is needed)
            logic act_we;
            assign act_we = wr_valid && !wr_meta && !busy && wr_in_range && wr_sel;
            vz_sram_1p #(.DEPTH(2**ACT_AW), .WIDTH(512)) u_act(.clk(clk), .en(1'b1), .we(act_we),
                .addr(act_we ? wr_addr[ACT_AW-1:0] : ACT_AW'(g)), .din(wr_data), .bm({512{1'b1}}), .dout(s1_act),
                .tst_i(tst_i), .tst_o(t_o[0]));
        end else begin : g_act_ff
            if (MEM != 0) begin : g_t0
                assign t_o[0] = 1'b0;
            end
            always_ff @(posedge clk)
                if (en) s1_act <= actbuf[ACT_AW'(g)];      // codes: read in g_cw1 / g_cw2

            // host / DMA writes (ignored while busy: hazard, error 6; or out of range: error 7)
            always_ff @(posedge clk) begin
                if (wr_valid && !wr_meta && !busy && wr_in_range && wr_sel) actbuf[wr_addr[ACT_AW-1:0]] <= wr_data;
            end
        end
    endgenerate
    generate
        // R4: one memory per lane (identical behaviour to the former 2-D array bank[LANES][...], whose LANES read
        // ports in one array made Yosys memory_libmap run out of memory on the whole engine)
        logic wr_codes;
        assign wr_codes = wr_valid && !wr_meta && !busy && wr_in_range && !wr_sel;
        if (MEM != 0) begin : g_cw_sram
            // one single-port SRAM per lane (CW = 1 only); write while idle, else read iaddr every cycle
            for (genvar l = 0; l < LANES; l++) begin : lb
                logic we_l;
                assign we_l = wr_codes && wr_addr[BANK_AW +: LB] == LB'(l);
                vz_sram_1p #(.DEPTH(2**BANK_AW), .WIDTH(256)) u_codes(.clk(clk), .en(1'b1), .we(we_l),
                    .addr(we_l ? wr_addr[BANK_AW-1:0] : BANK_AW'(iaddr)), .din(wr_data[255:0]), .bm({256{1'b1}}),
                    .dout(s1_codes[256*l +: 256]), .tst_i(tst_i), .tst_o(t_cw[l]));
            end
        end else if (CW == 1) begin : g_cw1
            for (genvar l = 0; l < LANES; l++) begin : lb
                logic [255:0] bank [2**BANK_AW];
                logic [255:0] rq;
                always_ff @(posedge clk) begin
                    if (en) rq <= bank[BANK_AW'(iaddr)];
                    if (wr_codes && wr_addr[BANK_AW +: LB] == LB'(l)) bank[wr_addr[BANK_AW-1:0]] <= wr_data[255:0];
                end
                assign s1_codes[256*l +: 256] = rq;
            end
        end else begin : g_cw2
            logic [BANK_AW-1:0] w0, w1;
            assign w0 = wr_addr[BANK_AW-1:0];
            assign w1 = w0 + BANK_AW'(1);
            for (genvar l = 0; l < LANES; l++) begin : lb
                logic [255:0] bank0 [2**(BANK_AW-1)];         // even words
                logic [255:0] bank1 [2**(BANK_AW-1)];         // odd words
                logic [255:0] rq;
                logic         sel;
                assign sel = wr_codes && wr_addr[BANK_AW +: LB] == LB'(l);
                always_ff @(posedge clk) begin
                    if (en) rq <= iaddr[0] ? bank1[iaddr[BANK_AW-1:1]] : bank0[iaddr[BANK_AW-1:1]];
                    if (sel) begin
                        if (w0[0]) bank1[w0[BANK_AW-1:1]] <= wr_data[255:0];
                        else       bank0[w0[BANK_AW-1:1]] <= wr_data[255:0];
                        if (wr_mcnt == 4'd2) begin
                            if (w1[0]) bank1[w1[BANK_AW-1:1]] <= wr_data[511:256];
                            else       bank0[w1[BANK_AW-1:1]] <= wr_data[511:256];
                        end
                    end
                end
                assign s1_codes[256*l +: 256] = rq;
            end
        end
    endgenerate

    // lanes
    genvar gl;
    generate
        for (gl = 0; gl < LANES; gl++) begin : lanes
            vz_qmv_lane u_lane (.clk(clk), .rst_n(rst_n), .en(en), .in_valid(s1_valid), .codes(s1_codes[256*gl +: 256]), .act(s1_act),
                                .out_valid(lane_ov[gl]), .dot(lane_dot[gl]));
            if (MXF != 0) begin : g_mx
                /* verilator lint_off UNUSEDSIGNAL */
                logic mx_ov;
                /* verilator lint_on UNUSEDSIGNAL */
                vz_mx_lane u_mx (.clk(clk), .rst_n(rst_n), .en(en), .in_valid(s1_valid), .codes(s1_codes[256*gl +: 256]),
                                 .act(s1_act), .out_valid(mx_ov), .dot_lo(mx_lo[gl]), .dot_hi(mx_hi[gl]));
            end else begin : g_nomx
                assign mx_lo[gl] = '0;
                assign mx_hi[gl] = '0;
            end
        end
    endgenerate

    // index / mask follow the lane pipeline (2 stages)
    always_ff @(posedge clk)
        if (en) begin
            s2_idx <= s1_idx; s2_mask <= s1_mask; s2_first <= s1_first; s2_last <= s1_last; s2_rb <= s1_rb; s2_slot <= s1_slot;
            s3_idx <= s2_idx; s3_mask <= s2_mask; s3_first <= s2_first; s3_last <= s2_last; s3_rb <= s2_rb; s3_slot <= s2_slot;
        end

    // result write-back + in-flight tracking + done pulse + cycle counter
    logic wb, cpl;                                // cpl: one completion per issued (row block, group)
    assign wb = lane_ov[0];                       // all lanes run in lock-step
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_ov;
    assign unused_ov = ^lane_ov[LANES-1:1];
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            inflight <= '0; done <= 1'b0; perf_cycles <= '0;
        end else begin
            done <= 1'b0;
            if (en) inflight <= inflight + 5'(issuing) - 5'(cpl);
            if (cmd_valid && cmd_ready && cmd_op == OP_QMV && cmd_err == 0) perf_cycles <= '0;
            else if (busy) perf_cycles <= perf_cycles + 1;
            if (en && cpl && !issuing && inflight == 1) done <= 1'b1;
        end
    end

    // result buffers: one simple dual-port memory per lane (write from the lane / epilogue, read from the host port)
    logic signed [31:0] rd_lane [LANES];
    logic               rd_ok;
    logic [LB-1:0]      rd_sel;
    genvar go;
    generate
        if (EPI == 0) begin : g_int
            assign cpl = wb;
            for (go = 0; go < LANES; go++) begin : obuf
                logic signed [31:0] mem [2**OUT_AW];
                always_ff @(posedge clk) begin
                    if (en && wb && s3_mask[go]) mem[s3_idx] <= lane_dot[go];
                    rd_lane[go] <= mem[rd_addr[OUT_AW-1:0]];
                end
            end
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_epi;
            assign unused_epi = wr_meta ^ s3_first ^ s3_last ^ (^s3_rb) ^ s3_slot;
            /* verilator lint_on UNUSEDSIGNAL */
        end else if (EPI == 1) begin : g_epi
            // scale/min per bank word, sx/xs per activation group, read in the same cycle as codes / activations
            logic [63:0] s1_am, s2_am, s3_am;
            logic [31:0] s1_wm [LANES];
            logic [31:0] s2_wm [LANES];
            logic [31:0] s3_wm [LANES];
            logic [63:0] ameta [2**ACT_AW];
            if (MEM == 1) begin : g_am_sram
                logic am_we;
                assign am_we = wr_valid && wr_meta && wr_sel && !busy && wr_in_range;
                vz_sram_1p #(.DEPTH(2**ACT_AW), .WIDTH(64)) u_am(.clk(clk), .en(1'b1), .we(am_we),
                    .addr(am_we ? wr_addr[ACT_AW-1:0] : ACT_AW'(g)), .din(wr_data[63:0]), .bm({64{1'b1}}), .dout(s1_am),
                    .tst_i(tst_i), .tst_o(t_o[1]));
            end else begin : g_am_ff
                if (MEM != 0) begin : g_t1
                    assign t_o[1] = 1'b0;
                end
                always_ff @(posedge clk) begin
                    if (wr_valid && wr_meta && wr_sel && !busy && wr_in_range) ameta[wr_addr[ACT_AW-1:0]] <= wr_data[63:0];
                    if (en) s1_am <= ameta[ACT_AW'(g)];
                end
            end
            always_ff @(posedge clk)
                if (en) begin
                    s2_am <= s1_am; s3_am <= s2_am;
                    for (int l = 0; l < LANES; l++) begin s2_wm[l] <= s1_wm[l]; s3_wm[l] <= s2_wm[l]; end
                end
            logic e1_valid;
            logic e1_first, e1_last;
            logic [OUT_AW-1:0] e1_rb;
            logic [LANES-1:0]  e1_mask;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin e1_valid <= 1'b0; e1_first <= 1'b0; e1_last <= 1'b0; e1_rb <= '0; e1_mask <= '0; end
                else if (en) begin e1_valid <= wb; e1_first <= s3_first; e1_last <= s3_last; e1_rb <= s3_rb; e1_mask <= s3_mask; end
            end
            assign cpl = e1_valid;
            /* verilator lint_off UNUSEDSIGNAL */
            logic [32*LANES-1:0] y_all;                   // MEM != 0: epilogue outputs of all lanes (one SRAM word)
            /* verilator lint_on UNUSEDSIGNAL */
            if (MEM != 0) begin : g_wm_sram
                // weight meta of ALL lanes in one SRAM word (all lanes read the same iaddr); lane = bit-mask slice
                logic wm_we;
                logic [32*LANES-1:0] wm_q, wm_bm;
                assign wm_we = wr_valid && wr_meta && !wr_sel && !busy && wr_in_range;
                for (genvar l = 0; l < LANES; l++) begin : bmk
                    assign wm_bm[32*l +: 32] = {32{wr_addr[BANK_AW +: LB] == LB'(l)}};
                    assign s1_wm[l] = wm_q[32*l +: 32];
                end
                vz_sram_1p #(.DEPTH(2**BANK_AW), .WIDTH(32*LANES)) u_wm(.clk(clk), .en(1'b1), .we(wm_we),
                    .addr(wm_we ? wr_addr[BANK_AW-1:0] : BANK_AW'(iaddr)), .din({LANES{wr_data[31:0]}}), .bm(wm_bm),
                    .dout(wm_q), .tst_i(tst_i), .tst_o(t_o[2]));
                // results of ALL lanes in one SRAM word (all lanes write the same row block); host read when no write
                logic r_we;
                logic [32*LANES-1:0] r_bm, r_q;
                assign r_we = en && e1_valid && e1_last && (|e1_mask);
                for (genvar l = 0; l < LANES; l++) begin : rbm
                    assign r_bm[32*l +: 32] = {32{e1_mask[l]}};
                    assign rd_lane[l] = r_q[32*l +: 32];
                end
                vz_sram_1p #(.DEPTH(2**OUT_AW), .WIDTH(32*LANES)) u_res(.clk(clk), .en(1'b1), .we(r_we),
                    .addr(r_we ? e1_rb : rd_addr[OUT_AW-1:0]), .din(y_all), .bm(r_bm), .dout(r_q),
                    .tst_i(tst_i), .tst_o(t_o[3]));
            end
            for (go = 0; go < LANES; go++) begin : obuf
                if (MEM != 0) begin : g_mws
                end else if (MW == 1) begin : g_mw1
                    logic [31:0] wmeta [2**BANK_AW];
                    always_ff @(posedge clk) begin
                        if (wr_valid && wr_meta && !wr_sel && !busy && wr_in_range && 32'(wr_addr[BANK_AW +: LB]) == go)
                            wmeta[wr_addr[BANK_AW-1:0]] <= wr_data[31:0];
                        if (en) s1_wm[go] <= wmeta[BANK_AW'(iaddr)];
                    end
                end else begin : g_mw8
                    // 8 sub-banks by word mod 8; entry i of a write goes to word wr_addr + i
                    logic [31:0] wsub [8][2**(BANK_AW-3)];
                    logic [BANK_AW-1:0] w0;
                    assign w0 = wr_addr[BANK_AW-1:0];
                    for (genvar j = 0; j < 8; j++) begin : sb
                        logic [2:0] ei;                           // entry index that lands in sub-bank j
                        /* verilator lint_off UNUSEDSIGNAL */
                        logic [BANK_AW-1:0] wj;                   // its word (low 3 bits = j by construction)
                        /* verilator lint_on UNUSEDSIGNAL */
                        assign ei = 3'(j) - w0[2:0];
                        assign wj = w0 + BANK_AW'(ei);
                        always_ff @(posedge clk)
                            if (wr_valid && wr_meta && !wr_sel && !busy && wr_in_range &&
                                32'(wr_addr[BANK_AW +: LB]) == go && {1'b0, ei} < wr_mcnt)
                                wsub[j][wj[BANK_AW-1:3]] <= wr_data[32*ei +: 32];
                    end
                    always_ff @(posedge clk)
                        if (en) s1_wm[go] <= wsub[iaddr[2:0]][iaddr[BANK_AW-1:3]];
                end
                // epilogue datapath of this lane (rtl/vz_epi_lane.sv)
                logic [31:0] y_n;
                vz_epi_lane u_epi (.clk(clk), .en(en), .in_valid(wb), .dot(fmt_r ? mx_lo[go] : lane_dot[go]), .mx(fmt_r),
                                   .dot_hi(mx_hi[go]), .wmeta(s3_wm[go]), .ameta(s3_am),
                                   .acc_valid(e1_valid), .first(e1_first), .y(y_n));
                assign y_all[32*go +: 32] = y_n;
                if (MEM == 0) begin : g_res_ff
                    logic [31:0] mem [2**OUT_AW];
                    always_ff @(posedge clk) begin
                        if (en && e1_valid && e1_last && e1_mask[go]) mem[e1_rb] <= y_n;
                        rd_lane[go] <= mem[rd_addr[OUT_AW-1:0]];
                    end
                end
            end
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_idx;
            assign unused_idx = ^s3_idx ^ s3_slot;
            /* verilator lint_on UNUSEDSIGNAL */
        end else begin : g_epi2
            // EPI = 2: pipelined epilogue (rtl/vz_epi_pipe.sv), row-interleaved issue order (see header)
            logic [63:0] s1_am, s2_am, s3_am;
            logic [31:0] s1_wm [LANES];
            logic [31:0] s2_wm [LANES];
            logic [31:0] s3_wm [LANES];
            logic [63:0] ameta [2**ACT_AW];
            always_ff @(posedge clk) begin
                if (wr_valid && wr_meta && wr_sel && !busy && wr_in_range) ameta[wr_addr[ACT_AW-1:0]] <= wr_data[63:0];
                if (en) begin
                    s1_am <= ameta[ACT_AW'(g)];
                    s2_am <= s1_am; s3_am <= s2_am;
                    for (int l = 0; l < LANES; l++) begin s2_wm[l] <= s1_wm[l]; s3_wm[l] <= s2_wm[l]; end
                end
            end
            logic [LANES-1:0] tok_o;
            assign cpl = tok_o[0];                       // all lanes run in lock-step
            for (go = 0; go < LANES; go++) begin : obuf
                logic [31:0] wmeta [2**BANK_AW];
                always_ff @(posedge clk) begin
                    if (wr_valid && wr_meta && !wr_sel && !busy && wr_in_range && 32'(wr_addr[BANK_AW +: LB]) == go)
                        wmeta[wr_addr[BANK_AW-1:0]] <= wr_data[31:0];
                    if (en) s1_wm[go] <= wmeta[BANK_AW'(iaddr)];
                end
                logic [31:0]       y_o;
                logic              v_o;
                logic [OUT_AW:0]   tag_o;                // {row of this lane valid, row block}
                vz_epi_pipe #(.TW(OUT_AW + 1)) u_epi (
                    .clk(clk), .rst_n(rst_n), .en(en), .tok_in(wb), .in_valid(s3_slot & s3_mask[go]),
                    .first(s3_first), .last(s3_last), .tag({s3_mask[go], s3_rb}), .dot(lane_dot[go]),
                    .wmeta(s3_wm[go]), .ameta(s3_am), .tok_out(tok_o[go]), .out_valid(v_o), .out_tag(tag_o), .y(y_o));
                logic [31:0] mem [2**OUT_AW];
                always_ff @(posedge clk) begin
                    if (en && v_o && tag_o[OUT_AW]) mem[tag_o[OUT_AW-1:0]] <= y_o;
                    rd_lane[go] <= mem[rd_addr[OUT_AW-1:0]];
                end
            end
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_idx;
            assign unused_idx = ^s3_idx ^ (^tok_o[LANES-1:1]);
            /* verilator lint_on UNUSEDSIGNAL */
        end
    endgenerate
    always_ff @(posedge clk) begin
        rd_ok  <= 32'(rd_addr) < 32'(LANES * 2**OUT_AW);
        rd_sel <= rd_addr[OUT_AW +: LB];
    end
    assign rd_data = rd_ok ? rd_lane[rd_sel] : '0;
endmodule
