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
module vz_tile #(
    parameter int EPI     = 0,
    parameter int LANES   = 4,
    parameter int BANK_AW = 10,      // words per lane bank = 2**BANK_AW (32 B each)
    parameter int ACT_AW  = 6,       // activation groups   = 2**ACT_AW  (K <= 64 * 2**ACT_AW)
    parameter int OUT_AW  = 10       // results per lane    = 2**OUT_AW
) (
    input  logic               clk,
    input  logic               rst_n,
    // write port (DMA target)
    input  logic               wr_valid,
    input  logic               wr_sel,
    input  logic               wr_meta,
    input  logic [15:0]        wr_addr,
    input  logic [511:0]       wr_data,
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
    output logic signed [31:0] rd_data
);
    localparam int LB = (LANES > 1) ? $clog2(LANES) : 1;
    localparam logic [3:0] OP_NOP = 4'd0, OP_QMV = 4'd1, OP_CLRERR = 4'd2;

    // ---------------------------------------------------------------- memories
    logic [255:0]        bank   [LANES][2**BANK_AW];
    logic [511:0]        actbuf [2**ACT_AW];

    // ---------------------------------------------------------------- command decode / checks
    logic [16:0] rb_count;                         // ceil(rows / LANES)
    logic [24:0] n_issue;                          // rb_count * groups
    assign rb_count = ({1'b0, cmd_rows} + 17'(LANES - 1)) >> LB;
    assign n_issue  = 25'(rb_count) * 25'(cmd_groups);

    logic wr_in_range;
    assign wr_in_range = wr_sel ? (32'(wr_addr) < 32'(2**ACT_AW)) : (32'(wr_addr) < 32'(LANES * 2**BANK_AW));

    logic [3:0] cmd_err;
    always_comb begin
        cmd_err = 4'd0;
        if (cmd_op == OP_QMV) begin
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
    logic [3:0]         inflight;              // issued but not yet written (pipeline depth 3)

    assign cmd_ready = !busy;
    assign busy      = issuing || (inflight != 0);

    // pipeline stage 0 -> 1: memory read (registered), stage 1 -> 3: lanes
    logic                     s1_valid;
    logic [OUT_AW-1:0]        s1_idx;
    logic [LANES-1:0]         s1_mask;
    logic [255:0]             s1_codes [LANES];
    logic [511:0]             s1_act;
    logic [LANES-1:0]         lane_ov;
    logic signed [31:0]       lane_dot [LANES];
    logic [OUT_AW-1:0]        s2_idx, s3_idx;
    logic [LANES-1:0]         s2_mask, s3_mask;
    logic                     s1_first, s2_first, s3_first, s1_last, s2_last, s3_last;   // group 0 / last group
    logic [OUT_AW-1:0]        s1_rb, s2_rb, s3_rb;                                        // row block (EPI result word)

    logic [LANES-1:0] mask_now;
    always_comb
        for (int l = 0; l < LANES; l++) mask_now[l] = (32'(rb) * LANES + l) < 32'(rows_r);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            issuing <= 1'b0; idx <= '0; total <= '0; g <= '0; rb <= '0; groups_r <= '0; rows_r <= '0; wbase_r <= '0;
            err_code <= 4'd0; s1_valid <= 1'b0; s1_idx <= '0; s1_mask <= '0;
            s1_first <= 1'b0; s1_last <= 1'b0; s1_rb <= '0;
        end else begin
            s1_valid <= 1'b0;
            if (cmd_valid && cmd_ready) begin
                if (cmd_err != 0)               err_code <= cmd_err;
                else if (cmd_op == OP_CLRERR)   err_code <= 4'd0;
                else if (cmd_op == OP_QMV) begin
                    issuing <= 1'b1; idx <= '0; total <= n_issue; g <= '0; rb <= '0;
                    groups_r <= cmd_groups; rows_r <= cmd_rows; wbase_r <= cmd_wbase;
                end
            end
            if (wr_valid && busy)             err_code <= 4'd6;
            else if (wr_valid && !wr_in_range) err_code <= 4'd7;
            if (issuing) begin
                s1_valid <= 1'b1;
                s1_idx   <= idx[OUT_AW-1:0];
                s1_mask  <= mask_now;
                s1_first <= (g == 0);
                s1_last  <= (g + 1 == groups_r);
                s1_rb    <= rb[OUT_AW-1:0];
                if (idx + 1 == total) issuing <= 1'b0;
                idx <= idx + 1;
                if (g + 1 == groups_r) begin g <= '0; rb <= rb + 1; end else g <= g + 1;
            end
        end
    end

    // synchronous memory reads for the issue (one word per lane bank + one activation word)
    always_ff @(posedge clk) begin
        for (int l = 0; l < LANES; l++) s1_codes[l] <= bank[l][BANK_AW'(wbase_r + idx[15:0])];
        s1_act <= actbuf[ACT_AW'(g)];
    end

    // host / DMA writes (ignored while busy: hazard, error 6; or out of range: error 7)
    always_ff @(posedge clk) begin
        if (wr_valid && !wr_meta && !busy && wr_in_range) begin
            if (!wr_sel) bank[wr_addr[BANK_AW +: LB]][wr_addr[BANK_AW-1:0]] <= wr_data[255:0];
            else         actbuf[wr_addr[ACT_AW-1:0]] <= wr_data;
        end
    end

    // lanes
    genvar gl;
    generate
        for (gl = 0; gl < LANES; gl++) begin : lanes
            vz_qmv_lane u_lane (.clk(clk), .rst_n(rst_n), .in_valid(s1_valid), .codes(s1_codes[gl]), .act(s1_act),
                                .out_valid(lane_ov[gl]), .dot(lane_dot[gl]));
        end
    endgenerate

    // index / mask follow the lane pipeline (2 stages)
    always_ff @(posedge clk) begin
        s2_idx <= s1_idx; s2_mask <= s1_mask; s2_first <= s1_first; s2_last <= s1_last; s2_rb <= s1_rb;
        s3_idx <= s2_idx; s3_mask <= s2_mask; s3_first <= s2_first; s3_last <= s2_last; s3_rb <= s2_rb;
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
            inflight <= inflight + 4'(issuing) - 4'(cpl);
            if (cmd_valid && cmd_ready && cmd_op == OP_QMV && cmd_err == 0) perf_cycles <= '0;
            else if (busy) perf_cycles <= perf_cycles + 1;
            if (cpl && !issuing && inflight == 1) done <= 1'b1;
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
                    if (wb && s3_mask[go]) mem[s3_idx] <= lane_dot[go];
                    rd_lane[go] <= mem[rd_addr[OUT_AW-1:0]];
                end
            end
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_epi;
            assign unused_epi = wr_meta ^ s3_first ^ s3_last ^ (^s3_rb);
            /* verilator lint_on UNUSEDSIGNAL */
        end else begin : g_epi
            // scale/min per bank word, sx/xs per activation group, read in the same cycle as codes / activations
            logic [63:0] s1_am, s2_am, s3_am;
            logic [31:0] s1_wm [LANES];
            logic [31:0] s2_wm [LANES];
            logic [31:0] s3_wm [LANES];
            logic [63:0] ameta [2**ACT_AW];
            always_ff @(posedge clk) begin
                if (wr_valid && wr_meta && wr_sel && !busy && wr_in_range) ameta[wr_addr[ACT_AW-1:0]] <= wr_data[63:0];
                s1_am <= ameta[ACT_AW'(g)];
                s2_am <= s1_am; s3_am <= s2_am;
                for (int l = 0; l < LANES; l++) begin s2_wm[l] <= s1_wm[l]; s3_wm[l] <= s2_wm[l]; end
            end
            logic e1_valid;
            logic e1_first, e1_last;
            logic [OUT_AW-1:0] e1_rb;
            logic [LANES-1:0]  e1_mask;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin e1_valid <= 1'b0; e1_first <= 1'b0; e1_last <= 1'b0; e1_rb <= '0; e1_mask <= '0; end
                else begin e1_valid <= wb; e1_first <= s3_first; e1_last <= s3_last; e1_rb <= s3_rb; e1_mask <= s3_mask; end
            end
            assign cpl = e1_valid;
            for (go = 0; go < LANES; go++) begin : obuf
                logic [31:0] wmeta [2**BANK_AW];
                always_ff @(posedge clk) begin
                    if (wr_valid && wr_meta && !wr_sel && !busy && wr_in_range && 32'(wr_addr[BANK_AW +: LB]) == go)
                        wmeta[wr_addr[BANK_AW-1:0]] <= wr_data[31:0];
                    s1_wm[go] <= wmeta[BANK_AW'(wbase_r + idx[15:0])];
                end
                // epilogue datapath of this lane (rtl/vz_epi_lane.sv)
                logic [31:0] y_n;
                vz_epi_lane u_epi (.clk(clk), .in_valid(wb), .dot(lane_dot[go]), .wmeta(s3_wm[go]), .ameta(s3_am),
                                   .acc_valid(e1_valid), .first(e1_first), .y(y_n));
                logic [31:0] mem [2**OUT_AW];
                always_ff @(posedge clk) begin
                    if (e1_valid && e1_last && e1_mask[go]) mem[e1_rb] <= y_n;
                    rd_lane[go] <= mem[rd_addr[OUT_AW-1:0]];
                end
            end
            /* verilator lint_off UNUSEDSIGNAL */
            logic unused_idx;
            assign unused_idx = ^s3_idx;
            /* verilator lint_on UNUSEDSIGNAL */
        end
    endgenerate
    always_ff @(posedge clk) begin
        rd_ok  <= 32'(rd_addr) < 32'(LANES * 2**OUT_AW);
        rd_sel <= rd_addr[OUT_AW +: LB];
    end
    assign rd_data = rd_ok ? rd_lane[rd_sel] : '0;
endmodule
