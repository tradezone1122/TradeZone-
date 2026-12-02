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
module vz_tile #(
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
            else if (n_issue > 25'(2**OUT_AW))                                  cmd_err = 4'd5;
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

    logic [LANES-1:0] mask_now;
    always_comb
        for (int l = 0; l < LANES; l++) mask_now[l] = (32'(rb) * LANES + l) < 32'(rows_r);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            issuing <= 1'b0; idx <= '0; total <= '0; g <= '0; rb <= '0; groups_r <= '0; rows_r <= '0; wbase_r <= '0;
            err_code <= 4'd0; s1_valid <= 1'b0; s1_idx <= '0; s1_mask <= '0;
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
        if (wr_valid && !busy && wr_in_range) begin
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
        s2_idx <= s1_idx; s2_mask <= s1_mask;
        s3_idx <= s2_idx; s3_mask <= s2_mask;
    end

    // result write-back + in-flight tracking + done pulse + cycle counter
    logic wb;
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
            inflight <= inflight + 4'(issuing) - 4'(wb);
            if (cmd_valid && cmd_ready && cmd_op == OP_QMV && cmd_err == 0) perf_cycles <= '0;
            else if (busy) perf_cycles <= perf_cycles + 1;
            if (wb && !issuing && inflight == 1) done <= 1'b1;
        end
    end

    // result buffers: one simple dual-port memory per lane (write from the lane, read from the host port)
    logic signed [31:0] rd_lane [LANES];
    logic               rd_ok;
    logic [LB-1:0]      rd_sel;
    genvar go;
    generate
        for (go = 0; go < LANES; go++) begin : obuf
            logic signed [31:0] mem [2**OUT_AW];
            always_ff @(posedge clk) begin
                if (wb && s3_mask[go]) mem[s3_idx] <= lane_dot[go];
                rd_lane[go] <= mem[rd_addr[OUT_AW-1:0]];
            end
        end
    endgenerate
    always_ff @(posedge clk) begin
        rd_ok  <= 32'(rd_addr) < 32'(LANES * 2**OUT_AW);
        rd_sel <= rd_addr[OUT_AW +: LB];
    end
    assign rd_data = rd_ok ? rd_lane[rd_sel] : '0;
endmodule
