// VOID ZERO RTL — network interface of one compute tile (ring node ID).
// Packet payload: [547:544] type, [543:512] addr, [511:0] data. Types:
//   1 WR_BANK  addr = {lane, word}, data[255:0] codes      2 WR_ACT addr = group, data = 64 x int8
//   3 CMD      data[43:40] op, [39:24] wbase, [23:8] rows, [7:0] groups
//   4 RDBK     data[15:0] words per lane to send back     -> one RESULT per word, lane-major
//   5 RESULT   (tile -> source of RDBK) addr = {lane, word}, data[31:0] = dot
//   6 DONE     (tile -> source of CMD)  data[3:0] = err_code, data[63:32] = cycles of the QMV
//   7 WR_WMETA addr = {lane, word}, data[31:0] = {min f16, scale f16}        (H1.2, only when EPI != 0)
//   8 WR_AMETA addr = group,        data[63:0] = {xs f32, sx f32}             (H1.2, only when EPI != 0)
// With EPI != 0 (on-tile epilogue, rtl/vz_tile.sv) RESULT carries one fp32 value per row: addr = {lane, row block}.
// With EPI = 0 the node behaves exactly as before: types 7 / 8 are unknown (consumed, counted in proto_err).
// Flow control: writes are accepted only while the tile is idle; CMD and RDBK only when the node is idle. Unknown
// packet types and writes with an address >= 2^16 are consumed, dropped and counted (proto_err). Every CMD is answered by exactly one DONE (also when rejected).
module vz_tile_node #(
    parameter int ID = 1, parameter int FW = 556, parameter int EPI = 0,
    parameter int LANES = 4, parameter int BANK_AW = 11, parameter int ACT_AW = 6, parameter int OUT_AW = 10
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          ej_valid,
    input  logic [FW-1:0] ej_flit,
    output logic          ej_ready,
    output logic          inj_valid,
    output logic [FW-1:0] inj_flit,
    input  logic          inj_ready,
    output logic [15:0]   proto_err
);
    localparam int LB = $clog2(LANES);
    localparam logic [3:0] T_WRB = 4'd1, T_WRA = 4'd2, T_CMD = 4'd3, T_RDBK = 4'd4, T_RES = 4'd5, T_DONE = 4'd6,
                           T_WRWM = 4'd7, T_WRAM = 4'd8;

    /* verilator lint_off UNUSEDSIGNAL */
    logic [3:0]  dest_unused; assign dest_unused = ej_flit[FW-1 -: 4];     // routing field, used by the ring
    /* verilator lint_on UNUSEDSIGNAL */
    logic [3:0]  typ;  logic [31:0] addr; logic [511:0] data; logic [3:0] src;
    logic is_wr;
    logic is_meta;
    assign is_meta = (EPI != 0) && (typ == T_WRWM || typ == T_WRAM);
    assign is_wr = typ == T_WRB || typ == T_WRA || is_meta;
    assign typ = ej_flit[547:544]; assign addr = ej_flit[543:512]; assign data = ej_flit[511:0]; assign src = ej_flit[551:548];

    // tile
    logic wr_valid, cmd_valid, cmd_ready, busy, done; logic [3:0] err_code; logic [31:0] perf;
    logic [15:0] rd_addr; logic signed [31:0] rd_data;
    /* verilator lint_off UNUSEDSIGNAL */
    logic tst_unused;                       // memory test bus not used here
    /* verilator lint_on UNUSEDSIGNAL */
    vz_tile #(.EPI(EPI), .LANES(LANES), .BANK_AW(BANK_AW), .ACT_AW(ACT_AW), .OUT_AW(OUT_AW)) u_tile (
        .clk(clk), .rst_n(rst_n), .stall(1'b0),
        .wr_valid(wr_valid), .wr_sel(typ == T_WRA || typ == T_WRAM), .wr_meta(is_meta), .wr_addr(addr[15:0]), .wr_data(data), .wr_n(4'd0),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready), .cmd_op(data[43:40]), .cmd_wbase(data[39:24]),
        .cmd_rows(data[23:8]), .cmd_groups(data[7:0]),
        .busy(busy), .done(done), .err_code(err_code), .perf_cycles(perf), .rd_addr(rd_addr), .rd_data(rd_data), .tst_i(16'd0), .tst_o(tst_unused));

    typedef enum logic [2:0] { S_IDLE, S_CMD1, S_WAIT, S_DONE, S_RADDR, S_RDATA, S_RSEND } st_t;
    st_t st;
    logic [3:0]  reply_to;
    logic [15:0] rd_n, rd_word; logic [LB-1:0] rd_lane;
    logic signed [31:0] rd_val;

    always_comb begin
        ej_ready  = 1'b0; wr_valid = 1'b0; cmd_valid = 1'b0;
        if (ej_valid) begin
            unique case (typ)
                T_WRB, T_WRA, T_WRWM, T_WRAM:
                    if (is_wr) begin ej_ready = !busy && st == S_IDLE; wr_valid = ej_ready && addr[31:16] == 0; end
                    else ej_ready = 1'b1;                  // meta types without an epilogue: protocol error
                T_CMD:        begin ej_ready = cmd_ready && st == S_IDLE; cmd_valid = ej_ready; end
                T_RDBK:       ej_ready = !busy && st == S_IDLE;
                default:      ej_ready = 1'b1;           // consumed, counted as protocol error
            endcase
        end
    end

    assign rd_addr = 16'({rd_lane, rd_word[OUT_AW-1:0]});

    always_comb begin
        inj_valid = 1'b0; inj_flit = '0;
        inj_flit[FW-1 -: 4] = reply_to; inj_flit[FW-5 -: 4] = 4'(ID);
        if (st == S_DONE) begin
            inj_valid = 1'b1; inj_flit[547:544] = T_DONE; inj_flit[3:0] = err_code; inj_flit[63:32] = perf;
        end else if (st == S_RSEND) begin
            inj_valid = 1'b1; inj_flit[547:544] = T_RES; inj_flit[543:512] = 32'(rd_addr); inj_flit[31:0] = rd_val;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; reply_to <= '0; rd_n <= '0; rd_word <= '0; rd_lane <= '0; rd_val <= '0; proto_err <= '0;
        end else begin
            if (ej_valid && ej_ready && (!(is_wr || typ == T_CMD || typ == T_RDBK) || (is_wr && addr[31:16] != 0)))
                proto_err <= proto_err + 1;
            case (st)
                S_IDLE: begin
                    if (ej_valid && ej_ready && typ == T_CMD)  begin st <= S_CMD1; reply_to <= src; end
                    if (ej_valid && ej_ready && typ == T_RDBK) begin
                        reply_to <= src; rd_n <= data[15:0]; rd_word <= '0; rd_lane <= '0;
                        st <= (data[15:0] == 0) ? S_IDLE : S_RADDR;
                    end
                end
                S_CMD1:  st <= busy ? S_WAIT : S_DONE;      // rejected / NOP / CLRERR: answer at once
                S_WAIT:  if (done) st <= S_DONE;
                S_DONE:  if (inj_ready) st <= S_IDLE;
                S_RADDR: st <= S_RDATA;                      // rd_addr presented, data next cycle
                S_RDATA: begin rd_val <= rd_data; st <= S_RSEND; end
                S_RSEND: if (inj_ready) begin
                    if (rd_word + 1 == rd_n) begin
                        rd_word <= '0;
                        if (32'(rd_lane) == LANES - 1) st <= S_IDLE; else begin rd_lane <= rd_lane + 1; st <= S_RADDR; end
                    end else begin rd_word <= rd_word + 1; st <= S_RADDR; end
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
