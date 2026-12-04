// VOID ZERO RTL — Q6: mesh node agent of one engine2 (rtl/vz_engine2.sv) on the virtual-channel mesh
// (rtl/vz_mesh_vc.sv, V = 2). It turns request flits into engine host-port operations and produces response / data
// flits. Used by rtl/vz_multi_engine2.sv. HDL simulation (tests/test_rtl_multi_engine.py); no frequency claim.
//
// Flit (FW = 128): [127:124] dest x  [123:120] dest y  [119] VC  [118:115] cmd  [114:111] src x  [110:107] src y
//                  [106:96] tag  [95:64] addr  [63:32] d0  [31:0] d1
// Message classes (the deadlock-freedom argument, docs/VOID_ZERO_MULTI_ENGINE.md, tools/vz_mesh_cdg.py):
//   VC 1 = requests, in order per (source, destination):
//     1 WR    data memory[addr] = d1                       (refused while the engine runs: counted, still consumed)
//     2 IWL   instruction staging bits [63:0] = {d0, d1}
//     3 IWH   instruction memory[addr] = {d0, d1, staging}  (refused while running)
//     4 START start the engine; DONE goes to the requester (refused while running)
//     5 RD    -> RDATA (d1 = memory[addr], d0[0] = refused because running)
//     6 STAT  -> STATR (d0 = status, d1 = words received by WRD, addr = engine cycles)
//     7 COPY  send memory[addr .. addr + n) as WRD flits to node (d1[31:28], d1[27:24]) at d0 ..; n = d1[23:0];
//             then COPYDONE to the requester (d0[0] = refused because running)
//   VC 0 = data / responses, ALWAYS consumed by every node (never waits for anything):
//     8 WRD data memory[addr] = d1 (peer write from a COPY; refused while running: counted)   9 RDATA   10 STATR
//     11 DONE (d0 = {nonfinite, dma_err, qmv_err, err_code}, d1 = cycles)   12 COPYDONE
// The agent waits (holds VC 1 ejection) only while it produces VC 0 flits, and VC 0 is consumed unconditionally, so
// no dependency cycle exists: VC 0 depends on nothing, VC 1 depends only on VC 0.
module vz_engine2_node #(
    parameter int FW = 128,
    parameter int MX = 0,
    parameter int MY = 0
) (
    input  logic          clk,
    input  logic          rst_n,
    // mesh local port (router output -> agent, agent -> router input)
    input  logic          ej_valid,
    input  logic [FW-1:0] ej_flit,
    output logic [1:0]    ej_ready,
    output logic          inj_valid,
    output logic [FW-1:0] inj_flit,
    input  logic [1:0]    inj_ready,
    // engine host port
    output logic          imem_we,
    output logic [15:0]   imem_addr,
    output logic [127:0]  imem_data,
    output logic          h_we,
    output logic [31:0]   h_wa,
    output logic [31:0]   h_wd,
    output logic [31:0]   h_ra,
    input  logic [31:0]   h_rd,
    output logic          start,
    input  logic          busy,
    input  logic          done,
    input  logic [3:0]    err_code,
    input  logic [3:0]    qmv_err,
    input  logic [2:0]    dma_err,
    input  logic          nonfinite,
    input  logic [31:0]   cycles,
    // counters
    output logic [31:0]   rx_words,     // WRD words received (written or refused)
    output logic [31:0]   refused,      // requests / WRD refused because the engine was running
    output logic [31:0]   n_req         // VC 1 requests consumed
);
    localparam logic [3:0] C_WR = 4'd1, C_IWL = 4'd2, C_IWH = 4'd3, C_START = 4'd4, C_RD = 4'd5, C_STAT = 4'd6,
                           C_COPY = 4'd7, C_WRD = 4'd8, C_RDATA = 4'd9, C_STATR = 4'd10, C_DONE = 4'd11,
                           C_CDONE = 4'd12;
    localparam logic [2:0] S_IDLE = 3'd0, S_RD1 = 3'd1, S_RD2 = 3'd2, S_RESP = 3'd3, S_CP1 = 3'd4, S_CP2 = 3'd5,
                           S_CPW = 3'd6;
    logic [2:0]  st;
    logic [3:0]  e_cmd;
    logic        e_vc, run;
    logic [3:0]  e_sx, e_sy;
    assign e_vc  = ej_flit[119];
    assign e_cmd = ej_flit[118:115];
    assign e_sx  = ej_flit[114:111];
    assign e_sy  = ej_flit[110:107];
    assign run   = busy || start;

    logic        done_pend;
    logic [3:0]  ds_x, ds_y;                    // START requester (DONE destination)
    logic [3:0]  rq_x, rq_y;                    // current request's source
    logic [10:0] rq_tag;
    logic [31:0] rq_addr;
    logic [63:0] stage;
    logic [31:0] cp_src, cp_dst, cp_left;
    logic [3:0]  cp_x, cp_y;
    logic        cp_ref;

    // VC 0 is always accepted; VC 1 only when idle with nothing to send
    assign ej_ready = {st == S_IDLE && !done_pend && !inj_valid, 1'b1};

    function automatic logic [FW-1:0] mk(input logic [3:0] dx, input logic [3:0] dy, input logic [3:0] cmd,
                                         input logic [10:0] tag, input logic [31:0] a, input logic [31:0] d0,
                                         input logic [31:0] d1);
        mk = {dx, dy, 1'b0, cmd, 4'(MX), 4'(MY), tag, a, d0, d1};
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; inj_valid <= 1'b0; inj_flit <= '0; imem_we <= 1'b0; imem_addr <= '0; imem_data <= '0;
            h_we <= 1'b0; h_wa <= '0; h_wd <= '0; h_ra <= '0; start <= 1'b0; done_pend <= 1'b0; ds_x <= '0;
            ds_y <= '0; rq_x <= '0; rq_y <= '0; rq_tag <= '0; rq_addr <= '0; stage <= '0; cp_src <= '0; cp_dst <= '0;
            cp_left <= '0; cp_x <= '0; cp_y <= '0; cp_ref <= 1'b0; rx_words <= '0; refused <= '0; n_req <= '0;
        end else begin
            imem_we <= 1'b0; h_we <= 1'b0; start <= 1'b0;
            if (done) done_pend <= 1'b1;
            if (inj_valid && inj_ready[0]) inj_valid <= 1'b0;          // the agent injects on VC 0 only
            // ---- VC 0: always consumed (only WRD acts; responses addressed to an engine node are ignored)
            if (ej_valid && !e_vc && e_cmd == C_WRD) begin
                rx_words <= rx_words + 32'd1;
                if (run) refused <= refused + 32'd1;
                else begin h_we <= 1'b1; h_wa <= ej_flit[95:64]; h_wd <= ej_flit[31:0]; end
            end
            case (st)
                S_IDLE:
                    if (done_pend && !inj_valid) begin
                        done_pend <= 1'b0;
                        inj_valid <= 1'b1;
                        inj_flit  <= mk(ds_x, ds_y, C_DONE, '0, '0, {19'b0, nonfinite, 1'b0, dma_err, qmv_err, err_code},
                                        cycles);
                    end else if (ej_valid && e_vc && ej_ready[1]) begin
                        n_req <= n_req + 32'd1;
                        rq_x <= e_sx; rq_y <= e_sy; rq_tag <= ej_flit[106:96]; rq_addr <= ej_flit[95:64];
                        case (e_cmd)
                            C_WR:  if (run) refused <= refused + 32'd1;
                                   else begin h_we <= 1'b1; h_wa <= ej_flit[95:64]; h_wd <= ej_flit[31:0]; end
                            C_IWL: stage <= ej_flit[63:0];
                            C_IWH: if (run) refused <= refused + 32'd1;
                                   else begin imem_we <= 1'b1; imem_addr <= ej_flit[79:64];
                                              imem_data <= {ej_flit[63:0], stage}; end
                            C_START: if (run) refused <= refused + 32'd1;
                                     else begin start <= 1'b1; ds_x <= e_sx; ds_y <= e_sy; end
                            C_RD: if (run) begin
                                      refused <= refused + 32'd1; inj_valid <= 1'b1; st <= S_RESP;
                                      inj_flit <= mk(e_sx, e_sy, C_RDATA, ej_flit[106:96], ej_flit[95:64], 32'd1, '0);
                                  end else begin h_ra <= ej_flit[95:64]; st <= S_RD1; end
                            C_STAT: begin
                                inj_valid <= 1'b1; st <= S_RESP;
                                inj_flit <= mk(e_sx, e_sy, C_STATR, ej_flit[106:96], cycles,
                                               {15'b0, refused[3:0], run, nonfinite, dma_err, qmv_err, err_code}, rx_words);
                            end
                            C_COPY: begin
                                cp_src <= ej_flit[95:64]; cp_dst <= ej_flit[63:32]; cp_x <= ej_flit[31:28];
                                cp_y <= ej_flit[27:24]; cp_left <= {8'b0, ej_flit[23:0]}; cp_ref <= run;
                                if (run) refused <= refused + 32'd1;
                                st <= (run || ej_flit[23:0] == 24'd0) ? S_CPW : S_CP1;
                            end
                            default: ;                                 // unknown request: consumed, no effect
                        endcase
                    end
                S_RD1: st <= S_RD2;                                    // engine memory read latency (as vz_engine2_axi)
                S_RD2: begin
                    inj_valid <= 1'b1; st <= S_RESP;
                    inj_flit <= mk(rq_x, rq_y, C_RDATA, rq_tag, rq_addr, '0, h_rd);
                end
                S_RESP: if (!inj_valid || inj_ready[0]) st <= S_IDLE;
                S_CP1: if (!inj_valid || inj_ready[0]) begin h_ra <= cp_src; st <= S_CP2; end
                S_CP2: st <= S_CPW;                                    // h_rd valid in S_CPW (2 cycles after h_ra)
                S_CPW: begin
                    if (cp_ref || cp_left == 0) begin                  // finished (or refused): COPYDONE
                        if (!inj_valid || inj_ready[0]) begin
                            inj_valid <= 1'b1; st <= S_RESP;
                            inj_flit <= mk(rq_x, rq_y, C_CDONE, rq_tag, cp_dst, {31'b0, cp_ref}, '0);
                        end
                    end else if (!inj_valid || inj_ready[0]) begin
                        inj_valid <= 1'b1;
                        inj_flit  <= mk(cp_x, cp_y, C_WRD, rq_tag, cp_dst, '0, h_rd);
                        cp_src <= cp_src + 32'd1; cp_dst <= cp_dst + 32'd1; cp_left <= cp_left - 32'd1;
                        st <= (cp_left == 32'd1) ? S_CPW : S_CP1;
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
