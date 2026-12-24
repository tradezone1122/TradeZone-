// VZP-1 FPGA prototype top (vendor-neutral: no PLL, no vendor primitives; the board file adds pins, clock buffers and
// an optional PLL). The whole VZP-1 chip core (rtl/vzp1_top.sv, unchanged) runs in the FPGA together with the FPGA
// companion endpoint (rtl/vzp1_link_fpga.sv) and its memory (inferred RAM, 2**MAW words, initialised from
// MEM_HEX: boot image + job + VZX-H program + weights, written by tools/vzp1_sim.py fpga_image). The link pins are
// wired inside the FPGA, so the prototype exercises the protocol logic but NOT the chip's pads or board traces.
// The SRAM macros are replaced by fpga/vzp1_fpga_sram.sv. The boot ROM is initialised from vzp1_rom.hex (SYNTHESIS).
// Board pins: clk (core clock, e.g. 25 MHz), lk_clk (second, unrelated clock, e.g. 33 MHz; may be the same net as clk
// if the board has one oscillator), rst_btn_n, uart_txd / uart_rxd, JTAG (tck tms tdi trst_n tdo),
// led[7:0]: [0] job finished, [1] finished with code 0, [7:2] low bits of the end code; link_err (link endpoint error count != 0).
module vzp1_fpga_top #(
    parameter int MAW = 16,
    parameter MEM_HEX = "vzp1_fpga_mem.hex"
) (
    input  logic       clk,
    input  logic       lk_clk,
    input  logic       rst_btn_n,
    output logic       uart_txd,
    input  logic       uart_rxd,
    input  logic       tck, tms, tdi, trst_n,
    output logic       tdo,
    output logic [7:0] led,
    output logic       link_err
);
    logic lk_rst_o, lk_tx_v, lk_tx_rdy, lk_rx_v, lk_rx_rdy, tdo_oe, con_valid, dbg_end, rvfi_valid, rvfi_trap;
    logic [7:0] lk_tx_d, lk_rx_d, con_data;
    logic [31:0] dbg_code, rvfi_pc, rvfi_cause;
    vzp1_top u_chip(.clk, .por_n(rst_btn_n), .ext_irq(1'b0), .tck, .tms, .tdi, .trst_n, .tdo(tdo), .tdo_oe,
        .uart_txd, .uart_rxd, .lk_clk, .lk_rst_o, .lk_tx_d, .lk_tx_v, .lk_tx_rdy, .lk_rx_d, .lk_rx_v, .lk_rx_rdy,
        .con_valid, .con_data, .dbg_end, .dbg_code, .rvfi_valid, .rvfi_pc, .rvfi_trap, .rvfi_cause);
    // FPGA-local reset of the endpoint: button, synchronised to lk_clk
    logic [1:0] fr;
    always_ff @(posedge lk_clk or negedge rst_btn_n)
        if (!rst_btn_n) fr <= 2'b11; else fr <= {fr[0], 1'b0};
    logic m_en, m_we, m_rvalid; logic [MAW-1:0] m_addr; logic [31:0] m_wdata, m_rdata, n_req, n_err;
    vzp1_link_fpga #(.MAW(MAW)) u_ep(.lk_clk, .lk_rst(lk_rst_o), .rst(fr[1]), .lk_tx_d, .lk_tx_v, .lk_tx_rdy, .lk_rx_d,
        .lk_rx_v, .lk_rx_rdy, .m_en, .m_we, .m_addr, .m_wdata, .m_ready(1'b1), .m_rdata, .m_rvalid,
        .t_crc_flip(1'b0), .t_mute(1'b0), .t_seq_flip(1'b0), .n_req, .n_err);
    // companion memory: single port, read latency 1
    logic [31:0] mem [1 << MAW];
    initial $readmemh(MEM_HEX, mem);
    always_ff @(posedge lk_clk) begin
        m_rvalid <= 1'b0;
        if (m_en) begin
            if (m_we) mem[m_addr] <= m_wdata;
            else begin m_rdata <= mem[m_addr]; m_rvalid <= 1'b1; end
        end
    end
    assign link_err = n_err != 0;
    always_ff @(posedge clk or negedge rst_btn_n)
        if (!rst_btn_n) led <= '0;
        else if (dbg_end) led <= {dbg_code[5:0], dbg_code == 32'd0, 1'b1};
    logic unused;
    assign unused = ^{tdo_oe, con_valid, con_data, rvfi_valid, rvfi_pc, rvfi_trap, rvfi_cause, n_req};
endmodule
