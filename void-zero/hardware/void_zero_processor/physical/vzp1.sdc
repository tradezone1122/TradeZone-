# VZP-1 core constraints (OpenROAD / OpenSTA). Targets, not sign-off: core 33 MHz, link 50 MHz, JTAG 10 MHz.
# Core history: 20 ns first (placed STA: wns -91.8 ns on the QMV quantiser dividers mx -> inv, -8.3 ns on the
# quantiser multiply / round -> isum and the epilogue t_r); now 30 ns with the divider multicycle below.
# The three clocks are unrelated (CDC through vzp1_async_fifo / the JTAG toggle handshake): asynchronous groups.
create_clock -name clk    -period 30.0  [get_ports clk]
create_clock -name lk_clk -period 20.0  [get_ports lk_clk]
create_clock -name tck    -period 100.0 [get_ports tck]
set_clock_groups -asynchronous -group {clk} -group {lk_clk} -group {tck}
# uncertainty: 0.5 ns setup; 0.1 ns hold (a 0.5 ns hold uncertainty made CTS insert 24,198 hold buffers on 22,238
# endpoints in the first 30 ns run)
set_clock_uncertainty -setup 0.5 [all_clocks]
set_clock_uncertainty -hold 0.1 [all_clocks]
# link pins are registered on lk_clk (VZP1_LINK_PROTOCOL.md); board / pad budget: 30 % of the period each way
set_input_delay  6.0 -clock lk_clk [get_ports {lk_tx_rdy lk_rx_d* lk_rx_v}]
set_output_delay 6.0 -clock lk_clk [get_ports {lk_rst_o lk_tx_d* lk_tx_v lk_rx_rdy}]
set_input_delay  30.0 -clock tck [get_ports {tms tdi}]
set_output_delay 30.0 -clock tck [get_ports {tdo tdo_oe}]
# por_n, trst_n, ext_irq, uart_rxd are synchronised inside; uart_txd and the simulation-only observation ports are
# not timed
set_false_path -from [get_ports {por_n trst_n ext_irq uart_rxd}]
set_false_path -to [get_ports {uart_txd con_* dbg_* rvfi_*}]
set_driving_cell -lib_cell sg13g2_buf_4 -pin X [all_inputs]
set_load 0.05 [all_outputs]
# QMV quantiser dividers: vz_qmv_unit DIVW = 4 (vzp1_top QDIVW) holds mx for 5 cycles before inv / sxv load
# (rtl/vz_qmv_unit.sv S_DIV), so mx -> inv / sxv is a 5-cycle setup path. Flops are found through their Q nets
# (the flattened netlist keeps the RTL register names on the nets).
proc vzp1_q_cells {pat} { get_cells -of_objects [get_pins -of_objects [get_nets $pat] -filter "direction == output"] }
set qmv_mx  [vzp1_q_cells {u_eng.eng.qmv.mx[*]}]
set qmv_inv [vzp1_q_cells {u_eng.eng.qmv.inv[*] u_eng.eng.qmv.sxv[*]}]
set_multicycle_path 5 -setup -from $qmv_mx -to $qmv_inv
set_multicycle_path 4 -hold  -from $qmv_mx -to $qmv_inv
