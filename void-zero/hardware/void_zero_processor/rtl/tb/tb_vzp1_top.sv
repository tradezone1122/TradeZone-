// VZP-1 chip-level testbench: vzp1_top (CPU, boot ROM, ECC RAM, engine, link, JTAG, UART, timer / watchdog, MBIST)
// + the FPGA companion endpoint (rtl/vzp1_link_fpga.sv) with a behavioural FPGA memory (random ready, latency 2).
// Clocks: core +cp (ns, default 10), link +lp (default 13.7), JTAG +tck (default 50).
// Plusargs: +ROM= boot ROM hex (read by vzp1_top)  +MEM= FPGA memory image (32-bit words, hex, $readmemh)
//   +DUMP= file  +DUMPA= first word  +DUMPN= words: FPGA memory dumped at the end
//   +NEND=n stop at the n-th write to DBG_END (default 1)  +MAXCYC= core-cycle limit
//   +JTAG=1 debugger scenario (see below)   +seed=
// Prints: "UART <line>" (decoded from the txd pin), "CON <line>" (debug console), "BOOT k cause=c" at every system
// reset release, "VZEND k code=c cyc=n", at the end "TBEND ends=k errors=e cyc=n" (errors = testbench checks failed).
// JTAG scenario (+JTAG=1): shortly after power-up (while the boot ROM is still clearing the RAM) the debugger halts the
// CPU (CTRL.halt: the CPU's bus requests are held, the debugger's go through), checks
// IDCODE and the debug ID, reads the link ID and the ROM's first word over the system bus, writes and reads back a RAM
// word and DBG_SCRATCH (= the UART divider the ROM will use), releases the CPU; after the first DBG_END it requests a
// system reset through the debugger (the ROM then reports cause bit 2 = debugger). Between the two, with the CPU halted,
// the debugger runs MBIST on both macro groups (engine + RAM) and prints "MBIST status=..".
// +MBF=g injects a stuck-at fault before that MBIST: bit 0 of g = engine program-memory macro (word 40, bit 3, a word
// the test program does not use), bit 1 = data-RAM macro (word 2, an instruction of the firmware's start-up code; codeword bit 3 = data bit 0, stuck at
// +MBFV=v; the test passes the complement of the firmware's bit so SECDED corrects it on every read after the reboot).
// The fault stays for the rest of the run.
// +NCON=n stop after the n-th console line (reset tests where no DBG_END follows).
`timescale 1ns/1ps
module tb_vzp1_top;
    localparam int MAW = 16;                                 // FPGA memory: 64 Ki words = 256 KiB
    real CP = 10.0, LP = 13.7, TCKP = 50.0;
    logic clk = 0, lk_clk = 0, por_n = 0;
    logic tck = 0, tms = 1, tdi = 0, trst_n = 0, tdo, tdo_oe;
    logic uart_txd, uart_rxd = 1'b1, lk_rst_o, lk_tx_v, lk_tx_rdy, lk_rx_v, lk_rx_rdy;
    logic [7:0] lk_tx_d, lk_rx_d;
    logic con_valid, dbg_end, rvfi_valid, rvfi_trap; logic [7:0] con_data; logic [31:0] dbg_code, rvfi_pc, rvfi_cause;
    int errors = 0, ends = 0, nend = 1, jtag = 0, ncon = 0, ncl = 0, mbf = 0, mbfv = 0;
    longint cyc = 0, maxcyc = 2000000;
    initial begin
        int s; real r;
        $timeformat(-9, 0, "", 0);
        if ($value$plusargs("cp=%f", r)) CP = r;
        if ($value$plusargs("lp=%f", r)) LP = r;
        if ($value$plusargs("tck=%f", r)) TCKP = r;
        if ($value$plusargs("seed=%d", s)) void'($urandom(s));
        if ($value$plusargs("NEND=%d", s)) nend = s;
        if ($value$plusargs("MAXCYC=%d", s)) maxcyc = s;
        if ($value$plusargs("JTAG=%d", s)) jtag = s;
        if ($value$plusargs("NCON=%d", s)) ncon = s;
        if ($value$plusargs("MBF=%d", s)) mbf = s;
        if ($value$plusargs("MBFV=%d", s)) mbfv = s;
    end
    always #(CP / 2) clk = ~clk;
    always #(LP / 2) lk_clk = ~lk_clk;

    vzp1_top dut(.clk, .por_n, .ext_irq(1'b0), .tck, .tms, .tdi, .trst_n, .tdo, .tdo_oe, .uart_txd, .uart_rxd,
        .lk_clk, .lk_rst_o, .lk_tx_d, .lk_tx_v, .lk_tx_rdy, .lk_rx_d, .lk_rx_v, .lk_rx_rdy, .con_valid, .con_data,
        .dbg_end, .dbg_code, .rvfi_valid, .rvfi_pc, .rvfi_trap, .rvfi_cause);

    // ------------------------------------------------ FPGA companion: link endpoint + memory
    logic m_en, m_we, m_ready = 1'b0, m_rvalid; logic [MAW-1:0] m_addr; logic [31:0] m_wdata, m_rdata, n_req, n_err;
    logic frst = 1'b1;
    vzp1_link_fpga #(.MAW(MAW)) u_f(.lk_clk, .lk_rst(lk_rst_o), .rst(frst), .lk_tx_d, .lk_tx_v, .lk_tx_rdy, .lk_rx_d,
        .lk_rx_v, .lk_rx_rdy, .m_en, .m_we, .m_addr, .m_wdata, .m_ready, .m_rdata, .m_rvalid, .t_crc_flip(1'b0),
        .t_mute(1'b0), .t_seq_flip(1'b0), .n_req, .n_err);
    logic [31:0] mem [1 << MAW];
    logic [31:0] p1, p2; logic v1 = 1'b0, v2 = 1'b0;
    always_ff @(posedge lk_clk) begin
        m_ready <= ($urandom % 4) != 0;
        v1 <= 1'b0;
        if (m_en && m_ready) begin
            if (m_we) mem[m_addr] <= m_wdata;
            else begin v1 <= 1'b1; p1 <= mem[m_addr]; end
        end
        v2 <= v1; p2 <= p1;
    end
    assign m_rvalid = v2; assign m_rdata = p2;
    initial begin
        string f;
        for (int i = 0; i < (1 << MAW); i++) mem[i] = '0;
        if ($value$plusargs("MEM=%s", f)) $readmemh(f, mem);
    end

    // ------------------------------------------------ UART receiver on the txd pin (bit time = DIV + 1 core cycles)
    string uline = "", cline = "";
    initial begin
        forever begin
            int bt; logic [7:0] ch;
            @(negedge uart_txd);
            bt = int'(dut.u_uart.div) + 1;
            repeat (bt / 2) @(posedge clk);
            if (uart_txd !== 1'b0) continue;
            for (int b = 0; b < 8; b++) begin repeat (bt) @(posedge clk); ch[b] = uart_txd; end
            repeat (bt) @(posedge clk);
            if (uart_txd !== 1'b1) begin errors++; $display("FAIL uart stop bit"); end
            if (ch == 8'h0A) begin $display("UART %s", uline); uline = ""; end else uline = {uline, string'(ch)};
        end
    end
    always @(posedge clk) if (con_valid) begin
        if (con_data == 8'h0A) begin
            $display("CON %s", cline); cline = ""; ncl++;
            if (ncon != 0 && ncl >= ncon) finish_tb();
        end else cline = {cline, string'(con_data)};
    end

    // ------------------------------------------------ resets, boots, end
    int boots = 0;
    always @(posedge dut.sys_rst_n) begin
        $display("BOOT %0d cause=%0h cyc=%0d", boots, dut.rst_cause, cyc); boots++;
    end
    task automatic finish_tb();
        string f; int a = 0, n = 0, fd;
        if (cline != "") $display("CON %s", cline);
        if (uline != "") $display("UART %s", uline);
        if ($value$plusargs("DUMP=%s", f)) begin
            void'($value$plusargs("DUMPA=%d", a)); void'($value$plusargs("DUMPN=%d", n));
            fd = $fopen(f, "w");
            for (int i = 0; i < n; i++) $fdisplay(fd, "%08x", mem[a + i]);
            $fclose(fd);
        end
        $display("LINK n_req=%0d n_err=%0d", n_req, n_err);
        $display("TBEND ends=%0d errors=%0d cyc=%0d boots=%0d", ends, errors, cyc, boots);
        $finish;
    endtask
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (rvfi_valid && rvfi_trap && rvfi_cause != 32'h8000000B)
            $display("TRAP pc=%08x cause=%08x cyc=%0d", rvfi_pc, rvfi_cause, cyc);
        if (dbg_end) begin
            $display("VZEND %0d code=%08x cyc=%0d", ends + 1, dbg_code, cyc);
            ends = ends + 1;
            if (ends >= nend) finish_tb();
        end
        if (cyc >= maxcyc) begin $display("TIMEOUT cyc=%0d", cyc); errors++; finish_tb(); end
    end

    // ------------------------------------------------ JTAG driver (TMS / TDI change on falling TCK, sampled rising)
    task automatic clk1(input logic m, input logic d, output logic o);
        tms = m; tdi = d; #(TCKP / 2); tck = 1; o = tdo; #(TCKP / 2); tck = 0;
    endtask
    task automatic tmsseq(input logic [15:0] bits, input int n);
        logic o;
        for (int i = 0; i < n; i++) clk1(bits[i], 0, o);
    endtask
    task automatic shift(input bit isir, input int n, input logic [63:0] din, output logic [63:0] dout);
        logic o;
        dout = '0;
        tmsseq(isir ? 16'b0011 : 16'b001, isir ? 4 : 3);
        for (int i = 0; i < n; i++) begin clk1(i == n - 1, din[i], o); dout[i] = o; end
        tmsseq(16'b01, 2);
    endtask
    task automatic dbg(input logic [1:0] op, input logic [5:0] r, input logic [31:0] d, output logic [31:0] rd);
        logic [63:0] o;
        shift(0, 40, {24'd0, d, r, op}, o);
        for (int k = 0; k < 400; k++) begin shift(0, 40, 64'd0, o); if (!o[0]) break; end
        if (o[0]) begin errors++; $display("FAIL jtag op still busy"); end
        if (o[1]) begin errors++; $display("FAIL jtag op error r=%0d", r); end
        rd = o[39:8];
    endtask
    task automatic chk(input string what, input logic [31:0] got, input logic [31:0] want);
        if (got !== want) begin errors++; $display("FAIL %s: got %08x want %08x", what, got, want); end
        else $display("JTAG ok %s = %08x", what, got);
    endtask
    task automatic sbw(input logic [31:0] a, input logic [31:0] d);
        logic [31:0] x; dbg(2, 3, a, x); dbg(2, 4, d, x);
    endtask
    task automatic sbr(input logic [31:0] a, output logic [31:0] d);
        logic [31:0] x; dbg(2, 3, a, x); dbg(1, 4, 0, d);
    endtask

    initial begin
        logic [63:0] o; logic [31:0] d;
        #1;
        if (jtag) begin
            trst_n = 1'b0; #(TCKP); trst_n = 1'b1;
            tmsseq(16'b011111, 6);
            shift(1, 5, 64'h10, o);                               // IR = DBG
            #(5 * CP); por_n = 1'b1; frst = 1'b0;
            #(40 * CP);
            dbg(2, 1, 32'h1, d);                                  // CTRL.halt
            #(40 * CP);
        end else begin
            #(3 * CP); por_n = 1'b1; frst = 1'b0;
        end
        if (jtag) begin
            dbg(1, 0, 0, d); chk("debug ID", d, 32'h565A4447);
            dbg(1, 2, 0, d); chk("status halted / cause por", d, 32'h0000_0101);
            sbr(32'h4000_5000, d); chk("link ID over the system bus", d, 32'h565A4C4B);
            sbw(32'h1000_0F00, 32'hC0DE_1234); sbr(32'h1000_0F00, d); chk("RAM write / read", d, 32'hC0DE_1234);
            sbw(32'h4000_2024, 32'd6); sbr(32'h4000_2024, d); chk("DBG_SCRATCH (UART divider for the ROM)", d, 6);
            shift(1, 5, 64'h01, o); shift(0, 32, 64'd0, o); chk("IDCODE", o[31:0], 32'h15A01001);
            shift(1, 5, 64'h10, o);
            dbg(2, 1, 32'h0, d);                                  // release the CPU
            wait (ends >= 1);
            #(20 * CP);
            dbg(2, 1, 32'h1, d);                                  // halt
            if (mbf[0]) begin
                dut.u_eng.eng.g_imem_sram.u_imem.bk[0].col[0].m64.u.m.stuck_addr = 6'd40;
                dut.u_eng.eng.g_imem_sram.u_imem.bk[0].col[0].m64.u.m.stuck_mask = 64'h8;
                dut.u_eng.eng.g_imem_sram.u_imem.bk[0].col[0].m64.u.m.stuck_val = ~dut.u_eng.eng.g_imem_sram.u_imem.bk[0].col[0].m64.u.m.mem[40] & 64'h8;
            end
            if (mbf[1]) begin
                dut.u_ram.u_mem.bk[0].col[0].m1024.u.m.stuck_addr = 10'd2;
                dut.u_ram.u_mem.bk[0].col[0].m1024.u.m.stuck_mask = 64'h8;
                dut.u_ram.u_mem.bk[0].col[0].m1024.u.m.stuck_val = mbfv[0] ? 64'h8 : 64'h0;
            end
            dbg(2, 5, 32'h31, d);                                 // MBIST: groups 0 + 1, start
            for (int k = 0; k < 2000; k++) begin dbg(1, 6, 0, d); if (d[1]) break; end
            $display("MBIST status=%08x", d);
            dbg(2, 1, 32'h100, d);                                // system reset through the debugger
            $display("JTAG system reset requested cyc=%0d", cyc);
        end
    end
endmodule
