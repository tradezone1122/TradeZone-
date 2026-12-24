/* VZP-1 firmware application (loaded by the boot ROM from the FPGA companion memory). Runs one engine job described
   by a job descriptor at external offset JOB_OFF (all offsets are FPGA-memory byte addresses, words little-endian):
     [0] JOB_MAGIC  [1] program length (instructions)  [2] program offset (4 words per instruction, bits [31:0] first)
     [3] data: engine word address  [4] data words  [5] data offset   [6] W_BASE  [7] D_BASE  [8] START_PC
     [9] result: engine word address  [10] result words  [11] result offset  [12] watchdog load (0 = off)
     [13] flags: bit0 = after the job, request a software reset (tests the reset path; the ROM reports the cause)
   Steps: engine out of reset; program + data into the engine through its registers; weight / DMA bases (the engine's
   weight and data ports read the FPGA memory through the link); interrupts on (engine done / error); START; wait for
   the interrupt (wfi-free idle loop, the watchdog is kicked); results read from the engine data memory are written back
   to the FPGA memory; a status block follows the results: [0] engine STATUS [1] engine cycles [2] instructions
   executed [3] QMV beats [4] engine interrupts taken [5] link requests [6] ECC corrected [7] ECC uncorrectable.
   DBG_END: 0 = job done without engine error, 0xA0000000 | err_code otherwise, 0xA1000000 bad descriptor. */
#include "vzp1.h"

static volatile u32 n_irq, irq_stat;

static void putc_(char c) { while (U_STATUS & 1u) { } U_DATA = (u32)(unsigned char)c; DBG_CON = (u32)(unsigned char)c; }
static void puts_(const char *s) { while (*s) putc_(*s++); }
static void puthex(u32 v) { for (int i = 28; i >= 0; i -= 4) putc_("0123456789abcdef"[(v >> i) & 15]); }

u32 trap_handler(u32 cause, u32 epc) {
    if (cause == 0x8000000Bu) {
        u32 p = IC_PEND;
        if (p & 1u) { irq_stat |= E_IRQ_STAT; E_IRQ_STAT = 3; n_irq++; }
        if (p & ~1u) IC_EN &= ~(p & ~1u);       /* unexpected source: mask it, the job reports it */
        return epc;
    }
    DBG_END = 0xE0000000u | cause;
    for (;;) { }
}

int main(void) {
    volatile u32 *j = (volatile u32 *)(VZP1_EXT + JOB_OFF);
    puts_("APP ");
    if (j[0] != JOB_MAGIC) { DBG_END = 0xA1000000u; for (;;) { } }
    u32 wdt = j[12];
    if (wdt) { W_LOAD = wdt; W_CTRL = 1; W_KICK = W_KEY; }
    SC_CTRL = 1u << 1;                           /* engine out of reset (no clock gating in VZP-1) */
    while (E_ID != 0x565A0003u) { }
    volatile u32 *pr = (volatile u32 *)(VZP1_EXT + j[2]);
    E_IMEM_ADDR = 0;
    for (u32 i = 0; i < j[1]; i++)
        for (u32 k = 0; k < 4; k++) E_IMEM_D(k) = pr[4 * i + k];
    volatile u32 *dt = (volatile u32 *)(VZP1_EXT + j[5]);
    E_MEM_ADDR = j[3];
    for (u32 i = 0; i < j[4]; i++) E_MEM_DATA = dt[i];
    E_W_BASE_LO = j[6]; E_W_BASE_HI = 0; E_D_BASE_LO = j[7]; E_D_BASE_HI = 0; E_START_PC = j[8];
    E_IRQ_EN = 3; IC_EN = 1u;
    __asm__ volatile("csrs mie, %0" :: "r"(1u << 11));
    __asm__ volatile("csrsi mstatus, 8");
    E_CTRL = 1;
    while (n_irq == 0) { if (wdt) W_KICK = W_KEY; }
    u32 st = E_STATUS;
    volatile u32 *res = (volatile u32 *)(VZP1_EXT + j[11]);
    E_MEM_ADDR = j[9];
    u32 n = j[10];
    for (u32 i = 0; i < n; i++) res[i] = E_MEM_DATA;
    res[n + 0] = st; res[n + 1] = E_CYCLES; res[n + 2] = E_NEXEC; res[n + 3] = E_QBEATS; res[n + 4] = n_irq;
    res[n + 5] = L_NREQ; res[n + 6] = DBG_NCOR; res[n + 7] = DBG_NUNC;
    u32 err = (st >> 2) & 15u;
    puts_("st="); puthex(st); puts_(" irq="); puthex(irq_stat); putc_('\n');
    if (j[13] & 1u) { if (wdt) W_KICK = W_KEY; SW_RESET = SW_KEY; for (;;) { } }
    if (wdt) { DBG_END = err ? (0xA0000000u | err) : 0u; for (;;) { } }   /* watchdog left running: test waits for it */
    DBG_END = err ? (0xA0000000u | err) : 0u;
    for (;;) { }
}
