/* VOID ZERO PROCESSOR firmware v0 (runs on the control CPU from the boot ROM).
 * Boot: check the job image in the boot flash (magic, version, checksum), power the compute cluster up (clock on,
 * then reset released), check the mesh host bridge, enable interrupts, then execute the job: the same three operations
 * as the host driver of rtl/tb/tb_multi_engine2_axil.sv (1 send a flit, 2 wait for N responses of a command, 3 poll an
 * engine's STAT until it has received N words), with the same response credits. Every flit received from the mesh is
 * copied to the debug trace port. Interrupts: bridge DONE (counted, acknowledged), thermal events (counted,
 * acknowledged), ECC corrected / uncorrectable (counted); a load / store access fault (an uncorrectable ECC word) is
 * counted and the faulting instruction skipped. rv32i only: no multiply / divide in this file. */
#include "vz_soc.h"

typedef unsigned u32;
static u32 cnt[16], stat_rx[16], stat_cnt[16];
static u32 nrx, outst, maxout, done_irq, therm_ev, ecc_cor, ecc_unc, faults, tout;
static volatile u32 canary;
#define RXD 64u

static void putc_(char c) { DB_CON = (u32)c; }
static void puts_(const char *s) { while (*s) putc_(*s++); }
static void puthex(u32 v) { for (int k = 28; k >= 0; k -= 4) putc_("0123456789abcdef"[(v >> k) & 15]); }
static void kv(const char *k, u32 v) { puts_(k); putc_('='); puthex(v); putc_(' '); }
static u32 cycles(void) { u32 c; __asm__ volatile("csrr %0, mcycle" : "=r"(c)); return c; }

u32 trap_handler(u32 cause, u32 epc) {
    if (cause & 0x80000000u) {
        u32 p = IC_PEND;
        if (p & 1u) { u32 s = BR_IRQ_STAT; BR_IRQ_STAT = s; if (s & 2u) done_irq++; }
        if (p & 2u) { u32 e = SC_EVENTS; SC_EVENTS = e; therm_ev++; }
        if (p & 4u) { ecc_cor++; IC_LAT = 4u; }
        if (p & 8u) { ecc_unc++; IC_LAT = 8u; }
        return epc;
    }
    faults++;                       /* access fault (e.g. uncorrectable ECC word) or other exception: skip it */
    return epc + 4u;
}

static void drain(void) {
    u32 n = BR_RX_COUNT;
    for (u32 k = 0; k < n; k++) {
        u32 w0 = BR_RX(0), w1 = BR_RX(1), w2 = BR_RX(2), w3 = BR_RX(3);
        DB_TRACE(0) = w0; DB_TRACE(1) = w1; DB_TRACE(2) = w2; DB_TRACE(3) = w3;
        u32 cmd = (w3 >> 19) & 15u;
        nrx++; cnt[cmd]++;
        if (cmd >= 9u && cmd <= 12u) outst--;
        if (cmd == 10u) { u32 nd = (((w3 >> 11) & 15u) << 2) + ((w3 >> 15) & 15u); stat_rx[nd] = w0; stat_cnt[nd]++; }
    }
}

static void send(u32 w0, u32 w1, u32 w2, u32 w3) {
    u32 cmd = (w3 >> 19) & 15u;
    int resp = cmd == 4u || cmd == 5u || cmd == 6u || cmd == 7u || cmd == 13u;
    if (resp) while (outst >= RXD) drain();
    while (BR_TX_FREE == 0u) drain();
    BR_TX(0) = w0; BR_TX(1) = w1; BR_TX(2) = w2; BR_TX(3) = w3;
    if (resp) { outst++; if (outst > maxout) maxout = outst; }
}

void main(void) {
    const volatile u32 *fl = (const volatile u32 *)FLASH;
    puts_("VOID ZERO boot\n");
    if (fl[0] != BOOT_MAGIC || fl[1] != 1u) { puts_("bad image\n"); DB_END = 0xBAD00001u; for (;;) ; }
    u32 nops = fl[2], sum = 0, maxcyc = fl[4];
    for (u32 i = 0, j = 5; i < nops; i++) for (u32 k = 0; k < 5u; k++, j++) sum += fl[j];
    if (sum != fl[3]) { puts_("checksum\n"); DB_END = 0xBAD00002u; for (;;) ; }
    canary = 0x5A5A1234u;
    /* cluster power-up: clock on with reset held, then release reset */
    SC_CTRL = 5u;
    for (volatile int d = 0; d < 8; d++) ;
    SC_CTRL = 7u;
    for (volatile int d = 0; d < 8; d++) ;
    if (BR_ID != 0x565A0101u) { puts_("no bridge\n"); DB_END = 0xBAD00003u; for (;;) ; }
    BR_IRQ_EN = 2u;                 /* interrupt when a DONE flit arrives */
    SC_EVT_EN = 7u;
    IC_EN = 0x0Fu;
    __asm__ volatile("csrs mie, %0" :: "r"(1u << 11));
    __asm__ volatile("csrsi mstatus, 8");
    puts_("cluster up\n");
    u32 t0 = cycles();
    for (u32 i = 0, j = 5; i < nops && !tout; i++, j += 5) {
        u32 op = fl[j], a0 = fl[j + 1], a1 = fl[j + 2], a2 = fl[j + 3], a3 = fl[j + 4];
        if (op == 1u) send(a0, a1, a2, a3);
        else if (op == 2u) {
            u32 want = a0, any = (a1 >> 4) & 1u, c = a1 & 15u;
            while (!tout && (any ? nrx : cnt[c]) < want) { drain(); if (cycles() - t0 >= maxcyc) tout = 1; }
        } else if (op == 3u) {
            u32 dx = a3 >> 28, dy = (a3 >> 24) & 15u, nd = (dy << 2) + dx, done = 0;
            while (!tout && !done) {
                u32 n0 = stat_cnt[nd];
                send(0, 0, 0, (a3 & 0xFF000000u) | (1u << 23) | (6u << 19));
                while (stat_cnt[nd] == n0 && !tout) { drain(); if (cycles() - t0 >= maxcyc) tout = 1; }
                done = stat_rx[nd] >= a0;
            }
        }
        if (cycles() - t0 >= maxcyc) tout = 1;
    }
    for (volatile int d = 0; d < 20; d++) ;
    drain();
    u32 c = canary;                 /* a load of an uncorrectable word faults here and is counted */
    puts_("RESULT ");
    kv("timeout", tout); kv("ops", nops); kv("received", nrx); kv("dropped", BR_RX_DROP); kv("max_outstanding", maxout);
    kv("done_irq", done_irq); kv("therm_events", therm_ev); kv("ecc_corrected", ecc_cor); kv("ecc_uncorrectable", ecc_unc);
    kv("faults", faults); kv("ram_corrected", DB_ECC_COR); kv("ram_uncorrectable", DB_ECC_UNC); kv("ram_scrubbed", DB_ECC_SCRUB); kv("canary", c); kv("cl_cycles", SC_CLCYC); kv("sc_status", SC_STATUS); kv("job_cycles", cycles() - t0);
    putc_('\n');
    DB_END = tout;
    for (;;) ;
}
