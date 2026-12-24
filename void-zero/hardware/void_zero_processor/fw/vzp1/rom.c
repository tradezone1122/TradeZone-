/* VZP-1 boot ROM: report the reset cause, check the link, load the firmware image from the FPGA companion memory
   (header at external offset 0: magic, number of words, load offset in RAM, entry offset, sum of the words; the words
   follow at offset 0x20) into the data RAM, check the sum, jump to it. Any failure: an error code to DBG_END (and the
   UART), then stop. Codes: 0xB0000001 bad magic, 0xB0000002 image too large, 0xB0000003 bad checksum,
   0xB0000004 link error. */
#include "vzp1.h"
extern void jump_to(u32 entry);

static void putc_(char c) {
    while (U_STATUS & 1u) { }                    /* STATUS[0] tx busy */
    U_DATA = (u32)(unsigned char)c;
    DBG_CON = (u32)(unsigned char)c;
}
static void puts_(const char *s) { while (*s) putc_(*s++); }
static void puthex(u32 v) { for (int i = 28; i >= 0; i -= 4) putc_("0123456789abcdef"[(v >> i) & 15]); }
static void fail(u32 code) { puts_(" FAIL "); puthex(code); putc_('\n'); DBG_END = code; for (;;) { } }

void rom_main(void) {
    U_DIV = DBG_SCRATCH ? DBG_SCRATCH : 8u;      /* simulation: fast UART unless set through the debugger */
    puts_("VZP1 ROM rc="); puthex(RST_CAUSE);
    RST_CAUSE = 1;                               /* clear the sticky cause bits */
    volatile u32 *ext = (volatile u32 *)VZP1_EXT;
    u32 magic = ext[0];
    if (L_STATUS & 2u) fail(0xB0000004u);
    if (magic != BOOT_MAGIC) fail(0xB0000001u);
    u32 n = ext[1], load = ext[2], entry = ext[3], sum = ext[4];
    if (load + 4 * n > VZP1_RAM_SIZE - 256 || (load & 3) || entry >= 4 * n + load) fail(0xB0000002u);
    volatile u32 *dst = (volatile u32 *)(VZP1_RAM + load);
    u32 s = 0;
    for (u32 i = 0; i < n; i++) { u32 w = ext[8 + i]; dst[i] = w; s += w; }
    if (s != sum) fail(0xB0000003u);
    puts_(" boot "); puthex(n); putc_('\n');
    jump_to(VZP1_RAM + entry);
}
