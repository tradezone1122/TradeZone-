/* VZP-1 chip register map (hardware/void_zero_processor/rtl/vzp1_top.sv). */
#ifndef VZP1_H
#define VZP1_H
typedef unsigned int u32;
#define REG(a) (*(volatile u32 *)(a))
#define VZP1_RAM       0x10000000u
#define VZP1_RAM_SIZE  4096u
#define VZP1_EXT       0x20000000u            /* FPGA companion memory window (byte address = offset) */
#define VZP1_ENG       0x30000000u            /* engine registers, rtl/vz_engine2_axi.sv map */
#define VZP1_IC        0x40000000u
#define VZP1_SC        0x40001000u
#define VZP1_DBG       0x40002000u
#define VZP1_UART      0x40003000u
#define VZP1_TMR       0x40004000u
#define VZP1_LNK       0x40005000u
#define VZP1_MB        0x40006000u
/* engine */
#define E_ID        REG(VZP1_ENG + 0x000)
#define E_CTRL      REG(VZP1_ENG + 0x008)
#define E_STATUS    REG(VZP1_ENG + 0x00C)
#define E_PC        REG(VZP1_ENG + 0x010)
#define E_NEXEC     REG(VZP1_ENG + 0x014)
#define E_CYCLES    REG(VZP1_ENG + 0x018)
#define E_QBEATS    REG(VZP1_ENG + 0x02C)
#define E_IRQ_EN    REG(VZP1_ENG + 0x034)
#define E_IRQ_STAT  REG(VZP1_ENG + 0x038)
#define E_MEM_ADDR  REG(VZP1_ENG + 0x040)
#define E_MEM_DATA  REG(VZP1_ENG + 0x044)
#define E_IMEM_ADDR REG(VZP1_ENG + 0x048)
#define E_IMEM_D(k) REG(VZP1_ENG + 0x04C + 4 * (k))
#define E_W_BASE_LO REG(VZP1_ENG + 0x060)
#define E_W_BASE_HI REG(VZP1_ENG + 0x064)
#define E_D_BASE_LO REG(VZP1_ENG + 0x068)
#define E_D_BASE_HI REG(VZP1_ENG + 0x06C)
#define E_START_PC  REG(VZP1_ENG + 0x070)
/* interrupt controller: sources 0 engine 1 sysctl 2 ECC corrected 3 ECC uncorrectable 4 UART 5 timer 6 link 7 ext */
#define IC_PEND     REG(VZP1_IC + 0x0)
#define IC_EN       REG(VZP1_IC + 0x4)
#define IC_LAT      REG(VZP1_IC + 0x8)
/* sysctl (rtl/vz_soc_small.sv vz_sysctl): CTRL bit 1 = engine out of reset */
#define SC_CTRL     REG(VZP1_SC + 0x4)
/* debug port */
#define DBG_CON     REG(VZP1_DBG + 0x000)
#define DBG_END     REG(VZP1_DBG + 0x020)
#define DBG_SCRATCH REG(VZP1_DBG + 0x024)
#define DBG_NCOR    REG(VZP1_DBG + 0x028)
#define DBG_NUNC    REG(VZP1_DBG + 0x02C)
/* UART */
#define U_DATA      REG(VZP1_UART + 0x0)
#define U_STATUS    REG(VZP1_UART + 0x4)
#define U_DIV       REG(VZP1_UART + 0x8)
/* timer / watchdog */
#define T_LO        REG(VZP1_TMR + 0x00)
#define T_HI        REG(VZP1_TMR + 0x04)
#define T_CMP_LO    REG(VZP1_TMR + 0x08)
#define T_CMP_HI    REG(VZP1_TMR + 0x0C)
#define T_IEN       REG(VZP1_TMR + 0x10)
#define W_LOAD      REG(VZP1_TMR + 0x14)
#define W_KICK      REG(VZP1_TMR + 0x18)
#define W_CTRL      REG(VZP1_TMR + 0x20)
#define RST_CAUSE   REG(VZP1_TMR + 0x24)
#define SW_RESET    REG(VZP1_TMR + 0x28)
#define W_KEY       0x5A5AA5A5u
#define SW_KEY      0x5A5A0001u
/* link */
#define L_ID        REG(VZP1_LNK + 0x00)
#define L_CTRL      REG(VZP1_LNK + 0x04)
#define L_STATUS    REG(VZP1_LNK + 0x08)
#define L_TIMEOUT   REG(VZP1_LNK + 0x0C)
#define L_NREQ      REG(VZP1_LNK + 0x10)
/* MBIST */
#define MB_CTRL     REG(VZP1_MB + 0x0)
#define MB_STATUS   REG(VZP1_MB + 0x4)
#define MB_NFAIL    REG(VZP1_MB + 0x8)
/* boot image header at VZP1_EXT + 0 */
#define BOOT_MAGIC  0x31425A56u               /* "VZB1" */
/* job descriptor (firmware app) at VZP1_EXT + JOB_OFF */
#define JOB_OFF     0x8000u
#define JOB_MAGIC   0x314A5A56u               /* "VZJ1" */
#endif
