/* VOID ZERO PROCESSOR v0 address map (hardware/void_zero_processor/rtl/vz_soc_top.sv) */
#ifndef VZ_SOC_H
#define VZ_SOC_H
#define REG(a) (*(volatile unsigned *)(a))
#define FLASH        0x20000000u
#define BR           0x30000000u          /* rtl/vz_mesh_host_axil.sv registers */
#define BR_ID        REG(BR + 0x000)
#define BR_TX(i)     REG(BR + 0x010 + 4 * (i))
#define BR_TX_FREE   REG(BR + 0x020)
#define BR_RX(i)     REG(BR + 0x030 + 4 * (i))
#define BR_RX_COUNT  REG(BR + 0x040)
#define BR_IRQ_EN    REG(BR + 0x044)
#define BR_IRQ_STAT  REG(BR + 0x048)
#define BR_RX_DROP   REG(BR + 0x04C)
#define IC           0x40000000u
#define IC_PEND      REG(IC + 0x00)
#define IC_EN        REG(IC + 0x04)
#define IC_LAT       REG(IC + 0x08)
#define SC           0x40001000u
#define SC_ID        REG(SC + 0x00)
#define SC_CTRL      REG(SC + 0x04)
#define SC_STATUS    REG(SC + 0x08)
#define SC_TEMP      REG(SC + 0x0C)
#define SC_EVENTS    REG(SC + 0x20)
#define SC_EVT_EN    REG(SC + 0x24)
#define SC_CLCYC     REG(SC + 0x2C)
#define DB           0x40002000u
#define DB_CON       REG(DB + 0x00)
#define DB_TRACE(i)  REG(DB + 0x10 + 4 * (i))
#define DB_END       REG(DB + 0x20)
#define DB_ECC_COR   REG(DB + 0x28)
#define DB_ECC_UNC   REG(DB + 0x2C)
#define DB_ECC_SCRUB REG(DB + 0x30)
#define BOOT_MAGIC   0x565A4254u          /* "VZBT" */
#endif
