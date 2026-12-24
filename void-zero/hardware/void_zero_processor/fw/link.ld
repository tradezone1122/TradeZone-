/* VOID ZERO PROCESSOR firmware v0: code + read-only data in the boot ROM, data / bss / stack in the ECC SRAM. */
MEMORY { ROM (rx) : ORIGIN = 0x00000000, LENGTH = 64K
         RAM (rw) : ORIGIN = 0x10000000, LENGTH = 64K }
SECTIONS {
  .text : { KEEP(*(.text.start)) *(.text*) *(.rodata*) *(.srodata*) } > ROM
  .bss (NOLOAD) : { __bss_start = .; *(.data*) *(.sdata*) *(.bss*) *(.sbss*) *(COMMON) __bss_end = .; } > RAM
  __stack_top = ORIGIN(RAM) + LENGTH(RAM);
  /DISCARD/ : { *(.comment) *(.riscv.attributes) }
}
