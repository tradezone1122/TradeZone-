/* VZP-1 boot ROM: code + read-only data only (2 KiB logic ROM); stack in the top of the data RAM. */
MEMORY { ROM (rx) : ORIGIN = 0x00000000, LENGTH = 2K }
SECTIONS {
  .text : { KEEP(*(.text.start)) *(.text*) *(.rodata*) *(.srodata*) } > ROM
  .bss (NOLOAD) : { *(.data*) *(.sdata*) *(.bss*) *(.sbss*) *(COMMON) } > ROM
  /DISCARD/ : { *(.comment) *(.riscv.attributes) }
}
ASSERT(SIZEOF(.bss) == 0, "boot ROM must not use .data / .bss")
