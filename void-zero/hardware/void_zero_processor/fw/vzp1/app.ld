/* VZP-1 firmware application: loaded by the boot ROM into the data RAM (code, data, bss, stack: 4 KiB together). */
MEMORY { RAM (rwx) : ORIGIN = 0x10000000, LENGTH = 4K }
SECTIONS {
  .text : { KEEP(*(.text.start)) *(.text*) *(.rodata*) *(.srodata*) *(.data*) *(.sdata*) } > RAM
  .bss (NOLOAD) : { __bss_start = .; *(.bss*) *(.sbss*) *(COMMON) __bss_end = .; } > RAM
  /DISCARD/ : { *(.comment) *(.riscv.attributes) }
}
ASSERT(__bss_end <= 0x10000C00, "firmware + bss must leave 1 KiB of stack")
