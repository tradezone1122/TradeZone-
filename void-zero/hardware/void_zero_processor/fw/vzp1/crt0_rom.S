/* VZP-1 boot ROM start-up. ECC RAM content is undefined at power-up: every word is written (zero) before anything
   reads it (a read of an unwritten word could be "uncorrectable"); then stack, trap vector, rom_main(). The boot ROM
   keeps no data in RAM other than its stack (top 256 bytes) and does not use .data / .bss. */
    .section .text.start
    .globl _start
_start:
    li   t0, 0x10000000
    li   t1, 0x10001000
1:  sw   zero, 0(t0)
    addi t0, t0, 4
    bltu t0, t1, 1b
    li   sp, 0x10001000
    la   t0, rom_trap
    csrw mtvec, t0
    call rom_main
2:  j    2b
    .align 2
rom_trap:                                   /* any trap in the boot ROM: report mcause and stop */
    li   t0, 0x40002020
    csrr t1, mcause
    li   t2, 0xE0000000
    or   t1, t1, t2
    sw   t1, 0(t0)
3:  j    3b
    .globl jump_to
jump_to:                                    /* a0 = entry; the application sets its own sp / mtvec */
    jr   a0
