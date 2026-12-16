// Linux SysV harness. Pass four integer/pointer slots to a Windows x64 leaf.
// Return 1..8 for a changed GPR, 106..115 for changed XMM6..15 low halves.
.intel_syntax noprefix
.text
.globl check_win64
.type check_win64, @function
check_win64:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    // The Windows caller reserves 32 bytes of home space and aligns RSP.
    sub rsp,40
    mov r11,rdi
    mov r9,r8
    mov r8,rcx
    mov rcx,rsi
    // The second argument is already in RDX.
.macro seed reg,n
    movabs \reg,0xaaf1340591130a00+\n
.endm
    seed rsi,1
    seed rdi,2
    seed rbp,3
    seed rbx,4
    seed r12,5
    seed r13,6
    seed r14,7
    seed r15,8
    .irp n,6,7,8,9,10,11,12,13,14,15
        movdqa xmm\n,[rip+.Lseed\n]
    .endr
    call r11

.macro compare_gpr reg,n
    mov eax,\n
    movabs r10,0xaaf1340591130a00+\n
    cmp r10,\reg
    jne .Lreturn
.endm
    compare_gpr rsi,1
    compare_gpr rdi,2
    compare_gpr rbp,3
    compare_gpr rbx,4
    compare_gpr r12,5
    compare_gpr r13,6
    compare_gpr r14,7
    compare_gpr r15,8
    .irp n,6,7,8,9,10,11,12,13,14,15
        mov eax,100+\n
        movdqa xmm0,[rip+.Lseed\n]
        pcmpeqd xmm0,xmm\n
        pmovmskb edx,xmm0
        cmp edx,65535
        jne .Lreturn
    .endr
    xor eax,eax
.Lreturn:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.size check_win64,.-check_win64

.section .rodata
.p2align 4
.irp n,6,7,8,9,10,11,12,13,14,15
.Lseed\n:
    .long 0x76543210+\n,0x9abcdef0+\n,0xfedcba90+\n,0x12345670+\n
.endr
.section .note.GNU-stack,"",@progbits
