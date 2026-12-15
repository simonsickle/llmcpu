// SysV caller, Win64 target. All public kernels take up to six pointer
// or integer arguments. Preserve the two stack arguments above the 32
// bytes of home space that belong to the callee. R10 carries the target,
// R11 its printable name. RAX and XMM0 remain untouched after the call.
.intel_syntax noprefix
.text
.p2align 4
.Lenter:
    sub rsp,136
    mov [rsp+32],r8
    mov [rsp+40],r9
    mov [rsp+48],r11
    .set .Loff,56
    .irp r,rdi,rsi,rbx,rbp,r12,r13,r14,r15
        mov [rsp+.Loff],\r
        .set .Loff,.Loff+8
    .endr
    vstmxcsr [rsp+120]
    .irp r,6,7,8,9,10,11,12,13,14,15
        vmovdqa xmm\r,[rip+.Lbits\r]
    .endr
    mov r9,rcx
    mov r8,rdx
    mov rdx,rsi
    mov rcx,rdi
    call r10
    .set .Loff,56
    .irp r,rdi,rsi,rbx,rbp,r12,r13,r14,r15
        lea r11,[rip+.Lname\r]
        cmp [rsp+.Loff],\r
        jne .Lbad
        .set .Loff,.Loff+8
    .endr
    .irp r,6,7,8,9,10,11,12,13,14,15
        lea r11,[rip+.Lname\r]
        vpxor xmm1,xmm\r,[rip+.Lbits\r]
        vptest xmm1,xmm1
        jnz .Lbad
    .endr
    lea r11,[rip+.Lnamecsr]
    vstmxcsr [rsp+124]
    mov ecx,[rsp+124]
    xor ecx,[rsp+120]
    test ecx,0xffc0
    jnz .Lbad
    add rsp,136
    ret
.Lbad:
    mov rsi,r11
    mov rdi,[rsp+48]
    call abi_error
    ud2
.section .rodata
.p2align 4
.irp r,6,7,8,9,10,11,12,13,14,15
.Lbits\r:
    .quad 0xd0d1a4991314e700+\r,0x32eeaa912a4e78e0-\r
.endr
.irp r,6,7,8,9,10,11,12,13,14,15
.Lname\r: .asciz "xmm\r"
.endr
.irp r,rdi,rsi,rbx,rbp,r12,r13,r14,r15
.Lname\r: .asciz "\r"
.endr
.Lnamecsr: .asciz "mxcsr control"
.section .note.GNU-stack,"",@progbits

// Exercise both the stack positions and the register-clobber detector.
.text
.globl abi_probe
.type abi_probe,@function
abi_probe:
    lea r10,[rip+.Lprobe]
    lea r11,[rip+.Lprobe_name]
    jmp .Lenter
.size abi_probe,.-abi_probe
.Lprobe:
    mov [rsp+8],rcx
    mov [rsp+16],rdx
    mov [rsp+24],r8
    mov [rsp+32],r9
    mov eax,0
    .irp i,1,2,3,4,5,6
        imul eax,eax,10
        add eax,[rsp+8*\i]
    .endr
    test rcx,rcx
    jnz .Lgood
    vpxor xmm6,xmm6,xmm6
.Lgood:
    ret
.section .rodata
.Lprobe_name: .asciz "abi_probe"

.bss
.globl coverage
coverage: .zero 3

.text
.globl llmcpu_mx_mapped_2
.type llmcpu_mx_mapped_2,@function
llmcpu_mx_mapped_2:
    cmp byte ptr [rip+coverage+0],0
    jne .Lseen0
    lock or byte ptr [rip+coverage+0],1
.Lseen0:
    lea r11,[rip+.Llabel0]
    lea r10,[rip+win_llmcpu_mx_mapped_2]
    jmp .Lenter
.size llmcpu_mx_mapped_2,.-llmcpu_mx_mapped_2
.section .rodata
.Llabel0: .asciz "llmcpu_mx_mapped_2"

.text
.globl llmcpu_mx_mapped_3
.type llmcpu_mx_mapped_3,@function
llmcpu_mx_mapped_3:
    cmp byte ptr [rip+coverage+1],0
    jne .Lseen1
    lock or byte ptr [rip+coverage+1],1
.Lseen1:
    lea r11,[rip+.Llabel1]
    lea r10,[rip+win_llmcpu_mx_mapped_3]
    jmp .Lenter
.size llmcpu_mx_mapped_3,.-llmcpu_mx_mapped_3
.section .rodata
.Llabel1: .asciz "llmcpu_mx_mapped_3"

.text
.globl llmcpu_mx_mapped_dual
.type llmcpu_mx_mapped_dual,@function
llmcpu_mx_mapped_dual:
    cmp byte ptr [rip+coverage+2],0
    jne .Lseen2
    lock or byte ptr [rip+coverage+2],1
.Lseen2:
    lea r11,[rip+.Llabel2]
    lea r10,[rip+win_llmcpu_mx_mapped_dual]
    jmp .Lenter
.size llmcpu_mx_mapped_dual,.-llmcpu_mx_mapped_dual
.section .rodata
.Llabel2: .asciz "llmcpu_mx_mapped_dual"
