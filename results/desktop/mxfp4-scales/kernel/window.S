// Four ordinary MXFP4 rows and one already checked, prepared Q8_0 input.
// Return 1 after a complete four-float store or 0 without writing any byte.
// Contract matches llmcpu_mxrows_1, limited here to K=2880 by the caller.
.intel_syntax noprefix
.text

.macro scale_weight p,w,d
    // A 32-bit read at either exponent is within the 34-byte block pair.
    // Only the least significant byte matters after subtraction. It equals
    // (exponent - 116) modulo 256, independent of all payload bits.
    vpbroadcastd ymm\d,[\p]
    vpbroadcastd zmm\d{k1},[\p+17]
    vpsubd zmm\d,zmm\d,zmm25
    vpord zmm5,zmm5,zmm\d
    vpermps zmm\d,zmm\d,zmm4
    // Unchanged E2M1 payload and unsigned shift for VPDPBUSD.
    vbroadcasti32x4 ymm\w,[\p+1]
    vbroadcasti32x4 ymm24,[\p+18]
    vinserti64x4 zmm\w,zmm\w,ymm24,1
    vpsrlvw zmm\w,zmm\w,zmm27
    vpandd zmm\w,zmm\w,zmm28
    vpshufb zmm\w,zmm29,zmm\w
.endm

.macro scale_dot acc,w,d,tmp=25
    .if \tmp==25
        vmovdqa64 zmm25,zmm27
    .endif
    vpdpbusd zmm\tmp,zmm\w,zmm24
    vmulps zmm30,zmm\d,zmm26
    vcvtdq2ps zmm\tmp,zmm\tmp
    vfmadd231ps zmm\acc,zmm30,zmm\tmp
.endm

.p2align 5
.globl mxscale65_try
#ifdef _WIN32
.seh_proc mxscale65_try
mxscale65_try:
    .seh_endprologue
    mov r10,[rsp+40]
    mov r11,rdx
#else
.type mxscale65_try,@function
mxscale65_try:
    mov r10,r8
    mov r9,rcx
    mov r8,rdx
    mov r11,rsi
    mov ecx,edi
#endif
    vxorps zmm0,zmm0,zmm0
    vxorps zmm1,zmm1,zmm1
    vxorps zmm2,zmm2,zmm2
    vxorps zmm3,zmm3,zmm3
    vmovdqa64 zmm4,[rip+.Lscales]
    vpxord zmm5,zmm5,zmm5
    vpbroadcastd zmm28,[rip+.Lmask]
    vbroadcasti32x4 zmm29,[rip+.Lcodes]
    vmovdqa64 zmm31,[rip+.Lperm]
    lea rdx,[r8+2*r10]
    mov eax,0xff00
    kmovw k1,eax
    mov eax,116
.p2align 5
.Lpair:
    vpbroadcastd zmm25,eax
    vmovdqa64 zmm27,[rip+.Lshift]
    scale_weight r8,16,20
    scale_weight r8+r10,17,21
    scale_weight rdx,18,22
    scale_weight rdx+r10,19,23
    vmovq xmm26,[r9+128]
    vpermps zmm26,zmm31,zmm26
    vmovdqu64 zmm24,[r9]
    vmovdqu64 zmm27,[r9+64]
    scale_dot 0,16,20
    scale_dot 1,17,21
    scale_dot 2,18,22
    scale_dot 3,19,23,27
    add rdx,34
    add r9,192
    add r8,34
    dec ecx
    jne .Lpair

    // Every low byte must be in 0..15. No provisional writes on a miss.
    mov eax,0xf0
    vpbroadcastd zmm25,eax
    vptestmd k2,zmm5,zmm25
    xor eax,eax
    kortestw k2,k2
    jne .Ldone

    // Identical even/odd merge and +4, +2, +1 reduction to mxrows_512.inc.
    vmovdqa64 zmm31,[rip+.Lsort]
    vshuff32x4 zmm16,zmm0,zmm1,0x44
    vshuff32x4 zmm17,zmm0,zmm1,0xee
    vshuff32x4 zmm18,zmm2,zmm3,0x44
    vshuff32x4 zmm19,zmm2,zmm3,0xee
    vaddps zmm16,zmm16,zmm17
    vaddps zmm18,zmm18,zmm19
    vshuff32x4 zmm20,zmm16,zmm18,0x88
    vshuff32x4 zmm21,zmm16,zmm18,0xdd
    vaddps zmm20,zmm20,zmm21
    vpermpd zmm20,zmm31,zmm20
    vextractf64x4 ymm21,zmm20,1
    vaddps ymm0,ymm20,ymm21
    vextractf128 xmm1,ymm0,1
    vhaddps xmm0,xmm0,xmm1
    vmovups [r11],xmm0
    mov eax,1
.Ldone:
    vzeroupper
    ret
#ifdef _WIN32
.seh_endproc
.section .rdata,"dr"
#else
.size mxscale65_try,.-mxscale65_try
.section .rodata
#endif
.p2align 6
.Lscales:
    // E8M0 half-scale for 116..131. The E2M1 table above is doubled.
    .set .Lexp,115
    .rept 16
        .long .Lexp << 23
        .set .Lexp,.Lexp+1
    .endr
.Lperm:
    .fill 8,4,0
    .fill 8,4,1
.Lsort:
    .quad 0,2,4,6,1,3,5,7
.Lshift:
    .rept 2
        .fill 8,2,0
        .fill 8,2,4
    .endr
.Lcodes:
    .byte 12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0
.Lmask:
    .long 0x0f0f0f0f
#ifndef _WIN32
.section .note.GNU-stack,"",@progbits
#endif
