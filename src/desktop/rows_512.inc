// Output rows grouped into pairs. Each half of a ZMM holds exactly
// the eight partial sums of one GGML row, including GGML's FMA order.
.text

// (blocks, 32-byte aligned workspace, llmcpu_row array, count, zero point)
// A 32-byte scale record per block follows the input records.
// The compact panels shift the activation to unsigned instead of the
// weights. This removes the eight per-input corrections from the panel.
// Check for -128 on the original signed bytes in both layouts.
.macro rows_prepare name,pitch
kernel \name,1,0
    mov r9d,r9d
    vpbroadcastb ymm4,r10d
    imul r10,r9,\pitch
    mov eax,ecx
    imul eax,r10d
    lea r11,[rdx+rax]
    vpbroadcastd ymm5,[rip+.LR_base]
    vpxor ymm3,ymm3,ymm3
    vmovd xmm17,r9d
.LR_prep_next\@:
    mov r9,[r8]
    mov eax,ecx
    vmovq xmm18,rdx
    vmovq xmm19,r11
.p2align 5
.LR_prep_k\@:
    vmovdqu ymm0,[r9+2]
    vpcmpeqb ymm1,ymm0,[rip+.LR_sign]
    vpor ymm3,ymm3,ymm1
    .if \pitch == 32
        vpxor ymm0,ymm0,ymm4
    .else
        vpxor ymm1,ymm1,ymm1
        {evex} vpdpbusd ymm1,ymm4,ymm0
        vpsubd ymm1,ymm5,ymm1
        vmovdqa [rdx+32],ymm1
    .endif
    vpbroadcastw xmm2,[r9]
    vcvtph2ps xmm2,xmm2
    vmovdqa [rdx],ymm0
    vmovss [r11],xmm2
    add r9,34
    add rdx,r10
    add r11,32
    dec eax
    jne .LR_prep_k\@
    vmovq rdx,xmm18
    vmovq r11,xmm19
    add r11,4
    add rdx,\pitch
    add r8,16
    vmovd eax,xmm17
    dec eax
    vmovd xmm17,eax
    jne .LR_prep_next\@
    vpmovmskb eax,ymm3
end_kernel \name,0
.endm
rows_prepare llmcpu_prepare_rows512,64
rows_prepare llmcpu_prepare_unsigned512,32
.purgem rows_prepare

// One 32-byte code vector per row. Q4_0 and Q5_0 share the same
// low and high nibbles. Q5_0 adds one 32-bit high plane in mask order.
// With unsigned Q8 activations the weights stay signed. Compute the
// -128*sum(weight) correction once per four products for all tokens.
.macro rows_weights bits,addr,w,scale,pitch=64,bias=0
    .if \bits < 8
        vbroadcasti32x4 ymm\w,[\addr+4*\bits-14]
        vbroadcasti32x4 ymm24,[\addr+r10+4*\bits-14]
        vinserti64x4 zmm\w,zmm\w,ymm24,1
        vpsrlvw zmm\w,zmm\w,zmm27
        .if \bits == 5
            kmovd k1,[\addr+2]
            kmovd k2,[\addr+r10+2]
            kunpckdq k1,k2,k1
            .if \pitch == 32
                // Signed code: low nibble plus 0xf0 if bit 4 is clear.
                vpmovm2b zmm24,k1
                vpternlogd zmm\w,zmm28,zmm24,0xd1
            .else
                vpandd zmm\w,zmm\w,zmm28
                vpaddb zmm\w{k1},zmm\w,zmm29
            .endif
        .else
            vpandd zmm\w,zmm\w,zmm28
            .if \pitch == 32
                vpsubb zmm\w,zmm\w,zmm22
            .endif
        .endif
    .else
        vmovdqu8 ymm\w,[\addr+2]
        vinserti64x4 zmm\w,zmm\w,[\addr+r10+2],1
        .if \pitch == 64
            vpxord zmm\w,zmm\w,zmm29
        .endif
    .endif
    .if \pitch == 32
        vpxord zmm\bias,zmm\bias,zmm\bias
        vpdpbusd zmm\bias,zmm29,zmm\w
        vpsubd zmm\bias,zmm30,zmm\bias
    .endif
    vpbroadcastw xmm24,[\addr]
    vpbroadcastw xmm25,[\addr+r10]
    vinserti32x4 ymm24,ymm24,xmm25,1
    vcvtph2ps zmm\scale,ymm24
.endm

// 0x4b400000 is the FP32 encoding of 12582912, with unit spacing.
// |dot| <= 4*128*127, so subtracting this origin recovers the signed
// four-product integer exactly before its original scale and FMA.
.macro rows_dot acc,u,d,idx,bias=25,s=24
    vmovdqa64 zmm26,zmm\bias
    vpdpbusd zmm26,zmm\u,zmm\s
    vmulps zmm31,zmm\d,[r11+4*\idx]{1to16}
    // An exact integer zero must become +0 even under round-down.
    // The later scale multiplication and FMA keep the caller's mode.
    vsubps zmm26,zmm26,zmm30,{rn-sae}
    vfmadd231ps zmm\acc,zmm26,zmm31
.endm
.macro rows_accum pitch,idx,a,b,c=0,d=0
    vbroadcasti64x4 zmm24,[r9+\pitch*\idx]
    .if \pitch == 32
        rows_dot \a,24,20,\idx,18,16
        rows_dot \b,24,21,\idx,19,17
    .else
        vbroadcasti64x4 zmm25,[r9+64*\idx+32]
        rows_dot \a,16,20,\idx
        rows_dot \b,17,21,\idx
        .if \c
            rows_dot \c,18,22,\idx
            rows_dot \d,19,23,\idx
        .endif
    .endif
.endm

// For each of four rows, add lanes 0..3 to 4..7, then 0..1 to 2..3,
// then 0 to 1. Horizontal sums in a different order can change logits.
.macro rows_reduce idx,a,b
    vshuff32x4 zmm20,zmm\a,zmm\b,0x88
    vshuff32x4 zmm21,zmm\a,zmm\b,0xdd
    vaddps zmm20,zmm20,zmm21
    vpermpd zmm20,zmm31,zmm20
    vextractf64x4 ymm21,zmm20,1
    vaddps ymm\a,ymm20,ymm21
    vextractf128 xmm\b,ymm\a,1
    vhaddps xmm\a,xmm\a,xmm\b
    vmovups [rdx+16*\idx],xmm\a
.endm

// (blocks, up to 32 scores, first weight, prepared inputs, byte pitch)
// Four row pairs for one to four tokens, two pairs for five to eight.
// Keep every FP32 accumulator live until the last block.
.macro rows_tile name,bits,count,rows,pitch=64
kernel \name,-1
    .irp t,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if \t < \count*\rows/2
            vxorps zmm\t,zmm\t,zmm\t
        .endif
    .endr

    vpbroadcastd zmm30,[rip+.LR_base]
    .if \bits == 5 && \pitch == 64
        vpbroadcastd zmm29,[rip+.LR_bit4]
    .elseif \bits == 8 || \pitch == 32
        vpbroadcastd zmm29,[rip+.LR_sign]
    .endif
    .if \bits < 8
        vpbroadcastd zmm28,[rip+.LR_mask]
        vmovdqa64 zmm27,[rip+.LR_shift]
        .if \bits == 4 && \pitch == 32
            // Compact panels process four rows, leaving zmm22 free.
            vpbroadcastd zmm22,[rip+.LR_eight]
        .endif
    .endif
    imul eax,ecx,\pitch*\count
    lea r11,[r9+rax]
.p2align 5
.LR_body\@:
    rows_weights \bits,r8,16,20,\pitch,18
    lea rax,[r8+2*r10]
    rows_weights \bits,rax,17,21,\pitch,19
    .if \rows==8
        lea rax,[rax+2*r10]
        rows_weights \bits,rax,18,22
        lea rax,[rax+2*r10]
        rows_weights \bits,rax,19,23
        rows_accum \pitch,0,0,1,2,3
        .if \count>=2
            rows_accum \pitch,1,4,5,6,7
        .endif
        .if \count>=3
            rows_accum \pitch,2,8,9,10,11
        .endif
        .if \count>=4
            rows_accum \pitch,3,12,13,14,15
        .endif
    .else
        rows_accum \pitch,0,0,1
        rows_accum \pitch,1,2,3
        rows_accum \pitch,2,4,5
        rows_accum \pitch,3,6,7
        rows_accum \pitch,4,8,9
        .if \count>=6
            rows_accum \pitch,5,10,11
        .endif
        .if \count>=7
            rows_accum \pitch,6,12,13
        .endif
        .if \count>=8
            rows_accum \pitch,7,14,15
        .endif
    .endif
    add r8,4*\bits+2
    add r9,\pitch*\count
    add r11,32
    dec ecx
    jne .LR_body\@
    vmovdqa64 zmm31,[rip+.LR_sort]
    rows_reduce 0,0,1
    rows_reduce 1,2,3
    .if \count*\rows > 8
        rows_reduce 2,4,5
    .endif
    .if \count*\rows > 12
        rows_reduce 3,6,7
    .endif
    .if \count*\rows > 16
        rows_reduce 4,8,9
    .endif
    .if \count*\rows > 20
        rows_reduce 5,10,11
    .endif
    .if \count*\rows > 24
        rows_reduce 6,12,13
    .endif
    .if \count*\rows > 28
        rows_reduce 7,14,15
    .endif
end_kernel \name
.endm
.irp n,1,2,3,4
    rows_tile llmcpu_rows8_\n,8,\n,8
    rows_tile llmcpu_rows5_\n,5,\n,8
    rows_tile llmcpu_rows4_\n,4,\n,8
.endr
.irp n,5,6,7,8
    rows_tile llmcpu_rows8_\n,8,\n,4,32
    rows_tile llmcpu_rows5_\n,5,\n,4
    rows_tile llmcpu_rows5c_\n,5,\n,4,32
    rows_tile llmcpu_rows4_\n,4,\n,4,32
.endr
.purgem rows_weights
.purgem rows_dot
.purgem rows_accum
.purgem rows_reduce
.purgem rows_tile

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.LR_sort:
    .quad 0,2,4,6,1,3,5,7
.LR_shift:
    .rept 2
        .fill 8,2,0
        .fill 8,2,4
    .endr
.LR_sign: .fill 32,1,128
.LR_bit4: .fill 4,1,16
.LR_mask: .fill 4,1,15
.LR_eight: .fill 4,1,8
.LR_base: .long 0x4b400000
