// AVX2 dense singleton. Duplicate each half group in the input panel so
// the two 128-bit lanes can score different rows using the same Q8_K codes.
// The 512*K bytes of codes precede K 64-byte records of scales and sums.
// (positive blocks per row, panel, original input)
kernel llmcpu_q4raw2_prep_avx2,0,0
    mov eax,ecx
    shl rax,9
    add rax,rdx
.p2align 5
.Lq4p_prepare:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vbroadcasti128 ymm0,[r8+4+16*\i]
        vmovdqu [rdx+32*\i],ymm0
    .endr
    vbroadcastss ymm4,[r8]
    vxorps ymm4,ymm4,[rip+.Lq4p_neg]
    vmovdqu xmm5,[r8+260]
    vphaddw xmm5,xmm5,[r8+276]
    vinserti128 ymm5,ymm5,xmm5,1
    vmovups [rax],ymm4
    vmovdqu [rax+32],ymm5
    add rdx,512
    add r8,292
    add rax,64
    dec ecx
    jne .Lq4p_prepare
end_kernel llmcpu_q4raw2_prep_avx2,0

// Keep each row's original lanes 0..3 and 4..7 in separate YMM sums.
// A pair has magnitude at most 2*15*128 before scaling. Each scaled
// int32 sum is bounded by 8*4*15*128*63, including -128 activations.
.macro q4p_half group,half,sum
    vmovdqu xmm7,[r8+16+32*\group+16*\half]
    vinserti128 ymm7,ymm7,[r8+r11+16+32*\group+16*\half],1
    vpand ymm8,ymm7,ymm11
    vpsrld ymm7,ymm7,4
    vpand ymm7,ymm7,ymm11
    vpmaddubsw ymm8,ymm8,[r9+128*\group+32*\half]
    vpmaddubsw ymm7,ymm7,[r9+128*\group+32*\half+64]
    .if \group == 0
        vpmaddwd ymm\sum,ymm8,ymm5
    .else
        vpmaddwd ymm8,ymm8,ymm5
        vpaddd ymm\sum,ymm\sum,ymm8
    .endif
    vpmaddwd ymm7,ymm7,ymm6
    vpaddd ymm\sum,ymm\sum,ymm7
.endm

// (blocks, scores, contiguous Q4_K rows, panel, positive even row count)
kernel llmcpu_q4raw2_avx2,1,1
    mov eax,ecx
    shl rax,32
    or r10,rax
    imul r11d,ecx,144
    vmovdqa ymm11,[rip+.Lq4d_nib]
    .irp i,12,13,14,15
        vmovdqa ymm\i,[rip+.Lq4d_sel+32*(\i-12)]
    .endr
.Lq4p_row:
    vxorps ymm0,ymm0,ymm0
    vxorps ymm1,ymm1,ymm1
    vxorps ymm2,ymm2,ymm2
    mov eax,ecx
    shl rax,9
    add rax,r9
.p2align 5
.Lq4p_block:
    vmovdqu xmm3,[r8]
    vinserti128 ymm3,ymm3,[r8+r11],1
    vpshufd ymm4,ymm3,0xa5
    vpshufd ymm5,ymm3,0xff
    vpsrlvd ymm4,ymm4,[rip+.Lq4p_top]
    vpsrlvd ymm5,ymm5,[rip+.Lq4p_low]
    vpand ymm4,ymm4,[rip+.Lq4p_mask]
    vpand ymm5,ymm5,ymm11
    vpor ymm4,ymm4,ymm5
    .irp i,0,1,2,3
        .if \i == 2
            // Bring scales 4..7 down. Keep all minima in place.
            vpshufd ymm4,ymm4,0xe1
        .endif
        .if \i % 2
            vpshufb ymm5,ymm4,ymm14
            vpshufb ymm6,ymm4,ymm15
        .else
            vpshufb ymm5,ymm4,ymm12
            vpshufb ymm6,ymm4,ymm13
        .endif
        q4p_half \i,0,9
        q4p_half \i,1,10
    .endr
    // Convert only d,dmin. Each factor pair appears twice in its lane.
    vpshufd ymm3,ymm3,0
    vpermq ymm3,ymm3,0x88
    vcvtph2ps ymm3,xmm3
    vmulps ymm3,ymm3,[rax]
    vshufps ymm5,ymm3,ymm3,0
    vshufps ymm6,ymm3,ymm3,0x55
    vcvtdq2ps ymm9,ymm9
    vcvtdq2ps ymm10,ymm10
    vfmadd231ps ymm0,ymm5,ymm9
    vfmadd231ps ymm1,ymm5,ymm10
    vpshufb ymm4,ymm4,[rip+.Lq4p_mins]
    vpmaddwd ymm4,ymm4,[rax+32]
    vcvtdq2ps ymm4,ymm4
    vfmadd231ps ymm2,ymm6,ymm4
    add r8,144
    add r9,512
    add rax,64
    dec ecx
    jne .Lq4p_block
    // Fold the product halves first. Then fold the four minima and
    // four products independently by 2, then 1, before the final add.
    vaddps ymm0,ymm1,ymm0
    vshufps ymm3,ymm2,ymm0,0x4e
    vshufps ymm4,ymm2,ymm0,0xe4
    vaddps ymm3,ymm3,ymm4
    vshufps ymm4,ymm3,ymm3,0xb1
    vaddps ymm3,ymm3,ymm4
    vshufps ymm4,ymm3,ymm3,0x4e
    vaddps ymm3,ymm3,ymm4
    vextractf128 xmm4,ymm3,1
    vunpcklps xmm3,xmm3,xmm4
    vmovq [rdx],xmm3
    sub r10,2
    test r10d,r10d
    jz .Lq4p_done
    add r8,r11
    add rdx,8
    mov rcx,r10
    shr rcx,32
    mov eax,ecx
    shl rax,9
    sub r9,rax
    jmp .Lq4p_row
.Lq4p_done:
end_kernel llmcpu_q4raw2_avx2,1
.purgem q4p_half

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 5
.Lq4p_top:  .long 0,2,0,2,0,2,0,2
.Lq4p_low:  .long 32,0,32,4,32,0,32,4
.Lq4p_mask:
    .rept 2
        .long 0x3f3f3f3f,0x30303030,0x3f3f3f3f,0x30303030
    .endr
.Lq4p_mins:
    .rept 2
        .byte 8,255,9,255,10,255,11,255,12,255,13,255,14,255,15,255
    .endr
.Lq4p_neg:
    .rept 4
        .long 0,0x80000000
    .endr
.text
