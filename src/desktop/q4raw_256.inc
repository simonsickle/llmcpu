// Ordinary 144-byte Q4_K x 292-byte Q8_K dot, in pinned x86 order.
// The strip path aligns one activation for all rows. Its contiguous
// 256-byte code blocks precede 32-byte records containing both signs
// of Q8.d and eight neighboring pairs of original signed sums.
.text
#ifndef LLMCPU_VL
kernel llmcpu_q4raw_prep_avx2,0,0
    mov eax,ecx
    shl rax,8
    add rax,rdx
.p2align 5
.Lq4d_prep:
    .irp i,0,1,2,3,4,5,6,7
        vmovdqu ymm0,[r8+4+32*\i]
        vmovdqu [rdx+32*\i],ymm0
    .endr
    vbroadcastss xmm4,[r8]
    vxorps xmm4,xmm4,[rip+.Lq4d_neg]
    vmovdqu xmm5,[r8+260]
    vphaddw xmm5,xmm5,[r8+276]
    vmovups [rax],xmm4
    vmovdqu [rax+16],xmm5
    add rdx,256
    add r8,292
    add rax,32
    dec ecx
    jne .Lq4d_prep
end_kernel llmcpu_q4raw_prep_avx2,0
#endif

// (blocks, scalar output, raw weight row, original Q8_K activation)
// Strip uses a prepared input and adds (positive rows, byte stride).
.macro q4d_kernel name,vnni,strip
    .if \vnni
        vnni_entry \name,(2*\strip),(2-\strip)
    .else
        kernel \name,(2*\strip),(2-\strip)
    .endif
    .if \strip
        // Keep the original K in the high half and count rows below.
        mov eax,ecx
        shl rax,32
        or r10,rax
        imul eax,ecx,144
        sub r11,rax
    .endif
    vmovdqa ymm12,[rip+.Lq4d_nib]
    .if \strip
        .irp i,6,7,8,9,10,11
            vmovdqa ymm\i,[rip+.Lq4d_sel+32*(\i-6)]
        .endr
    .endif
.Lq4d_row\@:
    vxorps ymm0,ymm0,ymm0
    vxorps xmm1,xmm1,xmm1
    .if \strip
        mov eax,ecx
        shl rax,8
        add rax,r9
    .endif
.p2align 5
.Lq4d_loop\@:
    // Decode the packed high bits, retaining scales before minima.
    vmovdqu xmm2,[r8]
    vpshufd xmm13,xmm2,0xa5
    vpshufd xmm3,xmm2,0xff
    vpsrlvd xmm13,xmm13,[rip+.Lq4d_top]
    vpsrlvd xmm3,xmm3,[rip+.Lq4d_low]
    vpand xmm13,xmm13,[rip+.Lq4d_mask]
    vpand xmm3,xmm3,xmm12
    vpor xmm13,xmm13,xmm3
    vinserti128 ymm13,ymm13,xmm13,1
    // Each pair is bounded by 2*15*128. Scaling and adding the
    // eight four-product groups stays in int32, including Q8=-128.
    .irp i,0,1,2,3
        vmovdqu ymm5,[r8+16+32*\i]
        vpand ymm4,ymm5,ymm12
        vpsrld ymm5,ymm5,4
        vpand ymm5,ymm5,ymm12
        vpmaddubsw ymm4,ymm4,[r9+4*(1-\strip)+64*\i]
        vpmaddubsw ymm5,ymm5,[r9+4*(1-\strip)+64*\i+32]
        .if \strip && \i == 0
            vpshufb ymm14,ymm13,ymm6
            vpshufb ymm15,ymm13,ymm7
        .elseif \strip && \i == 1
            vpshufb ymm14,ymm13,ymm8
            vpshufb ymm15,ymm13,ymm9
        .elseif \strip && \i == 2
            vpshufb ymm14,ymm13,ymm10
            vpshufb ymm15,ymm13,ymm11
        .else
            vpshufb ymm14,ymm13,[rip+.Lq4d_sel+64*\i]
            vpshufb ymm15,ymm13,[rip+.Lq4d_sel+64*\i+32]
        .endif
        .if \i == 0
            vpmaddwd ymm2,ymm4,ymm14
            vpmaddwd ymm3,ymm5,ymm15
        .elseif \vnni
            {vex} vpdpwssd ymm2,ymm4,ymm14
            {vex} vpdpwssd ymm3,ymm5,ymm15
        .else
            vpmaddwd ymm4,ymm4,ymm14
            vpmaddwd ymm5,ymm5,ymm15
            vpaddd ymm2,ymm2,ymm4
            vpaddd ymm3,ymm3,ymm5
        .endif
    .endr
    vpaddd ymm2,ymm2,ymm3
    vcvtdq2ps ymm2,ymm2
    vmovd xmm4,[r8]
    vcvtph2ps xmm4,xmm4
    .if \strip
        vmulps xmm4,xmm4,[rax]
    .else
        vbroadcastss xmm5,[r9]
        vxorps xmm5,xmm5,[rip+.Lq4d_neg]
        vmulps xmm4,xmm5,xmm4
    .endif
    vshufps xmm5,xmm4,xmm4,0x55
    vbroadcastss ymm4,xmm4
    vfmadd231ps ymm0,ymm4,ymm2
    vpshufb xmm3,xmm13,[rip+.Lq4d_mins]
    .if \strip
        vpmaddwd xmm3,xmm3,[rax+16]
        add rax,32
        add r9,256
    .else
        vmovdqu xmm2,[r9+260]
        vphaddw xmm2,xmm2,[r9+276]
        vpmaddwd xmm3,xmm3,xmm2
        add r9,292
    .endif
    vcvtdq2ps xmm3,xmm3
    vfmadd231ps xmm1,xmm5,xmm3
    add r8,144
    dec ecx
    jne .Lq4d_loop\@
    // Products and minima have separate reduction trees until now.
    vextractf128 xmm2,ymm0,1
    vmovhlps xmm3,xmm1,xmm1
    vaddps xmm0,xmm2,xmm0
    vaddps xmm1,xmm3,xmm1
    vmovhlps xmm2,xmm0,xmm0
    vmovshdup xmm3,xmm1
    vaddps xmm0,xmm0,xmm2
    vaddss xmm1,xmm1,xmm3
    vmovshdup xmm2,xmm0
    vaddss xmm0,xmm0,xmm2
    vaddss xmm0,xmm1,xmm0
    vmovss [rdx],xmm0
    .if \strip
        dec r10
        test r10d,r10d
        jz .Lq4d_done\@
        mov rcx,r10
        shr rcx,32
        mov eax,ecx
        shl rax,8
        sub r9,rax
        add r8,r11
        add rdx,4
        jmp .Lq4d_row\@
.Lq4d_done\@:
    .endif
    .if \vnni
        finish \name,(2-\strip)
    .else
        end_kernel \name,(2-\strip)
    .endif
.endm

#ifndef LLMCPU_VL
q4d_kernel llmcpu_q4raw_avx2,0,0
q4d_kernel llmcpu_q4raw_strip_avx2,0,1
#endif
#ifndef LLMCPU_TEST_AVX2_ONLY
q4d_kernel llmcpu_q4raw_vnni,1,0
q4d_kernel llmcpu_q4raw_strip_vnni,1,1
#endif
.purgem q4d_kernel

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 5
.Lq4d_sel:
    .irp i,0,1,2,3,4,5,6,7
        .fill 16,2,0x8000+\i
    .endr
.Lq4d_nib: .fill 8,4,0x0f0f0f0f
.Lq4d_top: .long 0,2,0,2
.Lq4d_low: .long 32,0,32,4
.Lq4d_mask: .long 0x3f3f3f3f,0x30303030,0x3f3f3f3f,0x30303030
.Lq4d_mins: .byte 8,255,9,255,10,255,11,255,12,255,13,255,14,255,15,255
.Lq4d_neg: .long 0,0x80000000,0,0
.text
