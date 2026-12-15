// Ordinary Q4_K and Q5_K x Q8_K dots in pinned x86 order.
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

// Q4_K retains four minimum chains. Q5_K sums all four products as
// integers before updating one FP32 scalar, with contraction chosen
// to match the linked x86 reference. Both use wrapping signed VPHADDW.
.macro q45_minimum q5,fused
    .if \q5
        vpshufd xmm2,xmm3,0x4e
        vpaddd xmm3,xmm3,xmm2
        vpshufd xmm2,xmm3,0xb1
        vpaddd xmm3,xmm3,xmm2
        vcvtdq2ps xmm3,xmm3
        .if \fused
            vfmadd231ss xmm1,xmm5,xmm3
        .else
            vmulss xmm3,xmm5,xmm3
            vaddss xmm1,xmm1,xmm3
        .endif
    .else
        vcvtdq2ps xmm3,xmm3
        vfmadd231ps xmm1,xmm5,xmm3
    .endif
.endm

.macro q45_store q5
    .if \q5
        vextractf128 xmm2,ymm0,1
        vaddps xmm0,xmm2,xmm0
        vmovhlps xmm2,xmm0,xmm0
        vaddps xmm0,xmm0,xmm2
        vmovshdup xmm2,xmm0
        vaddss xmm0,xmm0,xmm2
        vaddss xmm0,xmm0,xmm1
        vmovss [rdx],xmm0
    .else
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
    .endif
.endm

// Move bit b of every byte to position four without affecting
// adjacent nibbles. Shifts by fewer than eight bits suffice.
.macro q5d_bit dst,b
    .if (\b)<4
        vpslld ymm8,ymm6,4-(\b)
        vpand ymm8,ymm8,ymm7
    .elseif (\b)>4
        vpsrld ymm8,ymm6,(\b)-4
        vpand ymm8,ymm8,ymm7
    .else
        vpand ymm8,ymm6,ymm7
    .endif
    vpor ymm\dst,ymm\dst,ymm8
.endm

// (blocks, scalar output, raw weight row, original Q8_K activation)
// Strip uses a prepared input and adds (positive rows, byte stride).
.macro q4d_kernel name,vnni,strip,q5=0,fused=1
    .if \vnni
        vnni_entry \name,(2*\strip),(2-(\strip|\q5))
    .else
        kernel \name,(2*\strip),(2-(\strip|\q5))
    .endif
    .if \strip
        // Keep the original K in the high half and count rows below.
        mov eax,ecx
        shl rax,32
        or r10,rax
        imul eax,ecx,144+32*\q5
        sub r11,rax
    .endif
    vmovdqa ymm12,[rip+.Lq4d_nib]
    .if \q5
        vpbroadcastd ymm7,[rip+.Lq5d_high]
    .elseif \strip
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
    .if \q5
        vmovdqu ymm6,[r8+16]
    .endif
    // Each pair is bounded by 2*31*128. Scaling and adding the
    // eight four-product groups stays in int32, including Q8=-128.
    .irp i,0,1,2,3
        vmovdqu ymm5,[r8+16+32*\q5+32*\i]
        vpand ymm4,ymm5,ymm12
        vpsrld ymm5,ymm5,4
        vpand ymm5,ymm5,ymm12
        .if \q5
            q5d_bit 4,2*\i
            q5d_bit 5,2*\i+1
        .endif
        vpmaddubsw ymm4,ymm4,[r9+4*(1-\strip)+64*\i]
        vpmaddubsw ymm5,ymm5,[r9+4*(1-\strip)+64*\i+32]
        .if \strip && !\q5 && \i == 0
            vpshufb ymm14,ymm13,ymm6
            vpshufb ymm15,ymm13,ymm7
        .elseif \strip && !\q5 && \i == 1
            vpshufb ymm14,ymm13,ymm8
            vpshufb ymm15,ymm13,ymm9
        .elseif \strip && !\q5 && \i == 2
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
    q45_minimum \q5,\fused
    add r8,144+32*\q5
    dec ecx
    jne .Lq4d_loop\@
    // Products and minima have separate reduction trees until now.
    q45_store \q5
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
        finish \name,(2-(\strip|\q5))
    .else
        end_kernel \name,(2-(\strip|\q5))
    .endif
.endm

#ifndef LLMCPU_VL
q4d_kernel llmcpu_q4raw_avx2,0,0
q4d_kernel llmcpu_q4raw_strip_avx2,0,1
q4d_kernel llmcpu_q5raw_avx2_split,0,0,1,0
q4d_kernel llmcpu_q5raw_avx2_fma,0,0,1,1
q4d_kernel llmcpu_q5raw_strip_avx2_split,0,1,1,0
q4d_kernel llmcpu_q5raw_strip_avx2_fma,0,1,1,1
#endif
#ifndef LLMCPU_TEST_AVX2_ONLY
q4d_kernel llmcpu_q4raw_vnni,1,0
q4d_kernel llmcpu_q4raw_strip_vnni,1,1
q4d_kernel llmcpu_q5raw_vnni_split,1,0,1,0
q4d_kernel llmcpu_q5raw_vnni_fma,1,0,1,1
q4d_kernel llmcpu_q5raw_strip_vnni_split,1,1,1,0
q4d_kernel llmcpu_q5raw_strip_vnni_fma,1,1,1,1
#endif
.purgem q4d_kernel
.purgem q5d_bit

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
.Lq5d_high: .long 0x10101010
.text
