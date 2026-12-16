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

.macro q4d_header src,sc,tmp,mask
    // Decode the packed high bits, retaining scales before minima.
    vmovdqu xmm\src,[r8]
    vpshufd xmm\sc,xmm\src,0xa5
    vpshufd xmm\tmp,xmm\src,0xff
    vpsrlvd xmm\sc,xmm\sc,[rip+.Lq4d_top]
    vpsrlvd xmm\tmp,xmm\tmp,[rip+.Lq4d_low]
    vpand xmm\sc,xmm\sc,[rip+.Lq4d_mask]
    vpand xmm\tmp,xmm\tmp,xmm\mask
    vpor xmm\sc,xmm\sc,xmm\tmp
    vinserti128 ymm\sc,ymm\sc,xmm\sc,1
.endm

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
    q4d_header 2,13,3,12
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

// For two to four input columns, share the same decoded Q4_K header,
// nibbles and eight scales. Keep each column's eight product sums in
// a YMM, and each pair's four minimum sums in separate 128-bit halves.
// Larger groups use multiple tiles in the same worker buffer.
#ifndef LLMCPU_VL
// (blocks, codes, Q8_K activation, pair sums, tile width)
// One panel per superblock. Each token contributes 256 code bytes,
// 16 bytes of adjacent signed sums and four copies of its delta.
kernel llmcpu_q4m_prepare,1,0
    mov eax,r10d
    shl eax,4
    imul r10d,r10d,288
.p2align 5
.Lq4m_prep:
    .irp j,0,1,2,3,4,5,6,7
        vmovdqu ymm0,[r8+4+32*\j]
        vmovdqu [rdx+32*\j],ymm0
    .endr
    vmovdqu xmm4,[r8+260]
    vphaddw xmm4,xmm4,[r8+276]
    vbroadcastss xmm5,[r8]
    vmovdqu [r9],xmm4
    vmovups [r9+rax],xmm5
    add r8,292
    add rdx,r10
    add r9,r10
    dec ecx
    jne .Lq4m_prep
end_kernel llmcpu_q4m_prepare,0
#endif

// A four-product subgroup is at most 4*15*128 in magnitude. Multiply
// its two signed pair sums by the same six-bit scale in each dword.
.macro q4m_dot vnni,i,t,sum,first
    vpmaddubsw ymm15,ymm13,[r9+256*\t+32*(\i)]
    .if \first
        vpmaddwd ymm\sum,ymm15,ymm14
    .elseif \vnni
        {vex} vpdpwssd ymm\sum,ymm15,ymm14
    .else
        vpmaddwd ymm15,ymm15,ymm14
        vpaddd ymm\sum,ymm\sum,ymm15
    .endif
.endm
.macro q4m_scale vnni,n,i
    vpshufb ymm14,ymm11,[rip+.Lq4d_sel+32*(\i)]
    // A spare pair of accumulators shortens the two-column VNNI chain.
    .if \n == 2 && ((\i)&1)
        q4m_dot \vnni,\i,0,8,(\i)==1
        q4m_dot \vnni,\i,1,9,(\i)==1
    .else
        q4m_dot \vnni,\i,0,6,(\i)==0
        q4m_dot \vnni,\i,1,7,(\i)==0
        .if \n>=3
            q4m_dot \vnni,\i,2,8,(\i)==0
        .endif
        .if \n==4
            q4m_dot \vnni,\i,3,9,(\i)==0
        .endif
    .endif
.endm

// Products stay independent of the four signed minimum corrections.
// Keep D and Dmin in ymm14 and ymm12. Negate Q8.d before multiplying.
.macro q4m_update n,t,sum
    vbroadcastss ymm13,[r9+272*\n+16*\t]
    vcvtdq2ps ymm\sum,ymm\sum
    vmulps ymm13,ymm13,ymm14
    vfmadd231ps ymm\t,ymm13,ymm\sum
.endm
.macro q4m_mins n,p,acc,reg
    vpmaddwd \reg\()6,\reg\()11,[r9+256*\n+32*\p]
    vmovups \reg\()7,[r9+272*\n+32*\p]
    vxorps \reg\()7,\reg\()7,[rip+.Lq4m_neg]
    vmulps \reg\()7,\reg\()7,\reg\()12
    vcvtdq2ps \reg\()6,\reg\()6
    vfmadd231ps \reg\()\acc,\reg\()7,\reg\()6
.endm

// Fold each pair of product sums over lanes four apart. Together with
// the minima, add lanes two apart, then adjacent lanes, then the totals.
.macro q4m_reduce a,b,m,idx,both
    vperm2f128 ymm6,ymm\a,ymm\b,0x20
    vperm2f128 ymm7,ymm\a,ymm\b,0x31
    vaddps ymm6,ymm7,ymm6
    vshufps ymm7,ymm6,ymm\m,0x44
    vshufps ymm6,ymm6,ymm\m,0xee
    vaddps ymm7,ymm7,ymm6
    vpermilps ymm6,ymm7,0xb1
    vaddps ymm7,ymm7,ymm6
    vpermilps ymm6,ymm7,0x4e
    vaddps ymm7,ymm6,ymm7
    mov rcx,[rdx+16*\idx+8]
    vmovss [rcx+rax],xmm7
    .if \both
        vextractf128 xmm7,ymm7,1
        mov rcx,[rdx+16*\idx+24]
        vmovss [rcx+rax],xmm7
    .endif
.endm

// (blocks, vectors, weights, panel, rows, weight stride)
.macro q4m_strip name,vnni,n
    .if \vnni
        vnni_entry \name,2
    .else
        kernel \name,2
    .endif
    mov eax,ecx
    shl rax,32
    or r10,rax
    imul eax,ecx,144
    sub r11,rax
    xor eax,eax
    vmovdqa ymm10,[rip+.Lq4d_nib]
.Lq4m_row\@:
    .irp t,0,1,2,3
        .if \n>\t
            vxorps ymm\t,ymm\t,ymm\t
        .endif
    .endr
    vxorps ymm4,ymm4,ymm4
    .if \n>2
        vxorps ymm5,ymm5,ymm5
    .endif
.p2align 5
.Lq4m_block\@:
    q4d_header 12,11,13,10
    .irp i,0,1,2,3
        vmovdqu ymm12,[r8+16+32*\i]
        vpand ymm13,ymm12,ymm10
        q4m_scale \vnni,\n,(2*\i)
        vpsrld ymm13,ymm12,4
        vpand ymm13,ymm13,ymm10
        q4m_scale \vnni,\n,(2*\i+1)
    .endr
    .if \n==2
        vpaddd ymm6,ymm6,ymm8
        vpaddd ymm7,ymm7,ymm9
    .endif
    vpbroadcastd xmm12,[r8]
    vcvtph2ps ymm12,xmm12
    vmovsldup ymm14,ymm12
    vmovshdup ymm12,ymm12
    vpshufb ymm11,ymm11,[rip+.Lq4d_mins]
    q4m_update \n,0,6
    q4m_update \n,1,7
    .if \n>=3
        q4m_update \n,2,8
    .endif
    .if \n==4
        q4m_update \n,3,9
    .endif
    q4m_mins \n,0,4,ymm
    .if \n==3
        q4m_mins \n,1,5,xmm
    .elseif \n==4
        q4m_mins \n,1,5,ymm
    .endif
    add r8,144
    add r9,288*\n
    dec ecx
    jne .Lq4m_block\@
    q4m_reduce 0,1,4,0,1
    .if \n==3
        q4m_reduce 2,2,5,2,0
    .elseif \n==4
        q4m_reduce 2,3,5,2,1
    .endif
    dec r10
    test r10d,r10d
    jz .Lq4m_end\@
    mov rcx,r10
    shr rcx,32
    imul rcx,rcx,288*\n
    sub r9,rcx
    mov rcx,r10
    shr rcx,32
    add r8,r11
    add rax,4
    jmp .Lq4m_row\@
.Lq4m_end\@:
    .if \vnni
        finish \name
    .else
        end_kernel \name
    .endif
.endm

.irp n,2,3,4
#ifndef LLMCPU_VL
    q4m_strip llmcpu_q4m_avx2_\n,0,\n
#endif
#ifndef LLMCPU_TEST_AVX2_ONLY
    q4m_strip llmcpu_q4m_vnni_\n,1,\n
#endif
.endr
.purgem q4m_dot
.purgem q4m_scale
.purgem q4m_update
.purgem q4m_mins
.purgem q4m_reduce
.purgem q4m_strip
.purgem q4d_header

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
.Lq4d_mins:
    .rept 2
        .byte 8,255,9,255,10,255,11,255,12,255,13,255,14,255,15,255
    .endr
.Lq4m_neg: .fill 8,4,0x80000000
.Lq4d_neg: .long 0,0x80000000,0,0
.Lq5d_high: .long 0x10101010
.text
