// Tiled raw Q4_K and Q5_K. Reuse the Q6_K transpose (including the
// +128 bias), the output transpose and the f6_interleave primitive.
// Include this file after fold6_512.inc.
.text

// (groups of 16, packed sums, input row pointers, K block offset)
// Transpose the sixteen signed int16 sums as eight dwords per token.
// Retaining both halves lets VPDPWSSD accumulate even extreme sums
// in int32, with no intermediate signed-word add.
.macro f4_sum_pair lo,hi
    vshufi32x4 zmm24,zmm\lo,zmm\hi,0x88
    vshufi32x4 zmm25,zmm\lo,zmm\hi,0xdd
    vmovdqa64 [rdx+64*\lo],zmm24
    vmovdqa64 [rdx+64*(\lo+4)],zmm25
.endm
kernel llmcpu_fold4_sums16,0,0
.Lf4_bsum_group:
    .irp i,0,1,2,3
        mov rax,[r8+8*\i]
        mov r10,[r8+8*(\i+4)]
        vmovdqu32 ymm\i,[rax+r9+260]
        vinserti64x4 zmm\i,zmm\i,[r10+r9+260],1
    .endr
    .irp i,16,17,18,19
        mov rax,[r8+8*(\i-8)]
        mov r10,[r8+8*(\i-4)]
        vmovdqu32 ymm\i,[rax+r9+260]
        vinserti64x4 zmm\i,zmm\i,[r10+r9+260],1
    .endr
    f6_interleave 0,1,2,3,20,21,22,23
    f6_interleave 16,17,18,19,24,25,26,27
    f4_sum_pair 0,16
    f4_sum_pair 1,17
    f4_sum_pair 2,18
    f4_sum_pair 3,19
    add r8,128
    add rdx,512
    dec ecx
    jne .Lf4_bsum_group
end_kernel llmcpu_fold4_sums16,0
.purgem f4_sum_pair

// (row stride, packed weights, first Q4_K or Q5_K block)
// Eight int32 scales followed by eight pairs [m,m] per row. The
// correction is 128 times the scaled sum of all 256 weight codes.
.macro f4_weights name,five
kernel \name,0,0
    mov ecx,ecx
    lea r9,[rdx+2048]
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    .if \five
        mov eax,0x10101010
        vpbroadcastd zmm29,eax
    .endif
    mov eax,0xff00
    kmovw k1,eax
    mov eax,8
.p2align 5
.Lf4_weight\@:
    vmovdqu xmm0,[r8]
    vpshufd xmm1,xmm0,0xa5
    vpshufd xmm2,xmm0,0xff
    vpsrlvd xmm1,xmm1,[rip+.Lf4_ab_shift]
    vpsrlvd xmm2,xmm2,[rip+.Lf4_c_shift]
    vpand xmm1,xmm1,[rip+.Lf4_ab_mask]
    vpternlogd xmm1,xmm2,xmm30,0xf8
    vpmovzxbd zmm2,xmm1
    vpslld zmm3,zmm2,16
    vpord zmm2{k1},zmm2,zmm3
    vmovdqa64 [r9],zmm2
    vpshufd xmm0,xmm0,0
    vcvtph2ps xmm0,xmm0
    // Match ggml_fp16_to_fp32(+0) under round-down.
    vpxord zmm31,zmm31,zmm31
    vsubps xmm0,xmm0,xmm31
    vmovss [r9+512],xmm0
    vextractps DWORD PTR [r9+520],xmm0,1

    vshufi32x4 zmm1,zmm1,zmm1,0
    .if \five
        // One byte of Q5_K.qh carries bit four of the eight codes
        // at a shared position in the eight 32-value groups.
        vbroadcasti64x4 zmm22,[r8+16]
    .endif
    .irp h,0,1
        vmovdqu64 zmm16,[r8+16+32*\five+64*\h]
        vpandd zmm17,zmm16,zmm30
        vpsrlw zmm16,zmm16,4
        vpandd zmm16,zmm16,zmm30
        vshufi32x4 zmm18,zmm17,zmm16,0x44
        vshufi32x4 zmm19,zmm17,zmm16,0xee
        .if \five
            vptestmb k2,zmm22,[rip+.Lf5_bits+128*\h]
            vptestmb k3,zmm22,[rip+.Lf5_bits+128*\h+64]
            vpaddb zmm18{k2},zmm18,zmm29
            vpaddb zmm19{k3},zmm19,zmm29
        .endif
        vmovdqa64 [rdx+128*\h],zmm18
        vmovdqa64 [rdx+128*\h+64],zmm19
        vpshufb zmm20,zmm1,[rip+.Lf4_scales+128*\h]
        vpshufb zmm21,zmm1,[rip+.Lf4_scales+128*\h+64]
        vpdpbusd zmm31,zmm18,zmm20
        vpdpbusd zmm31,zmm19,zmm21
    .endr
    vextracti64x4 ymm0,zmm31,1
    vpaddd ymm0,ymm0,ymm31
    vextracti128 xmm2,ymm0,1
    vpaddd xmm0,xmm0,xmm2
    vpshufd xmm2,xmm0,0x4e
    vpaddd xmm0,xmm0,xmm2
    vpshufd xmm2,xmm0,0xb1
    vpaddd xmm0,xmm0,xmm2
    vpslld xmm0,xmm0,7
    vmovd [r9+516],xmm0
    add r8,rcx
    add rdx,256
    add r9,64
    dec eax
    jne .Lf4_weight\@
end_kernel \name,0
.endm
f4_weights llmcpu_fold4_w8,0
f4_weights llmcpu_fold5_w8,1
.purgem f4_weights

// (groups of 16, partial results, weights, activations, group stride, sums)
// Eight rows and sixteen tokens. A 32-term partial can exceed int16,
// while even the biased Q5_K total 256*255*31*63 fits in int32.
// Unsigned activations multiply positive signed bytes in [0,31].
.macro f4_kernel name,fused
kernel \name,2
.Lf4_group\@:
    .irp i,0,1,2,3,4,5,6,7
        vpxord zmm2\i,zmm2\i,zmm2\i
    .endr
    xor eax,eax
.p2align 5
.Lf4_inner\@:
    .irp i,0,1,2,3,4,5,6,7
        vpxord zmm\i,zmm\i,zmm\i
    .endr
    .irp t,0,1,2,3,4,5,6,7
        vmovdqa64 zmm1\t,[r9+64*\t]
    .endr
    .irp t,0,1,2,3,4,5,6,7
        .irp i,0,1,2,3,4,5,6,7
            vpdpbusd zmm\i,zmm1\t,[r8+rax*8+256*\i+4*\t]{1to16}
        .endr
    .endr
    .irp i,0,1,2,3,4,5,6,7
        vpmulld zmm\i,zmm\i,[r8+rax+2048+64*\i]{1to16}
    .endr
    .irp i,0,1,2,3,4,5,6,7
        vpaddd zmm2\i,zmm2\i,zmm\i
    .endr
    add r9,512
    add eax,4
    cmp eax,32
    jne .Lf4_inner\@

    .irp i,0,1,2,3,4,5,6,7
        vpxord zmm\i,zmm\i,zmm\i
    .endr
    .irp t,0,1,2,3,4,5,6,7
        vmovdqa64 zmm16,[r11+64*\t]
        .irp i,0,1,2,3,4,5,6,7
            vpdpwssd zmm\i,zmm16,[r8+2080+64*\i+4*\t]{1to16}
        .endr
    .endr

    // Match the compiled tiled reference, including the intermediate
    // rounding after d*sum and the separate path without __FMA__.
    vmovaps zmm16,[r9]
    .irp i,0,1,2,3,4,5,6,7
        vpsubd zmm2\i,zmm2\i,[r8+2564+64*\i]{1to16}
        vcvtdq2ps zmm2\i,zmm2\i
        vcvtdq2ps zmm\i,zmm\i
        vmulps zmm2\i,zmm2\i,[r8+2560+64*\i]{1to16}
        .if \fused
            vfnmadd231ps zmm2\i,zmm\i,[r8+2568+64*\i]{1to16}
            vfmadd213ps zmm2\i,zmm16,[rdx+64*\i]
        .else
            vmulps zmm\i,zmm\i,[r8+2568+64*\i]{1to16}
            vsubps zmm2\i,zmm2\i,zmm\i
            vmulps zmm2\i,zmm2\i,zmm16
            vaddps zmm2\i,zmm2\i,[rdx+64*\i]
        .endif
        vmovaps [rdx+64*\i],zmm2\i
    .endr
    add r9,64
    add r11,512
    add rdx,r10
    dec ecx
    jne .Lf4_group\@
end_kernel \name
.endm
f4_kernel llmcpu_fold4_tile_512,0
f4_kernel llmcpu_fold4_fma_512,1
.purgem f4_kernel

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lf5_bits:
    .irp i,0,1,2,3,4,5,6,7
        .fill 32,1,(1<<\i)
    .endr
.Lf4_scales:
    .irp i,0,1,2,3,4,5,6,7
        .fill 32,1,\i
    .endr
.Lf4_ab_shift: .long 0,2,0,2
.Lf4_c_shift: .long 32,0,32,4
.Lf4_ab_mask: .long 0x3f3f3f3f,0x30303030,0x3f3f3f3f,0x30303030
