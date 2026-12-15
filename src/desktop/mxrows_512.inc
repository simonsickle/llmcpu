// Row-major MXFP4. Each ZMM accumulator holds the even and odd block
// chains of ggml's AVX2 dot product in its separate 256-bit halves.
.text

// (block pairs, workspace, scattered inputs, token count)
// Per pair, put 64 codes and 64 correction bytes for each token ahead
// of one 64-byte record containing both FP32 scales of each token.
kernel llmcpu_mxprepare512,0,0
    mov r9d,r9d
    imul r10,r9,128
    lea r11,[rdx+r10]
    add r10,64
    vpxord zmm16,zmm16,zmm16
    mov eax,12
    vpbroadcastb zmm17,eax
    mov eax,128
    vpbroadcastb zmm18,eax
    kxorq k2,k2,k2
    vmovd xmm19,r9d
.Lmx_prepare:
    mov r9,[r8]
    mov eax,ecx
    vmovq xmm20,rdx
    vmovq xmm21,r11
.p2align 5
.Lmx_pair:
    vmovdqu ymm0,[r9+2]
    vinserti64x4 zmm0,zmm0,[r9+36],1
    vpcmpeqb k1,zmm0,zmm18
    korq k2,k2,k1
    vpxord zmm1,zmm1,zmm1
    vpdpbusd zmm1,zmm17,zmm0
    vpsubd zmm1,zmm16,zmm1
    vpbroadcastw xmm2,[r9]
    vpblendw xmm2,xmm2,[r9+32],2
    vcvtph2ps xmm2,xmm2
    vmovdqu64 [rdx],zmm0
    vmovdqu64 [rdx+64],zmm1
    vmovq [r11],xmm2
    add r9,68
    add rdx,r10
    add r11,r10
    dec eax
    jne .Lmx_pair
    vmovq rdx,xmm20
    vmovq r11,xmm21
    add rdx,128
    add r11,8
    add r8,16
    vmovd eax,xmm19
    dec eax
    vmovd xmm19,eax
    jne .Lmx_prepare
    kortestq k2,k2
    setne al
end_kernel llmcpu_mxprepare512,0

// The lookup maps the doubled E2M1 code to unsigned byte +12. Its
// signed correction for each four products is in the activation panel.
.macro mxrows_weights addr,w,d
    vbroadcasti32x4 ymm\w,[\addr+1]
    vbroadcasti32x4 ymm24,[\addr+18]
    vinserti64x4 zmm\w,zmm\w,ymm24,1
    vpsrlvw zmm\w,zmm\w,zmm27
    vpandd zmm\w,zmm\w,zmm28
    vpshufb zmm\w,zmm29,zmm\w
    movzx eax,BYTE PTR [\addr]
    vpbroadcastd ymm\d,[r11+rax*4]
    movzx eax,BYTE PTR [\addr+17]
    vpbroadcastd ymm24,[r11+rax*4]
    vinserti64x4 zmm\d,zmm\d,ymm24,1
.endm
// Reuse the correction register on its last consumer in each tile.
.macro mxrows_dot acc,w,d,tmp=25
    .if \tmp==25
        vmovdqa64 zmm25,zmm27
    .endif
    vpdpbusd zmm\tmp,zmm\w,zmm24
    vmulps zmm30,zmm\d,zmm26
    vcvtdq2ps zmm\tmp,zmm\tmp
    vfmadd231ps zmm\acc,zmm30,zmm\tmp
.endm
.macro mxrows_accum n,i,a,b,c=0,d=0
    vmovq xmm26,[r9+128*\n+8*\i]
    vpermps zmm26,zmm31,zmm26
    vmovdqu64 zmm24,[r9+128*\i]
    vmovdqu64 zmm27,[r9+128*\i+64]
    mxrows_dot \a,16,20
    .if \n<=4
        mxrows_dot \b,17,21
        mxrows_dot \c,18,22
        mxrows_dot \d,19,23,27
    .else
        mxrows_dot \b,17,21,27
    .endif
.endm
// Add each even/odd pair first. Preserve the lane ordering of
// hsum_float_8, including the final two pairwise additions.
.macro mxrows_sum i,a,b,c,d
    vshuff32x4 zmm16,zmm\a,zmm\b,0x44
    vshuff32x4 zmm17,zmm\a,zmm\b,0xee
    vshuff32x4 zmm18,zmm\c,zmm\d,0x44
    vshuff32x4 zmm19,zmm\c,zmm\d,0xee
    vaddps zmm16,zmm16,zmm17
    vaddps zmm18,zmm18,zmm19
    vshuff32x4 zmm20,zmm16,zmm18,0x88
    vshuff32x4 zmm21,zmm16,zmm18,0xdd
    vaddps zmm20,zmm20,zmm21
    vpermpd zmm20,zmm31,zmm20
    vextractf64x4 ymm21,zmm20,1
    vaddps ymm\a,ymm20,ymm21
    vextractf128 xmm\b,ymm\a,1
    vhaddps xmm\a,xmm\a,xmm\b
    vmovups [rdx+16*\i],xmm\a
.endm

// Four independent rows for one to four tokens. From five tokens up,
// process two rows and avoid reading any weight block twice. Odd
// token counts initialize a spare pair for the last four-lane store.
.macro mxrows_tile name,n,save=1
kernel \name,-1,\save
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if (\n<=4 && \i<\n*4) || (\n>=5 && \i<(\n+1)/2*4)
            vxorps zmm\i,zmm\i,zmm\i
        .endif
    .endr
    lea r11,[rip+.Lmx_e8m0]
    vpbroadcastd zmm28,[rip+.Lmx_mask]
    vbroadcasti32x4 zmm29,[rip+.Lmx_lut]
    vmovdqa64 zmm31,[rip+.Lmx_perm]
    .if \n<=4
        kmovq k3,rdx
        lea rdx,[r8+2*r10]
    .endif
.p2align 5
.Lmx_body\@:
    vmovdqa64 zmm27,[rip+.Lmx_shift]
    mxrows_weights r8,16,20
    mxrows_weights r8+r10,17,21
    .if \n<=4
        mxrows_weights rdx,18,22
        mxrows_weights rdx+r10,19,23
        mxrows_accum \n,0,0,1,2,3
        .if \n>=2
            mxrows_accum \n,1,4,5,6,7
        .endif
        .if \n>=3
            mxrows_accum \n,2,8,9,10,11
        .endif
        .if \n>=4
            mxrows_accum \n,3,12,13,14,15
        .endif
        add rdx,34
    .else
        mxrows_accum \n,0,0,1
        mxrows_accum \n,1,2,3
        mxrows_accum \n,2,4,5
        mxrows_accum \n,3,6,7
        mxrows_accum \n,4,8,9
        .if \n>=6
            mxrows_accum \n,5,10,11
        .endif
        .if \n>=7
            mxrows_accum \n,6,12,13
        .endif
        .if \n>=8
            mxrows_accum \n,7,14,15
        .endif
    .endif
    add r9,128*\n+64
    add r8,34
    dec ecx
    jne .Lmx_body\@
    .if \n<=4
        kmovq rdx,k3
    .endif
    vmovdqa64 zmm31,[rip+.Lmx_sort]
    mxrows_sum 0,0,1,2,3
    .if \n>=2
        mxrows_sum 1,4,5,6,7
    .endif
    .if \n>=3
        mxrows_sum 2,8,9,10,11
    .endif
    .if \n==4 || \n>=7
        mxrows_sum 3,12,13,14,15
    .endif
end_kernel \name,\save
.endm
// The single-token kernel uses only volatile registers on Win64.
mxrows_tile llmcpu_mxrows_1,1,0
.irp n,2,3,4,5,6,7,8
    mxrows_tile llmcpu_mxrows_\n, \n
.endr
.purgem mxrows_weights
.purgem mxrows_dot
.purgem mxrows_accum
.purgem mxrows_sum
.purgem mxrows_tile

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lmx_perm:
    .fill 8,4,0
    .fill 8,4,1
.Lmx_sort:
    .quad 0,2,4,6,1,3,5,7
.Lmx_shift:
    .rept 2
        .fill 8,2,0
        .fill 8,2,4
    .endr
.Lmx_lut: .byte 12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0
.Lmx_mask: .long 0x0f0f0f0f
.p2align 6
// GGML halves E8M0 because the E2M1 table is doubled. Exponents
// 0 and 1 are subnormals and 255 still maps to a finite value.
.Lmx_e8m0:
    .long 0x00200000,0x00400000
    .set .Lmx_exp,1
    .rept 254
        .long .Lmx_exp << 23
        .set .Lmx_exp,.Lmx_exp+1
    .endr
