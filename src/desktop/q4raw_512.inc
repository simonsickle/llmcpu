// Row-major GGUF Q4_K and Q5_K x Q8_K. The single-dot and prepared-input
// kernels share their integer lanes and both x86 FP32 reductions.
.text

// (positive block count, 288 bytes per block, original Q8_K input)
// Pair low-nibble groups and high-nibble groups across neighboring
// quant chunks. Keep the codes in a contiguous 256-byte stream,
// followed by 32 bytes per block of FP32 scales and signed sums.
kernel llmcpu_q4raw_prep_512,0,0
    mov eax,ecx
    shl rax,8
    add rax,rdx
.p2align 5
.LQ4R_prep:
    .irp i,0,128
        vmovdqu64 zmm0,[r8+4+\i]
        vmovdqu64 zmm1,[r8+68+\i]
        vshufi64x2 zmm2,zmm0,zmm1,0x44
        vshufi64x2 zmm3,zmm0,zmm1,0xee
        vmovdqu64 [rdx+\i],zmm2
        vmovdqu64 [rdx+64+\i],zmm3
    .endr
    vbroadcastss xmm4,[r8]
    vxorps xmm4,xmm4,[rip+.LQ4R_neg]
    vmovdqu xmm5,[r8+260]
    vphaddw xmm5,xmm5,[r8+276]
    vmovups [rax],xmm4
    vmovdqu [rax+16],xmm5
    add rdx,256
    add r8,292
    add rax,32
    dec ecx
    jne .LQ4R_prep
end_kernel llmcpu_q4raw_prep_512,0

// The extra 32-byte Q5_K plane has one bit per 32-value group.
// Rotate each dword so bit 4 in each byte selects either group 0
// or group 2. The other pairs follow by rotating 1, 4 or 5 more.
// Direct dots keep half-vectors together. Row panels interleave
// their dwords to match the Q8_K input and the packed scale order.
.macro q5_codes panel,hi,tmp,nib,mask
    vbroadcasti64x4 zmm\hi,[r8+16]
    .if \panel
        vpermd zmm17,zmm31,[r8+48]
        vpermd zmm19,zmm31,[r8+112]
        vpermd zmm\hi,zmm31,zmm\hi
        vprolvd zmm\hi,zmm\hi,[rip+.Lq5r_rot]
    .else
        vmovdqu64 zmm17,[r8+48]
        vmovdqu64 zmm19,[r8+112]
        vprolvd zmm\hi,zmm\hi,[rip+.Lleft]
    .endif
    vpandd zmm16,zmm\hi,zmm\mask
    vprord zmm18,zmm\hi,4
    vpternlogd zmm16,zmm17,zmm\nib,0xf8
    vpandd zmm18,zmm18,zmm\mask
    vpternlogd zmm18,zmm19,zmm\nib,0xf8
    vpsrld zmm17,zmm17,4
    vpsrld zmm19,zmm19,4
    vprord zmm\tmp,zmm\hi,1
    vprord zmm\hi,zmm\hi,5
    vpandd zmm\tmp,zmm\tmp,zmm\mask
    vpandd zmm\hi,zmm\hi,zmm\mask
    vpternlogd zmm17,zmm\nib,zmm\tmp,0xea
    vpternlogd zmm19,zmm\nib,zmm\hi,0xea
.endm

// (positive block count, scalar output, raw weight row, input)
.macro q4raw_row name,prepared,q5=0,fused=1
kernel \name,0,0
    vxorps ymm0,ymm0,ymm0
    vxorps xmm1,xmm1,xmm1
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm26,eax
    .if \q5
        mov eax,0x10101010
        vpbroadcastd zmm27,eax
    .endif
    vmovdqa64 zmm28,[rip+.LQ4R_groups]
    vmovdqa64 zmm29,[rip+.LQ4R_groups+64]
    vmovdqa64 zmm30,[rip+.LQ4R_groups+128]
    vmovdqa64 zmm31,[rip+.LQ4R_groups+192]
    .if \prepared
        mov eax,ecx
        shl rax,8
        add rax,r9
    .endif
.p2align 5
.LQ4R_block\@:
    // [d | dmin, s0..3, m0..3, packed] -> [s0..7, m0..7]. The
    // packed bytes supply low nibbles for s4..7 and m4..7. Bits
    // 6 and 7 of each preceding field supply their upper two bits.
    vmovdqu xmm2,[r8]
    vpshufd xmm4,xmm2,0xa5
    vpshufd xmm3,xmm2,0xff
    vpsrlvd xmm4,xmm4,[rip+.LQ4R_top]
    vpsrlvd xmm3,xmm3,[rip+.LQ4R_low]
    vpand xmm4,xmm4,[rip+.LQ4R_mask]
    vpternlogd xmm4,xmm3,xmm26,0xf8
    // Two 64-byte loads contain all eight groups in this order
    // after nibble extraction: 0,2 | 1,3 | 4,6 | 5,7.
    .if \q5
        q5_codes 0,20,21,26,27
    .else
        vmovdqu64 zmm17,[r8+16]
        vmovdqu64 zmm19,[r8+80]
        vpandd zmm16,zmm17,zmm26
        vpandd zmm18,zmm19,zmm26
        vpsrld zmm17,zmm17,4
        vpsrld zmm19,zmm19,4
        vpandd zmm17,zmm17,zmm26
        vpandd zmm19,zmm19,zmm26
    .endif
    .if \prepared
        .irp i,16,17,18,19
            vpmaddubsw zmm\i,zmm\i,[r9+64*(\i-16)]
        .endr
    .else
        .irp i,16,17,18,19
            vmovdqu8 ymm20,[r9+4+128*((\i-16)/2)+32*(\i%2)]
            vinserti64x4 zmm20,zmm20,[r9+68+128*((\i-16)/2)+32*(\i%2)],1
            vpmaddubsw zmm\i,zmm\i,zmm20
        .endr
    .endif
    vshufi32x4 zmm4,zmm4,zmm4,0
    vpshufb zmm20,zmm4,zmm28
    vpshufb zmm21,zmm4,zmm29
    vpshufb zmm22,zmm4,zmm30
    vpshufb zmm23,zmm4,zmm31
    // The signed pair sum is bounded by 2*31*128. A scaled lane
    // across all eight groups is bounded by 8*4*31*128*63.
    vpmaddwd zmm16,zmm16,zmm20
    vpmaddwd zmm18,zmm18,zmm22
    vpdpwssd zmm16,zmm17,zmm21
    vpdpwssd zmm18,zmm19,zmm23
    vpaddd zmm16,zmm16,zmm18
    vextracti64x4 ymm3,zmm16,1
    vpaddd ymm16,ymm16,ymm3
    vcvtdq2ps ymm16,ymm16
    // Keep product and minimum FMAs independent until both have
    // been horizontally reduced. Negate Q8.d before scaling dmin.
    vmovd xmm24,[r8]
    vcvtph2ps xmm24,xmm24
    .if \prepared
        vmulps xmm24,xmm24,[rax]
    .else
        vbroadcastss xmm5,[r9]
        vxorps xmm5,xmm5,[rip+.LQ4R_neg]
        vmulps xmm24,xmm5,xmm24
    .endif
    vshufps xmm5,xmm24,xmm24,0x55
    vbroadcastss ymm24,xmm24
    vfmadd231ps ymm0,ymm24,ymm16
    vpshufb xmm3,xmm4,[rip+.LQ4R_mins]
    .if \prepared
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
    jne .LQ4R_block\@
    q45_store \q5
end_kernel \name,0
.endm
q4raw_row llmcpu_q4raw_512,0
q4raw_row llmcpu_q4raw_prepared_512,1
q4raw_row llmcpu_q5raw_512_split,0,1,0
q4raw_row llmcpu_q5raw_512_fma,0,1,1
q4raw_row llmcpu_q5raw_prepared_512_split,1,1,0
q4raw_row llmcpu_q5raw_prepared_512_fma,1,1,1
.purgem q4raw_row

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.LQ4R_groups:
    .irp i,0,2,1,3,4,6,5,7
        .fill 16,2,0x8000+\i
    .endr
.LQ4R_top:
    .long 0,2,0,2
.LQ4R_low:
    .long 32,0,32,4
.LQ4R_mask:
    .long 0x3f3f3f3f,0x30303030,0x3f3f3f3f,0x30303030
.LQ4R_neg:
    .long 0,0x80000000,0,0
.LQ4R_mins:
    .byte 8,255,9,255,10,255,11,255,12,255,13,255,14,255,15,255
