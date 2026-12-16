// Four rows share one activation and one decoded vector of GGUF
// headers. Four independent FP32 product and minimum reductions retain
// the exact order of the original x86 dot. The caller passes contiguous
// Q4_K weights and a positive row count divisible by four.
.text
.macro q4f_row out,addr,j
    // The j-th 128-bit header lane supplies all eight unsigned scales.
    vshufi32x4 zmm3,zmm4,zmm4,\j*0x55
    vmovdqu64 zmm15,[\addr+16]
    vmovdqu64 zmm17,[\addr+80]
    vpandd zmm14,zmm15,zmm24
    vpandd zmm16,zmm17,zmm24
    vpsrld zmm15,zmm15,4
    vpsrld zmm17,zmm17,4
    vpandd zmm15,zmm15,zmm24
    vpandd zmm17,zmm17,zmm24
    // Each signed pair is bounded in magnitude by 2*15*128.
    vpmaddubsw zmm14,zmm14,zmm8
    vpmaddubsw zmm15,zmm15,zmm9
    vpmaddubsw zmm16,zmm16,zmm10
    vpmaddubsw zmm17,zmm17,zmm11
    vpshufb zmm18,zmm3,zmm25
    vpshufb zmm19,zmm3,zmm27
    vpmaddwd zmm14,zmm14,zmm18
    vpmaddwd zmm16,zmm16,zmm19
    vpshufb zmm18,zmm3,zmm26
    vpshufb zmm19,zmm3,zmm28
    vpdpwssd zmm14,zmm15,zmm18
    vpdpwssd zmm16,zmm17,zmm19
    vpaddd zmm\out,zmm14,zmm16
.endm

.macro q4f_pair acc,scale
    // Combine the two integer halves of each row before converting.
    vshufi64x2 zmm3,zmm12,zmm13,0x44
    vshufi64x2 zmm5,zmm12,zmm13,0xee
    vpaddd zmm3,zmm3,zmm5
    vcvtdq2ps zmm3,zmm3
    vfmadd231ps zmm\acc,zmm\scale,zmm3
.endm

// (blocks, scores, weights, prepared activation, rows, row bytes)
// Advance four streams separated by one quarter of the strip.
kernel llmcpu_q4raw4_512,2,1
    kmovd k1,r10d
    kmovd k2,r10d
    shr r10d,2
    imul r11,r10
    // A single negative offset indexes the two input streams at
    // scales 8 and 1, starting at their respective first records.
    shl ecx,5
    lea r9,[r9+rcx*8]
    lea rax,[r9+rcx]
    mov ecx,0x0f0f0f0f
    vpbroadcastd zmm24,ecx
    vmovdqa64 zmm20,[rip+.Lq4f_d01]
    vmovdqa64 zmm21,[rip+.Lq4f_d23]
    vmovdqa64 zmm22,[rip+.Lq4f_dm]
    vmovdqa64 zmm23,[rip+.Lq4r_first]
    vmovdqa64 zmm25,[rip+.LQ4R_groups]
    vmovdqa64 zmm26,[rip+.LQ4R_groups+64]
    vmovdqa64 zmm27,[rip+.LQ4R_groups+128]
    vmovdqa64 zmm28,[rip+.LQ4R_groups+192]
    vmovdqa64 zmm29,[rip+.Lq4r_ab_shift]
    vmovdqa64 zmm30,[rip+.Lq4r_c_shift]
    vmovdqa64 zmm31,[rip+.Lq4r_ab_mask]
.Lq4f_group:
    vxorps zmm0,zmm0,zmm0
    vxorps zmm1,zmm1,zmm1
    vxorps zmm2,zmm2,zmm2
    mov rcx,r9
    sub rcx,rax
    lea r10,[r8+r11*2]
.p2align 5
.Lq4f_k:
    vmovdqu xmm3,[r8]
    vinserti128 ymm3,ymm3,[r8+r11],1
    vmovdqu xmm4,[r10]
    vinserti128 ymm4,ymm4,[r10+r11],1
    vinserti64x4 zmm3,zmm3,ymm4,1
    vpshufd zmm4,zmm3,0xa5
    vpshufd zmm5,zmm3,0xff
    vpsrlvd zmm4,zmm4,zmm29
    vpsrlvd zmm5,zmm5,zmm30
    vpandd zmm4,zmm4,zmm31
    vpternlogd zmm4,zmm5,zmm24,0xf8
    // Eight FP16 factors in [d0,m0,d1,m1,d2,m2,d3,m3] order.
    // The existing input record holds d,-d at its start, before its bsums.
    vpermd zmm3,zmm23,zmm3
    vcvtph2ps ymm3,xmm3
    vpbroadcastq ymm5,[rax+rcx]
    vmulps ymm3,ymm3,ymm5
    vpermd zmm6,zmm20,zmm3
    vpermd zmm7,zmm21,zmm3
    vpermd zmm3,zmm22,zmm3
    vbroadcasti32x4 zmm8,[rax+rcx+16]
    vpshufb zmm5,zmm4,[rip+.Lq4r_min]
    vpmaddwd zmm5,zmm5,zmm8
    vcvtdq2ps zmm5,zmm5
    vfmadd231ps zmm2,zmm3,zmm5
    // All four rows share the same four 64-byte activation vectors.
    vmovdqu64 zmm8,[r9+rcx*8]
    vmovdqu64 zmm9,[r9+rcx*8+64]
    vmovdqu64 zmm10,[r9+rcx*8+128]
    vmovdqu64 zmm11,[r9+rcx*8+192]
    q4f_row 12,r8,0
    q4f_row 13,r8+r11,1
    q4f_pair 0,6
    q4f_row 12,r10,2
    q4f_row 13,r10+r11,3
    q4f_pair 1,7
    add r8,144
    add r10,144
    add rcx,32
    jne .Lq4f_k
    // Apply +4 to each main sum, then +2 and +1 independently for
    // all four products and all four minima in their original order.
    vshuff32x4 zmm3,zmm0,zmm1,0x88
    vshuff32x4 zmm4,zmm0,zmm1,0xdd
    vaddps zmm0,zmm4,zmm3
    vshufps zmm3,zmm2,zmm0,0x4e
    vshufps zmm4,zmm2,zmm0,0xe4
    vaddps zmm3,zmm3,zmm4
    vshufps zmm4,zmm3,zmm3,0xb1
    vaddps zmm3,zmm3,zmm4
    vshufps zmm4,zmm3,zmm3,0x4e
    vaddps zmm3,zmm3,zmm4
    vpermd zmm0,zmm23,zmm3
    kmovd ecx,k2
    vmovss [rdx],xmm0
    vextractps [rdx+rcx],xmm0,1
    vextractps [rdx+rcx*2],xmm0,2
    lea r10,[rcx+rcx*2]
    vextractps [rdx+r10],xmm0,3
    add rdx,4
    kmovd r10d,k1
    sub r10d,4
    kmovd k1,r10d
    jne .Lq4f_group
end_kernel llmcpu_q4raw4_512,1
.purgem q4f_pair
.purgem q4f_row
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lq4f_d01:
    .fill 8,4,0
    .fill 8,4,2
.Lq4f_d23:
    .fill 8,4,4
    .fill 8,4,6
.Lq4f_dm:
    .irp i,1,3,5,7
        .fill 4,4,\i
    .endr
