// Four contiguous Q5_K row streams with the shared Q8_K panel from
// llmcpu_q4raw_prep_512. Positive blocks and a positive multiple of
// four rows. The byte stride must equal 176 times the block count.
.text
.macro q5f_row out,addr,j
    // Move bits 0 and 2 of each high byte to bit 4 in the two
    // halves. Rotating that result selects (1,3), (4,6) and (5,7).
    vbroadcasti64x4 zmm18,[\addr+16]
    vmovdqu64 zmm15,[\addr+48]
    vmovdqu64 zmm17,[\addr+112]
    vprolvd zmm18,zmm18,zmm30
    vpandd zmm14,zmm18,zmm29
    vprord zmm16,zmm18,4
    vpternlogd zmm14,zmm15,zmm24,0xf8
    vpandd zmm16,zmm16,zmm29
    vpternlogd zmm16,zmm17,zmm24,0xf8
    vpsrld zmm15,zmm15,4
    vpsrld zmm17,zmm17,4
    vprord zmm19,zmm18,1
    vprord zmm18,zmm18,5
    vpandd zmm19,zmm19,zmm29
    vpandd zmm18,zmm18,zmm29
    vpternlogd zmm15,zmm24,zmm19,0xea
    vpternlogd zmm17,zmm24,zmm18,0xea

    // Four products fit in a signed word (4*31*128 = 15872).
    // Interleave the low words of matching dots before scaling:
    // groups 0,1 then 2,3 in one vector and 4,5 then 6,7 in the other.
    .irp i,18,19,5,3
        vpxord zmm\i,zmm\i,zmm\i
    .endr
    vpdpbusd zmm18,zmm14,zmm8
    vpdpbusd zmm19,zmm15,zmm9
    vpdpbusd zmm5,zmm16,zmm10
    vpdpbusd zmm3,zmm17,zmm11
    vshufi32x4 zmm14,zmm4,zmm4,\j*0x55
    vpermt2w zmm18,zmm28,zmm19
    vpermt2w zmm5,zmm28,zmm3
    vpshufb zmm15,zmm14,zmm25
    vpshufb zmm17,zmm14,zmm27
    vpmaddwd zmm\out,zmm18,zmm15
    vpdpwssd zmm\out,zmm5,zmm17
.endm

.macro q5f_pair acc,scale
    // Combine the two integer halves of each row before converting.
    vshufi64x2 zmm3,zmm12,zmm13,0x44
    vshufi64x2 zmm5,zmm12,zmm13,0xee
    vpaddd zmm3,zmm3,zmm5
    vcvtdq2ps zmm3,zmm3
    vfmadd231ps zmm\acc,zmm\scale,zmm3
.endm

// (blocks, scores, weights, prepared activation, rows, row bytes)
// Advance four streams separated by one quarter of the strip.
.macro q5f_strip name,fused
kernel \name,2,1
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
    vmovdqa64 zmm25,[rip+.Lq5f_sc01]
    vmovdqa64 zmm27,[rip+.Lq5f_sc45]
    vmovdqa64 zmm28,[rip+.Lq5f_pick]
    mov ecx,0x10101010
    vpbroadcastd zmm29,ecx
    vmovdqa64 zmm30,[rip+.Lleft]
    vmovdqa64 zmm31,[rip+.Lq4r_ab_mask]
.Lq5f_group\@:
    vxorps zmm0,zmm0,zmm0
    vxorps zmm1,zmm1,zmm1
    vxorps zmm2,zmm2,zmm2
    mov rcx,r9
    sub rcx,rax
    lea r10,[r8+r11*2]
.p2align 5
.Lq5f_k\@:
    vmovdqu xmm3,[r8]
    vinserti128 ymm3,ymm3,[r8+r11],1
    vmovdqu xmm4,[r10]
    vinserti128 ymm4,ymm4,[r10+r11],1
    vinserti64x4 zmm3,zmm3,ymm4,1
    vpshufd zmm4,zmm3,0xa5
    vpshufd zmm5,zmm3,0xff
    vpsrlvd zmm4,zmm4,[rip+.Lq4r_ab_shift]
    vpsrlvd zmm5,zmm5,[rip+.Lq4r_c_shift]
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
    // One minimum per Q5_K row. Sum each 128-bit lane as signed
    // integers, then update all four copies with the probed rounding.
    vpshufd zmm8,zmm5,0x4e
    vpaddd zmm5,zmm5,zmm8
    vpshufd zmm8,zmm5,0xb1
    vpaddd zmm5,zmm5,zmm8
    vcvtdq2ps zmm5,zmm5
    .if \fused
        vfmadd231ps zmm2,zmm3,zmm5
    .else
        vmulps zmm5,zmm3,zmm5
        vaddps zmm2,zmm2,zmm5
    .endif
    // All four rows share the same four 64-byte activation vectors.
    vmovdqu64 zmm8,[r9+rcx*8]
    vmovdqu64 zmm9,[r9+rcx*8+64]
    vmovdqu64 zmm10,[r9+rcx*8+128]
    vmovdqu64 zmm11,[r9+rcx*8+192]
    q5f_row 12,r8,0
    q5f_row 13,r8+r11,1
    q5f_pair 0,6
    q5f_row 12,r10,2
    q5f_row 13,r10+r11,3
    q5f_pair 1,7
    add r8,176
    add r10,176
    add rcx,32
    jne .Lq5f_k\@
    // hsum_float_8 order: high+low, then +2, +1, and minimum last.
    vshuff32x4 zmm3,zmm0,zmm1,0x88
    vshuff32x4 zmm4,zmm0,zmm1,0xdd
    vaddps zmm0,zmm4,zmm3
    vpshufd zmm4,zmm0,0x4e
    vaddps zmm0,zmm0,zmm4
    vpshufd zmm4,zmm0,0xb1
    vaddps zmm0,zmm0,zmm4
    vaddps zmm0,zmm0,zmm2
    vpermd zmm0,zmm23,zmm0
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
    jne .Lq5f_group\@
end_kernel \name,1
.endm
q5f_strip llmcpu_q5raw4_512_split,0
q5f_strip llmcpu_q5raw4_512_fma,1
.purgem q5f_strip
.purgem q5f_pair
.purgem q5f_row

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lq5f_sc01:
    .irp i,0,2
        .rept 8
            .word 0x8000+\i,0x8001+\i
        .endr
    .endr
.Lq5f_sc45:
    .irp i,4,6
        .rept 8
            .word 0x8000+\i,0x8001+\i
        .endr
    .endr
.Lq5f_pick:
    .irp i,0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        .word \i,\i+32
    .endr
