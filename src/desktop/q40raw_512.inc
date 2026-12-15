// Four Q4_0 rows run in separate 128-bit lanes. The first accumulator
// collects the low nibbles (products 0..15), the second the high ones.
// Every 4-term signed dot includes its precomputed -8*sum(input).
.text
.macro q40w_dot w,d,i
    vbroadcasti32x4 zmm2,[r9+64*\i]
    vbroadcasti32x4 zmm3,[r9+64*\i+16]
    vbroadcasti32x4 zmm4,[r9+64*\i+32]
    vbroadcasti32x4 zmm5,[r9+64*\i+48]
    vpandd zmm23,zmm\w,zmm27
    vpsrld zmm\w,zmm\w,4
    vpandd zmm\w,zmm\w,zmm27
    vpdpbusd zmm4,zmm23,zmm2
    vpdpbusd zmm5,zmm\w,zmm3
    vpermps zmm20,zmm\d,zmm22
    vmulps zmm20,zmm20,[rax+4*\i]{1to16}
    vcvtdq2ps zmm4,zmm4
    vcvtdq2ps zmm5,zmm5
    vfmadd231ps zmm0,zmm20,zmm4
    vfmadd231ps zmm1,zmm20,zmm5
.endm
// (positive blocks, four outputs, weights, prepared Q8_0, byte stride)
kernel llmcpu_q40raw_512,-1,0
    lea r11,[r8+2*r10]
    mov eax,ecx
    shl rax,6
    add rax,r9
    vxorps zmm0,zmm0,zmm0
    vxorps zmm1,zmm1,zmm1
    vpbroadcastd zmm27,[rip+.Lq4d_nib]
    vmovdqa64 zmm28,[rip+.Lq40w_scales]
    cmp ecx,4
    jb .Lq40w_tail
    vmovdqa64 zmm21,[rip+.Lq40w_last]
    vmovdqa64 zmm24,[rip+.Lq40w_first]
    vmovdqa64 zmm25,[rip+.Lq40w_pair]
    vmovdqa64 zmm26,[rip+.Lq40w_join]
    vmovdqa64 zmm29,[rip+.Lq40w_scales+64]
    vmovdqa64 zmm30,[rip+.Lq40w_scales+128]
    vmovdqa64 zmm31,[rip+.Lq40w_scales+192]
.p2align 5
.Lq40w_group:
    vmovdqu64 zmm16,[r8]
    vmovdqu64 zmm17,[r8+r10]
    vmovdqu64 zmm18,[r11]
    vmovdqu64 zmm19,[r11+r10]
    // Gather four scales per row. Transpose the 4x4 halfwords so
    // one VCVTPH2PS supplies every scale used in this iteration.
    vmovdqa64 zmm20,zmm25
    vmovdqa64 zmm2,zmm25
    vpermi2w zmm20,zmm16,zmm17
    vpermi2w zmm2,zmm18,zmm19
    vpermt2w zmm20,zmm26,zmm2
    vcvtph2ps zmm22,ymm20
    // Two overlapping 64-byte windows cover exactly four 18-byte
    // blocks. The first extracts payloads at byte offsets 2 and 20,
    // the second at 38 and 56. Interleave the rows, keeping K order.
    vpermt2w zmm16,zmm24,zmm17
    vpermt2w zmm18,zmm24,zmm19
    vmovdqu64 zmm17,[r8+8]
    vmovdqu64 zmm19,[r11+8]
    vpermt2w zmm17,zmm21,[r8+r10+8]
    vpermt2w zmm19,zmm21,[r11+r10+8]
    vshufi32x4 zmm20,zmm16,zmm18,0x88
    vshufi32x4 zmm16,zmm16,zmm18,0xdd
    vshufi32x4 zmm18,zmm17,zmm19,0x88
    vshufi32x4 zmm19,zmm17,zmm19,0xdd
    q40w_dot 20,28,0
    q40w_dot 16,29,1
    q40w_dot 18,30,2
    q40w_dot 19,31,3
    add r8,72
    add r11,72
    add r9,256
    add rax,16
    sub ecx,4
    cmp ecx,4
    jae .Lq40w_group
    test ecx,ecx
    jz .Lq40w_reduce
.Lq40w_tail:
    vmovdqu64 xmm16,[r8+2]
    vinserti32x4 zmm16,zmm16,[r8+r10+2],1
    vinserti32x4 zmm16,zmm16,[r11+2],2
    vinserti32x4 zmm16,zmm16,[r11+r10+2],3
    vpbroadcastw xmm2,[r8]
    vpinsrw xmm2,xmm2,WORD PTR [r8+r10],1
    vpinsrw xmm2,xmm2,WORD PTR [r11],2
    vpinsrw xmm2,xmm2,WORD PTR [r11+r10],3
    vcvtph2ps xmm22,xmm2
    q40w_dot 16,28,0
    add r8,18
    add r11,18
    add r9,64
    add rax,4
    dec ecx
    jne .Lq40w_tail
.Lq40w_reduce:
    // hsum_float_8 combines distance 4, then 2, then neighbors.
    vaddps zmm0,zmm1,zmm0
    vpermilps zmm2,zmm0,0x4e
    vaddps zmm0,zmm0,zmm2
    vpermilps zmm2,zmm0,0xb1
    vaddps zmm0,zmm0,zmm2
    vmovdqa64 zmm2,[rip+.Lq40w_order]
    vpermd zmm0,zmm2,zmm0
    vmovups [rdx],xmm0
end_kernel llmcpu_q40raw_512,0
.purgem q40w_dot

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lq40w_first:
    .irp k,0,9,32,41
        .irp i,1,2,3,4,5,6,7,8
            .short \k+\i
        .endr
    .endr
.Lq40w_last:
    .irp k,14,23,46,55
        .irp i,1,2,3,4,5,6,7,8
            .short \k+\i
        .endr
    .endr
.Lq40w_pair: .short 0,32,9,41,18,50,27,59
    .zero 48
.Lq40w_join: .short 0,1,32,33,2,3,34,35,4,5,36,37,6,7,38,39
    .zero 32
.Lq40w_scales:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .fill 4,4,\i
    .endr
.Lq40w_order: .long 0,4,8,12
    .zero 48
.text
