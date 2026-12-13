// System V x86-64. One tile produces 64 floats. k is padded to 8.
// rdi=out, rsi=weights, rdx=biased input, rcx=correction, r8=scales,
// r9=k, xmm0=input scale. No loads outside the tile.
.intel_syntax noprefix
.text
.globl dot_vnni
.type dot_vnni,@function
.p2align 5
dot_vnni:
    vbroadcastss zmm12, xmm0
    // Start with -128 * sum(w) so the unsigned input offset cancels.
    vmovdqu32 zmm0, [rcx]
    vmovdqu32 zmm1, [rcx+64]
    vmovdqu32 zmm2, [rcx+128]
    vmovdqu32 zmm3, [rcx+192]
    vpxord zmm4, zmm4, zmm4
    vpxord zmm5, zmm5, zmm5
    vpxord zmm6, zmm6, zmm6
    vpxord zmm7, zmm7, zmm7
.p2align 5
.Lnext:
    vpbroadcastd zmm8, [rdx]
    vpbroadcastd zmm9, [rdx+4]
    vpdpbusd zmm0, zmm8, [rsi]
    vpdpbusd zmm1, zmm8, [rsi+64]
    vpdpbusd zmm2, zmm8, [rsi+128]
    vpdpbusd zmm3, zmm8, [rsi+192]
    vpdpbusd zmm4, zmm9, [rsi+256]
    vpdpbusd zmm5, zmm9, [rsi+320]
    vpdpbusd zmm6, zmm9, [rsi+384]
    vpdpbusd zmm7, zmm9, [rsi+448]
    add rsi, 512
    add rdx, 8
    sub r9, 8
    jne .Lnext
.macro finish a,b,offset
    vpaddd \a, \a, \b
    vcvtdq2ps \a, \a
    vmulps \b, zmm12, [r8+\offset]
    vmulps \a, \a, \b
    vmovups [rdi+\offset], \a
.endm
    finish zmm0,zmm4,0
    finish zmm1,zmm5,64
    finish zmm2,zmm6,128
    finish zmm3,zmm7,192
    vzeroupper
    ret
.size dot_vnni,.-dot_vnni
.section .note.GNU-stack,"",@progbits

// Q4: 64 rows by 32 columns per block, scales first. Low and high
// nibbles encode adjacent groups of four weights. Here the unsigned
// operand is the weight, so each group starts at -8 * sum(input).
// rdi=out, rsi=blocks, rdx=signed input, rcx=corrections, r8=groups,
// xmm0=input scale.
.text
.globl dot_q4
.type dot_q4,@function
.p2align 5
dot_q4:
    vbroadcastss zmm16, xmm0
    mov eax, 0x0f0f0f0f
    vpbroadcastd zmm15, eax
    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    vxorps zmm2, zmm2, zmm2
    vxorps zmm3, zmm3, zmm3
.Lblock:
    vpbroadcastd zmm4, [rcx]
    vmovdqa32 zmm5, zmm4
    vmovdqa32 zmm6, zmm4
    vmovdqa32 zmm7, zmm4
    add rsi, 128
.macro nibble acc,off
    vmovdqa32 zmm10, [rsi+\off]
    vpsrld zmm11, zmm10, 4
    vpandd zmm10, zmm10, zmm15
    vpandd zmm11, zmm11, zmm15
    vpdpbusd \acc, zmm10, zmm8
    vpdpbusd \acc, zmm11, zmm9
.endm
.rept 4
    vpbroadcastd zmm8, [rdx]
    vpbroadcastd zmm9, [rdx+4]
    nibble zmm4,0
    nibble zmm5,64
    nibble zmm6,128
    nibble zmm7,192
    add rsi,256
    add rdx,8
.endr
.macro combine total,acc,off
    vcvtdq2ps \acc, \acc
    vcvtph2ps zmm13, [rsi-1152+\off]
    vfmadd231ps \total, \acc, zmm13
.endm
    combine zmm0,zmm4,0
    combine zmm1,zmm5,32
    combine zmm2,zmm6,64
    combine zmm3,zmm7,96
    add rcx,4
    dec r8
    jne .Lblock
.macro store_q4 total,off
    vmulps \total, \total, zmm16
    vmovups [rdi+\off], \total
.endm
    store_q4 zmm0,0
    store_q4 zmm1,64
    store_q4 zmm2,128
    store_q4 zmm3,192
    vzeroupper
    ret
.size dot_q4,.-dot_q4

// Four prompt tokens share each weight load. Arguments as for dot_vnni,
// except output is a dense 4 x 64 tile and arg 7 points to four scales.
.globl dot_four
.type dot_four,@function
.p2align 5
dot_four:
    mov r10, [rsp+8]
    lea r11, [rdx+r9*2]
.macro initialize a,b,c,d,off
    vmovdqu32 \a, [rcx+\off]
    vmovdqa32 \b, \a
    vmovdqa32 \c, \a
    vmovdqa32 \d, \a
.endm
    initialize zmm0,zmm4,zmm8,zmm12,0
    initialize zmm1,zmm5,zmm9,zmm13,64
    initialize zmm2,zmm6,zmm10,zmm14,128
    initialize zmm3,zmm7,zmm11,zmm15,192
    mov rax,r9
.macro reuse a,b,c,d,off
    vmovdqa32 zmm20,[rsi+\off]
    vpdpbusd \a,zmm16,zmm20
    vpdpbusd \b,zmm17,zmm20
    vpdpbusd \c,zmm18,zmm20
    vpdpbusd \d,zmm19,zmm20
.endm
.p2align 5
.Lfour:
    vpbroadcastd zmm16,[rdx]
    vpbroadcastd zmm17,[rdx+r9]
    vpbroadcastd zmm18,[r11]
    vpbroadcastd zmm19,[r11+r9]
    reuse zmm0,zmm4,zmm8,zmm12,0
    reuse zmm1,zmm5,zmm9,zmm13,64
    reuse zmm2,zmm6,zmm10,zmm14,128
    reuse zmm3,zmm7,zmm11,zmm15,192
    add rsi,256
    add rdx,4
    add r11,4
    sub rax,4
    jne .Lfour
.macro emit acc,off
    vcvtdq2ps \acc,\acc
    vmulps zmm21,zmm20,[r8+\off]
    vmulps \acc,\acc,zmm21
    vmovups [rdi+\off],\acc
.endm
.macro token a,b,c,d,off
    vbroadcastss zmm20,[r10+\off]
    emit \a,0
    emit \b,64
    emit \c,128
    emit \d,192
    add rdi,256
.endm
    token zmm0,zmm1,zmm2,zmm3,0
    token zmm4,zmm5,zmm6,zmm7,4
    token zmm8,zmm9,zmm10,zmm11,8
    token zmm12,zmm13,zmm14,zmm15,12
    vzeroupper
    ret
.size dot_four,.-dot_four

// Four-token Q4. 16 integer accumulators, 16 running FP32 sums would
// exhaust the ZMM file. Process two tokens together, reusing unpacked bytes.
// rdi=2 x 64 output, rsi=blocks, rdx=pair of inputs, rcx=pair of biases,
// r8=group count, r9=two input scales.
.globl dot_q4_pair
.type dot_q4_pair,@function
.p2align 5
dot_q4_pair:
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm15,eax
    mov r10,r8
    shl r10,5
    lea r11,[rcx+r8*4]
.irp reg,0,1,2,3,4,5,6,7
    vxorps zmm\reg,zmm\reg,zmm\reg
.endr
.Ltwo:
    vpbroadcastd zmm16,[rcx]
    vpbroadcastd zmm20,[r11]
.irp reg,17,18,19
    vmovdqa32 zmm\reg,zmm16
.endr
.irp reg,21,22,23
    vmovdqa32 zmm\reg,zmm20
.endr
    add rsi,128
.macro share4 a,b,off
    vmovdqa32 zmm10,[rsi+\off]
    vpsrld zmm11,zmm10,4
    vpandd zmm10,zmm10,zmm15
    vpandd zmm11,zmm11,zmm15
    vpdpbusd \a,zmm10,zmm8
    vpdpbusd \b,zmm10,zmm12
    vpdpbusd \a,zmm11,zmm9
    vpdpbusd \b,zmm11,zmm13
.endm
.rept 4
    vpbroadcastd zmm8,[rdx]
    vpbroadcastd zmm9,[rdx+4]
    vpbroadcastd zmm12,[rdx+r10]
    vpbroadcastd zmm13,[rdx+r10+4]
    share4 zmm16,zmm20,0
    share4 zmm17,zmm21,64
    share4 zmm18,zmm22,128
    share4 zmm19,zmm23,192
    add rsi,256
    add rdx,8
.endr
.macro pair_sum a,b,c,d,off
    vcvtdq2ps \a,\a
    vcvtdq2ps \b,\b
    vcvtph2ps zmm14,[rsi-1152+\off]
    vfmadd231ps \c,\a,zmm14
    vfmadd231ps \d,\b,zmm14
.endm
    pair_sum zmm16,zmm20,zmm0,zmm4,0
    pair_sum zmm17,zmm21,zmm1,zmm5,32
    pair_sum zmm18,zmm22,zmm2,zmm6,64
    pair_sum zmm19,zmm23,zmm3,zmm7,96
    add rcx,4
    add r11,4
    dec r8
    jne .Ltwo
    vbroadcastss zmm16,[r9]
    store_q4 zmm0,0
    store_q4 zmm1,64
    store_q4 zmm2,128
    store_q4 zmm3,192
    vbroadcastss zmm16,[r9+4]
    store_q4 zmm4,256
    store_q4 zmm5,320
    store_q4 zmm6,384
    store_q4 zmm7,448
    vzeroupper
    ret
.size dot_q4_pair,.-dot_q4_pair

// Exact AVX2 fallback for the same unsigned-input INT8 layout as dot_vnni.
// Split each byte into its low 7 bits and its high bit. The two pair sums
// fit signed 16-bit lanes even at the extremes, so vpmaddubsw never clips.
// Keep the two contributions separate until they are widened to dwords.
.text
.p2align 5
.globl dot_avx2
.type dot_avx2,@function
dot_avx2:
    vbroadcastss ymm15,xmm0
    mov eax,0x00010001
    vmovd xmm14,eax
    vpbroadcastd ymm14,xmm14
    mov eax,0x7f7f7f7f
    vmovd xmm13,eax
    vpbroadcastd ymm13,xmm13
    .irp i,0,1,2,3,4,5,6,7
        vmovdqu ymm\i,[rcx+32*\i]
    .endr
.p2align 5
.Lavx2_row:
    vpbroadcastd ymm8,[rdx]
    vpand ymm9,ymm8,ymm13
    vpandn ymm8,ymm13,ymm8
    .irp i,0,1,2,3,4,5,6,7
        vmovdqu ymm10,[rsi+32*\i]
        vpmaddubsw ymm11,ymm8,ymm10
        vpmaddubsw ymm12,ymm9,ymm10
        vpmaddwd ymm11,ymm11,ymm14
        vpmaddwd ymm12,ymm12,ymm14
        vpaddd ymm11,ymm11,ymm12
        vpaddd ymm\i,ymm\i,ymm11
    .endr
    add rdx,4
    add rsi,256
    sub r9,4
    jne .Lavx2_row
    .irp i,0,1,2,3,4,5,6,7
        vcvtdq2ps ymm\i,ymm\i
        vmulps ymm8,ymm15,[r8+32*\i]
        vmulps ymm\i,ymm\i,ymm8
        vmovups [rdi+32*\i],ymm\i
    .endr
    vzeroupper
    ret
.size dot_avx2,.-dot_avx2
.section .note.GNU-stack,"",@progbits
