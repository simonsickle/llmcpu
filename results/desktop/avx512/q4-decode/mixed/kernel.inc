// A single Q8_K input and neighboring raw Q6_K weight rows. Stream
// the weights in address order and share constants across the strip.
// Keep four FP32 lane vectors until their common horizontal reduction.
.text
.macro q6s_row acc
    mov rcx,r10
    shr rcx,32
    mov r9,rax
    vxorps ymm\acc,ymm\acc,ymm\acc
.p2align 5
.Lq6s_block\@:
    vmovdqu64 zmm6,[r8]
    vmovdqu64 zmm7,[r8+64]
    vbroadcasti64x4 zmm12,[r8+128]
    vbroadcasti64x4 zmm13,[r8+160]
    vpmovsxbw ymm1,[r8+192]
    vpmaddwd ymm4,ymm1,[r9+260]
    vpslld ymm4,ymm4,5

    // Rotate QH dwords left by 4 or 2. The first pair of bits is
    // now at 4..5, the second at 0..1 of the next byte. Wraparound
    // preserves the last pair. Merge before rotating right by four.
    vprolvd zmm12,zmm12,zmm28
    vprolvd zmm13,zmm13,zmm28
    vpandd zmm16,zmm12,zmm30
    vpandd zmm17,zmm12,zmm29
    vpandd zmm18,zmm13,zmm30
    vpandd zmm19,zmm13,zmm29
    vpternlogd zmm16,zmm6,zmm31,0xf8
    vpternlogd zmm17,zmm6,zmm31,0xf4
    vpternlogd zmm18,zmm7,zmm31,0xf8
    vpternlogd zmm19,zmm7,zmm31,0xf4
    vprord zmm17,zmm17,4
    vprord zmm19,zmm19,4
    vpermw zmm20,zmm24,zmm1
    vpermw zmm21,zmm25,zmm1
    vpermw zmm22,zmm26,zmm1
    vpermw zmm23,zmm27,zmm1
    .irp i,16,17,18,19
        vpmaddubsw zmm\i,zmm\i,[r9+4+64*(\i-16)]
    .endr
    vpmaddwd zmm16,zmm16,zmm20
    vpmaddwd zmm17,zmm17,zmm21
    vpdpwssd zmm16,zmm18,zmm22
    vpdpwssd zmm17,zmm19,zmm23
    vpaddd zmm16,zmm16,zmm17
    vextracti64x4 ymm3,zmm16,1
    vpaddd ymm3,ymm3,ymm16
    vpsubd ymm3,ymm3,ymm4
    vcvtdq2ps ymm3,ymm3
    vpbroadcastw xmm2,[r8+208]
    vcvtph2ps xmm2,xmm2
    vmulss xmm2,xmm2,[r9]
    vbroadcastss ymm2,xmm2
    vfmadd231ps ymm\acc,ymm2,ymm3
    add r8,210
    add r9,292
    dec ecx
    jne .Lq6s_block\@
    add r8,r11
.endm

// (blocks, output, first weight row, input, rows divisible by four,
// byte pitch). Store the original K count in the high half of r10.
kernel llmcpu_q6_gemv_512,2
    mov eax,ecx
    shl rax,32
    or r10,rax
    imul eax,ecx,210
    sub r11,rax
    vmovdqa64 zmm28,[rip+.Lleft]
    mov eax,0x30303030
    vpbroadcastd zmm30,eax
    vpsrld zmm29,zmm30,4
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm31,eax
    .irp i,24,25,26,27
        vmovdqa64 zmm\i,[rip+.Lgroups+64*(\i-24)]
    .endr
    mov rax,r9
.Lq6s_rows:
    .irp i,8,9,10,11
        q6s_row \i
    .endr
    reduce_rows 8,9,10,11,0
    add rdx,16
    sub r10,4
    test r10d,r10d
    jne .Lq6s_rows
end_kernel llmcpu_q6_gemv_512
.purgem q6s_row
