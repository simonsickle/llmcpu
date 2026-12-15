// Granite's row-major Q6_K down product. K = 512 (two superblocks)
// is small enough to reserve zmm16..23, ymm24..27 for *all* Q8_K
// activation bytes, sums and scales until the entire strip is done.
// Inputs: ecx = positive row count divisible by four, rdx = out,
// r8 = 420 bytes/row, r9 = two Q8_K blocks. No prefetches or overreads.
.text
.macro retained_half off,h,lo,hi,s0,s1
    vmovdqu64 zmm4,[r8+\off+64*\h]
    vbroadcasti64x4 zmm5,[r8+\off+128+32*\h]
    // Rotate left by four or two within each dword. Both pairs of QH
    // bits move into place together. Bits crossing a byte boundary are
    // rotated back after the upper QL nibbles are merged.
    vprolvd zmm5,zmm5,zmm28
    vpandd zmm6,zmm5,zmm30
    vpandd zmm5,zmm5,zmm29
    vpternlogd zmm6,zmm4,zmm31,0xf8
    vpternlogd zmm5,zmm4,zmm31,0xf4
    vprord zmm5,zmm5,4
    vpmaddubsw zmm6,zmm6,zmm\lo
    vpmaddubsw zmm5,zmm5,zmm\hi
    vpermw zmm4,zmm\s0,zmm15
    vpermw zmm7,zmm\s1,zmm15
    .if \h
        vpdpwssd zmm12,zmm6,zmm4
        vpdpwssd zmm13,zmm5,zmm7
    .else
        vpmaddwd zmm12,zmm6,zmm4
        vpmaddwd zmm13,zmm5,zmm7
    .endif
.endm

.macro retained_block off,acc,a,b,c,d,sums,scale
    vpmovsxbw ymm15,[r8+\off+192]
    vpmaddwd ymm14,ymm15,ymm\sums
    vpslld ymm14,ymm14,5
    retained_half \off,0,\a,\b,0,1
    retained_half \off,1,\c,\d,2,3
    vpbroadcastw xmm4,[r8+\off+208]
    vcvtph2ps xmm4,xmm4
    vbroadcastss ymm4,xmm4
    vmulps ymm4,ymm4,ymm\scale
    vpaddd zmm12,zmm12,zmm13
    vextracti64x4 ymm13,zmm12,1
    vpaddd ymm13,ymm13,ymm12
    vpsubd ymm13,ymm13,ymm14
    vcvtdq2ps ymm13,ymm13
    vfmadd231ps ymm\acc,ymm4,ymm13
.endm

kernel llmcpu_q6_fixed512,0
    .irp i,0,1,2,3
        vmovdqa64 zmm\i,[rip+.Lgroups+64*\i]
    .endr
    vmovdqa64 zmm28,[rip+.Lleft]
    mov eax,0x30303030
    vpbroadcastd zmm30,eax
    vpsrld zmm29,zmm30,4
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm31,eax
    .irp i,16,17,18,19
        vmovdqu64 zmm\i,[r9+4+64*(\i-16)]
    .endr
    .irp i,20,21,22,23
        vmovdqu64 zmm\i,[r9+292+4+64*(\i-20)]
    .endr
    vmovdqu64 ymm24,[r9+260]
    vmovdqu64 ymm25,[r9+292+260]
    vbroadcastss ymm26,[r9]
    vbroadcastss ymm27,[r9+292]
.p2align 5
.Lretained_rows:
    .irp i,8,9,10,11
        vxorps ymm\i,ymm\i,ymm\i
        retained_block 0,\i,16,17,18,19,24,26
        retained_block 210,\i,20,21,22,23,25,27
        add r8,420
    .endr
    reduce_rows 8,9,10,11,0
    add rdx,16
    sub ecx,4
    jne .Lretained_rows
end_kernel llmcpu_q6_fixed512
