// Four contiguous streams of Q4_K weights, four Q8_K inputs from
// llmcpu_q4rows_pack4. Every input retains eight product lanes and four
// minimum lanes per row. Blocks and rows are positive, rows divisible by four.
.text
.macro q4q_pair acc,delta,off,i
    // Each dot sums four byte products, bounded by 4*15*128. Signed
    // narrowing is exact before multiplying the adjacent subgroup scales.
    .irp reg,22,23,24,25,26,27,28,29
        vpxord zmm\reg,zmm\reg,zmm\reg
    .endr
    vpdpbusd zmm22,zmm16,[r9+rcx+\off]
    vpdpbusd zmm23,zmm17,[r9+rcx+\off+64]
    vpdpbusd zmm24,zmm18,[r9+rcx+\off+128]
    vpdpbusd zmm25,zmm19,[r9+rcx+\off+192]
    vpdpbusd zmm26,zmm16,[r9+rcx+\off+256]
    vpdpbusd zmm27,zmm17,[r9+rcx+\off+320]
    vpdpbusd zmm28,zmm18,[r9+rcx+\off+384]
    vpdpbusd zmm29,zmm19,[r9+rcx+\off+448]
    vpackssdw zmm22,zmm22,zmm23
    vpackssdw zmm24,zmm24,zmm25
    vpackssdw zmm26,zmm26,zmm27
    vpackssdw zmm28,zmm28,zmm29
    vpmaddwd zmm22,zmm22,zmm20
    vpmaddwd zmm26,zmm26,zmm20
    vpdpwssd zmm22,zmm24,zmm21
    vpdpwssd zmm26,zmm28,zmm21
    vshuff32x4 zmm15,zmm\delta,zmm\delta,\i*0x55
    vpunpcklqdq zmm24,zmm22,zmm26
    vpunpckhqdq zmm25,zmm22,zmm26
    vpaddd zmm24,zmm24,zmm25
    vcvtdq2ps zmm24,zmm24
    vfmadd231ps zmm\acc,zmm15,zmm24
.endm

.macro q4q_row ab,cd,addr,i
    // Unpack all four unsigned code groups once for both input pairs.
    vshufi32x4 zmm20,zmm14,zmm14,\i*0x55
    vpermd zmm17,zmm31,[\addr+16]
    vpermd zmm19,zmm31,[\addr+80]
    vpshufb zmm21,zmm20,[rip+.Lq4r_s1]
    vpshufb zmm20,zmm20,[rip+.Lq4r_s0]
    vpandd zmm16,zmm17,zmm30
    vpandd zmm18,zmm19,zmm30
    vpsrld zmm17,zmm17,4
    vpsrld zmm19,zmm19,4
    vpandd zmm17,zmm17,zmm30
    vpandd zmm19,zmm19,zmm30
    q4q_pair \ab,12,0,\i
    q4q_pair \cd,13,512,\i
.endm

.macro q4q_reduce a,b,c,d,x,y,first,second
    // Add products four lanes apart, then two. Minima start two
    // lanes apart. Sum neighbors before combining the two results.
    vshuff32x4 zmm12,zmm\a,zmm\b,0x44
    vshuff32x4 zmm13,zmm\a,zmm\b,0xee
    vshuff32x4 zmm14,zmm\c,zmm\d,0x44
    vshuff32x4 zmm15,zmm\c,zmm\d,0xee
    vaddps zmm12,zmm13,zmm12
    vaddps zmm14,zmm15,zmm14
    vshuff32x4 zmm16,zmm12,zmm14,0x88
    vshuff32x4 zmm17,zmm12,zmm14,0xdd
    vaddps zmm16,zmm16,zmm17
    vshufps zmm12,zmm\x,zmm\y,0x44
    vshufps zmm13,zmm\x,zmm\y,0xee
    vaddps zmm12,zmm12,zmm13
    vshufps zmm14,zmm16,zmm12,0x88
    vshufps zmm15,zmm16,zmm12,0xdd
    vaddps zmm14,zmm14,zmm15
    vpshufd zmm15,zmm14,0x4e
    vaddps zmm14,zmm14,zmm15
    vpermd zmm\first,zmm18,zmm14
    vextractf128 xmm\second,ymm\first,1
.endm

// (blocks, vectors, weights, panel, rows)
// The four streams start rows/4 rows apart. Their output pitch in
// bytes equals rows. r11 indexes a float within each output stream.
kernel llmcpu_q4quad_split,1,1
    kmovd k1,r10d
    mov ecx,ecx
    shr r10d,2
    imul r10,rcx
    imul r10,r10,144
    imul rcx,rcx,1216
    add r9,rcx
    neg rcx
    kmovq k2,rcx
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    vmovdqa64 zmm31,[rip+.Lq4r_weight]
    xor r11d,r11d
.Lq4q_group:
    .irp reg,0,1,2,3,4,5,6,7,8,9,10,11
        vxorps zmm\reg,zmm\reg,zmm\reg
    .endr
    lea rax,[r8+r10*2]
    kmovq rcx,k2
.p2align 5
.Lq4q_block:
    // One GGUF header per 128-bit lane. The first dword contains
    // the two FP16 factors. The rest encode six-bit scales and minima.
    vmovdqu xmm12,[r8]
    vinserti128 ymm12,ymm12,[r8+r10],1
    vmovdqu xmm13,[rax]
    vinserti128 ymm13,ymm13,[rax+r10],1
    vinserti64x4 zmm12,zmm12,ymm13,1
    vpshufd zmm14,zmm12,0xa5
    vpshufd zmm13,zmm12,0xff
    vpsrlvd zmm14,zmm14,[rip+.Lq4r_ab_shift]
    vpsrlvd zmm13,zmm13,[rip+.Lq4r_c_shift]
    vpandd zmm14,zmm14,[rip+.Lq4r_ab_mask]
    vpternlogd zmm14,zmm13,zmm30,0xf8
    vmovdqa64 zmm15,[rip+.Lq4r_first]
    vpermd zmm12,zmm15,zmm12
    vcvtph2ps ymm12,xmm12
    vmovdqa64 zmm15,[rip+.Ldual_d]
    vmovdqa64 zmm16,[rip+.Lq4f_dm]
    vpermd zmm15,zmm15,zmm12
    vpermd zmm16,zmm16,zmm12
    vbroadcastf32x4 zmm12,[r9+rcx+1152]
    vbroadcastf32x4 zmm13,[r9+rcx+1168]
    vmulps zmm12,zmm12,zmm15
    vmulps zmm13,zmm13,zmm15
    // Each minimum accumulator contains all four rows of one input.
    vpshufb zmm15,zmm14,[rip+.Lq4r_min]
    .irp reg,8,9,10,11
        vbroadcasti32x4 zmm17,[r9+rcx+1024+16*(\reg-8)]
        vpmaddwd zmm17,zmm15,zmm17
        vmulps zmm18,zmm16,[r9+rcx+1088+16*(\reg-8)]{1to16}
        vcvtdq2ps zmm17,zmm17
        vfmadd231ps zmm\reg,zmm18,zmm17
    .endr
    q4q_row 0,4,r8,0
    q4q_row 1,5,r8+r10,1
    q4q_row 2,6,rax,2
    q4q_row 3,7,rax+r10,3
    add r8,144
    add rax,144
    add rcx,1216
    jne .Lq4q_block
    vmovdqa64 zmm18,[rip+.Ldual_ab]
    q4q_reduce 0,1,2,3,8,9,0,1
    q4q_reduce 4,5,6,7,10,11,2,3
    kmovd ecx,k1
    .irp reg,0,1,2,3
        mov rax,[rdx+8+16*\reg]
        add rax,r11
        vmovss [rax],xmm\reg
        vextractps [rax+rcx],xmm\reg,1
        vextractps [rax+rcx*2],xmm\reg,2
        lea rax,[rax+rcx*2]
        vextractps [rax+rcx],xmm\reg,3
    .endr
    add r11d,4
    cmp r11d,ecx
    jne .Lq4q_group
end_kernel llmcpu_q4quad_split,1
.purgem q4q_reduce
.purgem q4q_row
.purgem q4q_pair
