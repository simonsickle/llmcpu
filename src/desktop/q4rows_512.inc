// Ordinary GGUF Q4_K and Q5_K blocks keep eight FP32 product
// chains per token. Q4_K has four minimum chains. Q5_K has one
// scalar minimum per token, replicated within each 128-bit lane.
.text

// A panel groups one Q8_K block per token. Store the 256 codes in four
// ZMM vectors interleaving corresponding dwords of groups (0,2), (1,3),
// (4,6), (5,7). Append eight 32-element sums per token, negative scales
// repeated four times and positive scales repeated twice.
.macro q4r_prepare name,n
kernel \name,0,0
    .set .Lq4r_groups\@,(\n+3)/4
    .set .Lq4r_meta\@,256*\n
    vmovdqa64 zmm16,[rip+.Lq4r_x02]
    vmovdqa64 zmm17,[rip+.Lq4r_x13]
    vmovd xmm18,ecx
    vmovq xmm19,rdx
    mov eax,0x80000000
    vpbroadcastd xmm20,eax
    vpxord zmm21,zmm21,zmm21
    xor r10d,r10d
.Lq4r_token\@:
    mov r9,[r8+r10]
    mov r11,r10
    shl r11,4
    mov rax,r10
    shr rax,1
    vmovd ecx,xmm18
    vmovq rdx,xmm19
.p2align 5
.Lq4r_pack\@:
    .irp off,0,128
        vmovdqu64 zmm0,[r9+4+\off]
        vmovdqu64 zmm1,[r9+68+\off]
        vmovdqa64 zmm2,zmm0
        vpermt2d zmm0,zmm16,zmm1
        vpermt2d zmm2,zmm17,zmm1
        vmovdqu64 [rdx+r11+\off],zmm0
        vmovdqu64 [rdx+r11+64+\off],zmm2
    .endr
    .if \n%4
        // Initialize every padded entry before a full-width read.
        test r10d,r10d
        jne .Lq4r_pad_done\@
        vmovdqu64 [rdx+.Lq4r_meta\@+64*(.Lq4r_groups\@-1)],zmm21
        vmovdqu64 [rdx+.Lq4r_meta\@+64*(2*.Lq4r_groups\@-1)],zmm21
        .if \n%2
            vmovq [rdx+.Lq4r_meta\@+128*.Lq4r_groups\@+8*\n],xmm21
        .endif
.Lq4r_pad_done\@:
    .endif
    vmovdqu xmm0,[r9+260]
    vphaddw xmm0,xmm0,[r9+276]
    vbroadcastss xmm1,[r9]
    vxorps xmm2,xmm1,xmm20
    vmovdqu [rdx+r10+.Lq4r_meta\@],xmm0
    vmovups [rdx+r10+.Lq4r_meta\@+64*.Lq4r_groups\@],xmm2
    vmovq [rdx+rax+.Lq4r_meta\@+128*.Lq4r_groups\@],xmm1
    add r9,292
    add rdx,.Lq4r_meta\@+192*.Lq4r_groups\@
    dec ecx
    jne .Lq4r_pack\@
    add r10d,16
    cmp r10d,16*\n
    jne .Lq4r_token\@
end_kernel \name,0
.endm

// Header dwords D,A,B,C. Low six bits of A,B are the first four
// scales and minima. Their top two bits complete the nibbles of C.
.macro q4r_header
    vbroadcasti32x4 zmm16,[r8]
    vpshufd zmm17,zmm16,0xa5
    vpshufd zmm18,zmm16,0xff
    vpsrlvd zmm17,zmm17,[rip+.Lq4r_ab_shift]
    vpsrlvd zmm18,zmm18,[rip+.Lq4r_c_shift]
    vpandd zmm17,zmm17,[rip+.Lq4r_ab_mask]
    vpternlogd zmm17,zmm18,zmm30,0xf8
    vpshufb zmm20,zmm17,[rip+.Lq4r_s0]
    vpshufb zmm21,zmm17,[rip+.Lq4r_s1]
    vpshufb zmm22,zmm17,[rip+.Lq4r_min]
    vpbroadcastd ymm24,[r8]
    vcvtph2ps zmm24,ymm24
    vmovsldup zmm23,zmm24
    vmovshdup zmm24,zmm24
.endm
.macro q4r_minimum n,i,acc,q5,fused
    vpmaddwd zmm25,zmm22,[r9+256*\n+64*\i]
    vmulps zmm26,zmm24,[r9+256*\n+64*((\n+3)/4+\i)]
    .if \q5
        vpshufd zmm27,zmm25,0x4e
        vpaddd zmm25,zmm25,zmm27
        vpshufd zmm27,zmm25,0xb1
        vpaddd zmm25,zmm25,zmm27
    .endif
    vcvtdq2ps zmm25,zmm25
    .if \fused
        vfmadd231ps zmm\acc,zmm26,zmm25
    .else
        vmulps zmm25,zmm26,zmm25
        vaddps zmm\acc,zmm\acc,zmm25
    .endif
.endm

// A dot sums four products in [-15872,15748], so VPACKSSDW is exact
// including -128 activations. Each packed 128-bit lane has scale order
// 0,2,0,2,1,3,1,3 for the first half and 4,6,4,6,5,7,5,7 for the next.
.macro q4r_dot i,out
    vpxord zmm24,zmm24,zmm24
    vpxord zmm25,zmm25,zmm25
    vpxord zmm26,zmm26,zmm26
    vpxord zmm27,zmm27,zmm27
    vpdpbusd zmm24,zmm16,[r9+256*\i]
    vpdpbusd zmm25,zmm17,[r9+256*\i+64]
    vpdpbusd zmm26,zmm18,[r9+256*\i+128]
    vpdpbusd zmm27,zmm19,[r9+256*\i+192]
    vpackssdw zmm24,zmm24,zmm25
    vpackssdw zmm26,zmm26,zmm27
    vpmaddwd zmm\out,zmm24,zmm20
    vpdpwssd zmm\out,zmm26,zmm21
.endm

// Adjacent qwords contain the even and odd subgroup totals. Sum them
// in int32, retaining the AVX2 lanes [A0,A1,B0,B1,A2,A3,B2,B3,...].
.macro q4r_pair n,i,acc
    q4r_dot \i,28
    .if \n>\i+1
        q4r_dot (\i+1),29
        vpunpcklqdq zmm24,zmm28,zmm29
        vpunpckhqdq zmm25,zmm28,zmm29
        vpaddd zmm24,zmm24,zmm25
    .else
        vpshufd zmm24,zmm28,0x4e
        vpaddd zmm24,zmm24,zmm28
    .endif
    vbroadcastf32x4 zmm25,[r9+256*\n+128*((\n+3)/4)+8*\i]
    vcvtdq2ps zmm24,zmm24
    vmulps zmm25,zmm25,zmm23
    vfmadd231ps zmm\acc,zmm25,zmm24
.endm

// hsum_float_8 combines lanes 4 apart, then 2 apart, then neighbors.
// The four minimum lanes combine 2 apart and then 1 apart.
.macro q4r_reduce a,b,m,off,q5
    .irp v,\a,\b
        vextractf64x4 ymm16,zmm\v,1
        vaddps ymm\v,ymm16,ymm\v
        vextractf32x4 xmm16,ymm\v,1
        vaddps xmm\v,xmm\v,xmm16
    .endr
    vhaddps xmm\a,xmm\a,xmm\b
    .if \q5
        vpermd zmm\m,zmm17,zmm\m
    .else
        vshufps zmm16,zmm\m,zmm\m,0x4e
        vaddps zmm\m,zmm\m,zmm16
        vpermpd zmm\m,zmm17,zmm\m
        vextractf128 xmm\b,ymm\m,1
        vhaddps xmm\m,xmm\m,xmm\b
    .endif
    vaddps xmm\a,xmm\a,xmm\m
    vmovups [rdx+\off],xmm\a
.endm

.macro q4r_row name,n,q5=0,fused=1
kernel \name,0,0
    .irp v,0,1,4
        vxorps zmm\v,zmm\v,zmm\v
    .endr
    .if \n>4
        .irp v,2,3,5
            vxorps zmm\v,zmm\v,zmm\v
        .endr
    .endif
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    vmovdqa64 zmm31,[rip+.Lq4r_weight]
.p2align 5
.Lq4r_block\@:
    q4r_header
    .if \q5
        vpbroadcastd zmm29,[rip+.Lq5d_high]
        q5_codes 1,25,26,30,29
    .else
        vpermd zmm17,zmm31,[r8+16]
        vpermd zmm19,zmm31,[r8+80]
        vpandd zmm16,zmm30,zmm17
        vpandd zmm18,zmm30,zmm19
        vpsrlw zmm17,zmm17,4
        vpsrlw zmm19,zmm19,4
        vpandd zmm17,zmm17,zmm30
        vpandd zmm19,zmm19,zmm30
    .endif
    q4r_minimum \n,0,4,\q5,\fused
    .if \n>4
        q4r_minimum \n,1,5,\q5,\fused
    .endif
    q4r_pair \n,0,0
    .if \n>2
        q4r_pair \n,2,1
    .endif
    .if \n>4
        q4r_pair \n,4,2
    .endif
    .if \n>6
        q4r_pair \n,6,3
    .endif
    add r8,144+32*\q5
    add r9,256*\n+192*((\n+3)/4)
    dec ecx
    jne .Lq4r_block\@
    .if \q5
        vmovdqa64 zmm17,[rip+.Lq4r_first]
    .else
        vmovdqa64 zmm17,[rip+.Lq4r_min_order]
    .endif
    q4r_reduce 0,1,4,0,\q5
    .if \n>4
        q4r_reduce 2,3,5,16,\q5
    .endif
end_kernel \name,0
.endm

.irp n,2,3,4,5,6,7,8
    q4r_prepare llmcpu_q4rows_pack\n,\n
    q4r_row llmcpu_q4rows_\n,\n
    q4r_row llmcpu_q5rows_split_\n,\n,1,0
    q4r_row llmcpu_q5rows_fma_\n,\n,1,1
.endr
.purgem q4r_prepare
.purgem q4r_header
.purgem q4r_minimum
.purgem q4r_dot
.purgem q4r_pair
.purgem q4r_reduce
.purgem q4r_row
.purgem q5_codes

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lq4r_x02: .long 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23
.Lq4r_x13: .long 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31
.Lq4r_weight: .long 0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15
.Lq4r_min_order: .quad 0,2,4,6,1,3,5,7
.Lq4r_ab_shift:
    .rept 4
        .long 0,2,0,2
    .endr
.Lq4r_c_shift:
    .rept 4
        .long 32,0,32,4
    .endr
.Lq4r_ab_mask:
    .rept 4
        .long 0x3f3f3f3f,0x30303030,0x3f3f3f3f,0x30303030
    .endr
.Lq4r_s0:
    .rept 4
        .byte 0,128,2,128,0,128,2,128,1,128,3,128,1,128,3,128
    .endr
.Lq4r_s1:
    .rept 4
        .byte 4,128,6,128,4,128,6,128,5,128,7,128,5,128,7,128
    .endr
.Lq4r_min:
    .rept 4
        .byte 8,128,9,128,10,128,11,128,12,128,13,128,14,128,15,128
    .endr
.Lq5r_rot:
    .rept 8
        .long 4,2
    .endr
.Lq4r_first:
    .rept 4
        .long 0,4,8,12
    .endr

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

.p2align 6
.Ldual_d:
    .irp i,0,2,4,6
        .fill 4,4,\i
    .endr
.Ldual_ab:
    .rept 2
        .long 0,4,8,12,1,5,9,13
    .endr

// Raw Q4_K, two complete Q8_K inputs in the standard pack2 panel.
// Process four streams of rows/4 consecutive rows. Their separation
// stays constant throughout a strip. Each score keeps eight product
// lanes and four minimum lanes in the same order as llmcpu_q4rows_2.
.text
.macro dual_row acc,addr,i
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
    // Four byte products never exceed 4*15*128 in magnitude, so the
    // signed narrowing below is exact for every Q8_K code.
    .irp reg,22,23,24,25,26,27,28,29
        vpxord zmm\reg,zmm\reg,zmm\reg
    .endr
    vpdpbusd zmm22,zmm16,zmm6
    vpdpbusd zmm23,zmm17,zmm7
    vpdpbusd zmm24,zmm18,zmm8
    vpdpbusd zmm25,zmm19,zmm9
    vpdpbusd zmm26,zmm16,zmm10
    vpdpbusd zmm27,zmm17,zmm11
    vpdpbusd zmm28,zmm18,zmm12
    vpdpbusd zmm29,zmm19,zmm13
    vpackssdw zmm22,zmm22,zmm23
    vpackssdw zmm24,zmm24,zmm25
    vpackssdw zmm26,zmm26,zmm27
    vpackssdw zmm28,zmm28,zmm29
    vpmaddwd zmm22,zmm22,zmm20
    vpmaddwd zmm26,zmm26,zmm20
    vpdpwssd zmm22,zmm24,zmm21
    vpdpwssd zmm26,zmm28,zmm21
    vshuff32x4 zmm17,zmm15,zmm15,\i*0x55
    vpunpcklqdq zmm16,zmm22,zmm26
    vpunpckhqdq zmm18,zmm22,zmm26
    vpaddd zmm16,zmm16,zmm18
    vcvtdq2ps zmm16,zmm16
    vfmadd231ps zmm\acc,zmm17,zmm16
.endm

.macro split_kernel name,distance=0
kernel \name,2,1
    kmovd k1,r10d
    kmovd k3,r10d
    mov ecx,ecx
    shr r10d,2
    imul r10,rcx
    imul r10,r10,144
    imul rcx,rcx,704
    add r9,rcx
    neg rcx
    kmovq k2,rcx
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    vmovdqa64 zmm31,[rip+.Lq4r_weight]
    .if \distance
        // Ineligible widths and single groups enter the plain body.
        // Both variants have the same ABI, prologue and loop state.
        cmp rcx,-704*\distance
        jg .Lsplit_nohint
        kmovd eax,k1
        cmp eax,4
        je .Lsplit_nohint
    .else
.Lsplit_nohint:
    .endif
.Lsplit_group\@:
    .irp reg,0,1,2,3,4,5
        vxorps zmm\reg,zmm\reg,zmm\reg
    .endr
    lea rax,[r8+r10*2]
    kmovq rcx,k2
.p2align 5
.Lsplit_k\@:
    .if \distance
        // At least one more row in every stream, so lead <= blocks
        // never goes beyond that row, even for its last payload byte.
        .irp ptr,r8,r8+r10,rax,rax+r10
            prefetcht0 [\ptr+144*\distance+16]
            prefetcht0 [\ptr+144*\distance+80]
        .endr
    .endif
    // Decode all four headers together, one per 128-bit lane.
    vmovdqu xmm6,[r8]
    vinserti128 ymm6,ymm6,[r8+r10],1
    vmovdqu xmm7,[rax]
    vinserti128 ymm7,ymm7,[rax+r10],1
    vinserti64x4 zmm6,zmm6,ymm7,1
    vpshufd zmm14,zmm6,0xa5
    vpshufd zmm7,zmm6,0xff
    vpsrlvd zmm14,zmm14,[rip+.Lq4r_ab_shift]
    vpsrlvd zmm7,zmm7,[rip+.Lq4r_c_shift]
    vpandd zmm14,zmm14,[rip+.Lq4r_ab_mask]
    vpternlogd zmm14,zmm7,zmm30,0xf8
    vmovdqa64 zmm8,[rip+.Lq4r_first]
    vpermd zmm6,zmm8,zmm6
    vcvtph2ps ymm6,xmm6
    vmovdqa64 zmm8,[rip+.Ldual_d]
    vmovdqa64 zmm9,[rip+.Lq4f_dm]
    vpermd zmm8,zmm8,zmm6
    vpermd zmm9,zmm9,zmm6
    vbroadcastf32x4 zmm15,[r9+rcx+640]
    vmulps zmm15,zmm15,zmm8
    // One minimum chain per token, with four independent lanes per row.
    vpshufb zmm7,zmm14,[rip+.Lq4r_min]
    .irp t,0,1
        vbroadcasti32x4 zmm8,[r9+rcx+512+16*\t]
        vpmaddwd zmm8,zmm7,zmm8
        vmulps zmm10,zmm9,[r9+rcx+576+16*\t]{1to16}
        vcvtdq2ps zmm8,zmm8
        .if \t
            vfmadd231ps zmm5,zmm10,zmm8
        .else
            vfmadd231ps zmm4,zmm10,zmm8
        .endif
    .endr
    .irp reg,6,7,8,9,10,11,12,13
        vmovdqu64 zmm\reg,[r9+rcx+64*(\reg-6)]
    .endr
    dual_row 0,r8,0
    dual_row 1,r8+r10,1
    dual_row 2,rax,2
    dual_row 3,rax+r10,3
    add r8,144
    add rax,144
    add rcx,704
    jne .Lsplit_k\@

    // Reduce pairs four lanes apart, then two. Each 128-bit lane
    // now contains [A0,A1,B0,B1] for a single output row.
    vshuff32x4 zmm6,zmm0,zmm1,0x44
    vshuff32x4 zmm7,zmm0,zmm1,0xee
    vshuff32x4 zmm8,zmm2,zmm3,0x44
    vshuff32x4 zmm9,zmm2,zmm3,0xee
    vaddps zmm6,zmm7,zmm6
    vaddps zmm8,zmm9,zmm8
    vshuff32x4 zmm0,zmm6,zmm8,0x88
    vshuff32x4 zmm1,zmm6,zmm8,0xdd
    vaddps zmm0,zmm0,zmm1
    vshufps zmm2,zmm4,zmm5,0x44
    vshufps zmm3,zmm4,zmm5,0xee
    vaddps zmm2,zmm2,zmm3
    vshufps zmm4,zmm0,zmm2,0x88
    vshufps zmm5,zmm0,zmm2,0xdd
    vaddps zmm4,zmm4,zmm5
    vpshufd zmm5,zmm4,0x4e
    vaddps zmm4,zmm4,zmm5
    vmovdqa64 zmm5,[rip+.Ldual_ab]
    vpermd zmm4,zmm5,zmm4
    // The output pitch in bytes is (rows/4)*sizeof(float).
    kmovd ecx,k3
    lea rax,[rcx+rcx*2]
    vextractf128 xmm5,ymm4,1
    vmovss [rdx],xmm4
    vextractps [rdx+rcx],xmm4,1
    vextractps [rdx+rcx*2],xmm4,2
    vextractps [rdx+rax],xmm4,3
    vmovss [r11],xmm5
    vextractps [r11+rcx],xmm5,1
    vextractps [r11+rcx*2],xmm5,2
    vextractps [r11+rax],xmm5,3
    add rdx,4
    add r11,4
    // r8 already points at the next first-stream row.
    kmovd eax,k1
    sub eax,4
    kmovd k1,eax
    .if \distance
        // Finish the last group in the same plain loop. No branch
        // or address test is needed inside the hinted K loop.
        cmp eax,4
        je .Lsplit_nohint
        jmp .Lsplit_group\@
    .else
        jne .Lsplit_group\@
    .endif
end_kernel \name,1
.endm

split_kernel llmcpu_q4dual_split
split_kernel llmcpu_q4dual_t0_2,2
.purgem split_kernel
.purgem dual_row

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
