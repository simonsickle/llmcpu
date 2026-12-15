// The tiled Q6_K path has one FP32 update after all 256 integer
// products. The activation bytes are biased by 128 to fit VPDPBUSD's
// unsigned operand. Compute the compensating dot once per weight row,
// then reuse the result across every group of sixteen input tokens.
.text

// Transpose a 16 x 16 array of dwords. First interleave inside 128-bit
// lanes, then join the four sets of rows with alternating lane shuffles.
.macro f6_interleave a,b,c,d,r,s,t,u
    vpunpckldq zmm\r,zmm\a,zmm\b
    vpunpckhdq zmm\s,zmm\a,zmm\b
    vpunpckldq zmm\t,zmm\c,zmm\d
    vpunpckhdq zmm\u,zmm\c,zmm\d
    vpunpcklqdq zmm\a,zmm\r,zmm\t
    vpunpckhqdq zmm\b,zmm\r,zmm\t
    vpunpcklqdq zmm\c,zmm\s,zmm\u
    vpunpckhqdq zmm\d,zmm\s,zmm\u
.endm
.macro f6_join a,b,c,d,r,s,t,u
    vshufi32x4 zmm\r,zmm\a,zmm\b,0x88
    vshufi32x4 zmm\s,zmm\a,zmm\b,0xdd
    vshufi32x4 zmm\t,zmm\c,zmm\d,0x88
    vshufi32x4 zmm\u,zmm\c,zmm\d,0xdd
    vshufi32x4 zmm\a,zmm\r,zmm\t,0x88
    vshufi32x4 zmm\b,zmm\s,zmm\u,0x88
    vshufi32x4 zmm\c,zmm\r,zmm\t,0xdd
    vshufi32x4 zmm\d,zmm\s,zmm\u,0xdd
.endm
.macro f6_transpose
    f6_interleave 0,1,2,3,16,17,18,19
    f6_interleave 4,5,6,7,20,21,22,23
    f6_interleave 8,9,10,11,24,25,26,27
    f6_interleave 12,13,14,15,28,29,30,31
    f6_join 0,4,8,12,16,20,24,28
    f6_join 1,5,9,13,17,21,25,29
    f6_join 2,6,10,14,18,22,26,30
    f6_join 3,7,11,15,19,23,27,31
.endm

// (groups of 16, packed inputs, input row pointers, K block offset)
kernel llmcpu_fold6_x16,0
    mov r10,r9
    lea r11,[r10+256]
    mov eax,0x80808080
.Lf6_xgroup:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        mov r9,[r8+8*\i]
        vmovss xmm0,[r9+r10]
        vmovss [rdx+4096+4*\i],xmm0
    .endr
.Lf6_x:
    vpbroadcastd zmm31,eax
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        mov r9,[r8+8*\i]
        vpxord zmm\i,zmm31,[r9+4+r10]
    .endr
    f6_transpose
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vmovdqa64 [rdx+64*\i],zmm\i
    .endr
    add r10,64
    add rdx,1024
    cmp r10,r11
    jne .Lf6_x
    sub r10,256
    add rdx,64
    add r8,128
    dec ecx
    jne .Lf6_xgroup
end_kernel llmcpu_fold6_x16

// (row stride, packed weights, first Q6_K block)
// The correction is 128 * sum_i (q_i-32)*s_(i/16) per 256-value block.
// All eight rows of signed weights, scales and corrections fit in 3 KiB.
kernel llmcpu_fold6_w8,0
    mov ecx,ecx
    q6_constants
    mov eax,0x20202020
    vpbroadcastd zmm15,eax
    mov eax,0x01010101
    vpbroadcastd zmm14,eax
    mov eax,8
    lea r9,[rdx+2048]
.Lf6_w:
    vpmovsxbw ymm1,[r8+192]
    vpmovsxbd zmm5,[r8+192]
    vmovdqa64 [r9],zmm5
    q6_codes 0,16,17,20,21,24,25
    q6_codes 1,18,19,22,23,26,27
    .irp i,16,17,18,19
        vpsubb zmm\i,zmm\i,zmm15
        vmovdqa64 [rdx+64*(\i-16)],zmm\i
        vpmaddubsw zmm\i,zmm14,zmm\i
    .endr
    vpmaddwd zmm16,zmm16,zmm20
    vpmaddwd zmm17,zmm17,zmm21
    vpdpwssd zmm16,zmm18,zmm22
    vpdpwssd zmm17,zmm19,zmm23
    vpaddd zmm16,zmm16,zmm17
    vextracti64x4 ymm3,zmm16,1
    vpaddd ymm3,ymm3,ymm16
    vextracti128 xmm4,ymm3,1
    vpaddd xmm3,xmm3,xmm4
    vpshufd xmm4,xmm3,0x4e
    vpaddd xmm3,xmm3,xmm4
    vpshufd xmm4,xmm3,0xb1
    vpaddd xmm3,xmm3,xmm4
    vpslld xmm3,xmm3,7
    vpbroadcastw xmm2,[r8+208]
    vcvtph2ps xmm2,xmm2
    // Match ggml_fp16_to_fp32(+0) under round-down.
    vxorps xmm4,xmm4,xmm4
    vsubps xmm2,xmm2,xmm4
    vmovss [r9+512],xmm2
    vmovd [r9+516],xmm3
    add r8,rcx
    add r9,64
    add rdx,256
    dec eax
    jne .Lf6_w
end_kernel llmcpu_fold6_w8

// (groups of 16, partial results, packed weights, packed inputs, group stride)
// Eight rows, sixteen tokens. Per 16 codes, apply a signed scale to
// each dword sum. Even 256*255*32*128 fits in a signed 32-bit lane.
.macro f6_kernel name,fused
kernel \name,1
.Lf6_group\@:
    lea r11,[r8+2048]
    mov eax,16
    .irp i,0,1,2,3,4,5,6,7
        vpxord zmm2\i,zmm2\i,zmm2\i
    .endr
.p2align 5
.Lf6_inner\@:
    .irp i,0,1,2,3,4,5,6,7
        vpxord zmm\i,zmm\i,zmm\i
    .endr
    .irp t,0,1,2,3
        vmovdqa64 zmm1\t,[r9+64*\t]
    .endr
    .irp t,0,1,2,3
        .irp i,0,1,2,3,4,5,6,7
            vpdpbusd zmm\i,zmm1\t,[r8+256*\i+4*\t]{1to16}
        .endr
    .endr
    .irp i,0,1,2,3,4,5,6,7
        vpmulld zmm\i,zmm\i,[r11+64*\i]{1to16}
    .endr
    .irp i,0,1,2,3,4,5,6,7
        vpaddd zmm2\i,zmm2\i,zmm\i
    .endr
    add r8,16
    add r11,4
    add r9,256
    dec eax
    jne .Lf6_inner\@
    vmovaps zmm16,[r9]
    sub r8,256
    .irp i,0,1,2,3,4,5,6,7
        vpsubd zmm\i,zmm2\i,[r8+2564+64*\i]{1to16}
        vcvtdq2ps zmm\i,zmm\i
        vmulps zmm\i,zmm\i,[r8+2560+64*\i]{1to16}
        .if \fused
            vfmadd213ps zmm\i,zmm16,[rdx+64*\i]
        .else
            vmulps zmm\i,zmm\i,zmm16
            vaddps zmm\i,zmm\i,[rdx+64*\i]
        .endif
        vmovaps [rdx+64*\i],zmm\i
    .endr
    add r9,64
    add rdx,r10
    dec ecx
    jne .Lf6_group\@
end_kernel \name
.endm
f6_kernel llmcpu_fold6_tile_512,0
f6_kernel llmcpu_fold6_fma_512,1

// (rows as a multiple of 16, destination, partials, column pitch in bytes)
kernel llmcpu_fold6_store16,0
.Lf6_store:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vmovaps zmm\i,[r8+64*\i]
    .endr
    f6_transpose
    mov rax,rdx
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vmovups [rax],zmm\i
        add rax,r9
    .endr
    add r8,1024
    add rdx,64
    sub ecx,16
    jne .Lf6_store
end_kernel llmcpu_fold6_store16

// Scatter a 16-token block of folded values into the existing GGML
// routes. Each output pointer already includes the worker's row offset.
// (whole rows as multiple of 16, vectors, tile, row offset in bytes, tokens)
.text
kernel llmcpu_fold_scatter16,1
.Lfold_route_store:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vmovaps zmm\i,[r8+64*\i]
    .endr
    f6_transpose
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if \i
            cmp r10d,\i
            je .Lfold_route_next
        .endif
        mov rax,[rdx+16*\i+8]
        vmovups [rax+r9],zmm\i
    .endr
.Lfold_route_next:
    add r8,1024
    add r9,64
    sub ecx,16
    jne .Lfold_route_store
end_kernel llmcpu_fold_scatter16
