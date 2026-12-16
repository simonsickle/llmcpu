// Signed Q8_K activations broadcast to sixteen independently decoded
// Q4_K rows. Each 32-code subgroup updates one ordinary int32 sum per
// result. All 256 products are accumulated before the tiled FP32 step.
.text

// (groups of 8, destination, token pointers, K byte offset)
// Copy the signed codes in 32-byte runs. No activation bias or
// compensating weight sum is needed with W in VPDPBUSD's first operand.
kernel llmcpu_f4x8,0,0
    vpxor xmm5,xmm5,xmm5
.Lf4x_group:
    lea r11,[rdx+2304]
    mov r10d,8
.Lf4x_one:
    mov rax,[r8]
    .irp i,0,1,2,3,4,5,6,7
        vmovdqu ymm0,[rax+r9+4+32*\i]
        vmovdqa [rdx+256*\i],ymm0
    .endr
    vmovdqu ymm0,[rax+r9+260]
    // Two adjacent sums fit in int16 for every genuine Q8_K block.
    // A prequantized caller may supply arbitrary words. Detect an
    // overflow by comparing the exact and signed-saturating adds.
    vextracti128 xmm1,ymm0,1
    vphaddw xmm2,xmm0,xmm1
    vphaddsw xmm1,xmm0,xmm1
    vpxor xmm1,xmm1,xmm2
    vpor xmm5,xmm5,xmm1
    vmovdqa [rdx+2048],xmm2
    vmovss xmm1,[rax+r9]
    vmovss [r11],xmm1
    add r8,8
    add rdx,32
    add r11,4
    dec r10d
    jne .Lf4x_one
    add rdx,2112
    dec ecx
    jne .Lf4x_group
    xor eax,eax
    vptest xmm5,xmm5
    setnz al
end_kernel llmcpu_f4x8,0

// (row stride, destination, first Q4_K block)
// A group contains eight unsigned-code vectors followed by int32
// scales. Even groups also supply two consecutive minimum coefficients.
kernel llmcpu_f4w16,0
    mov ecx,ecx
    mov rax,r8
    lea r10,[r8+8*rcx]
    .irp i,0,1,2,3
        vmovdqu xmm\i,[rax]
        vinserti32x4 zmm\i,zmm\i,[rax+4*rcx],1
        vinserti32x4 zmm\i,zmm\i,[r10],2
        vinserti32x4 zmm\i,zmm\i,[r10+4*rcx],3
        add rax,rcx
        add r10,rcx
    .endr
    f6_interleave 0,1,2,3,16,17,18,19
    vpmovdw ymm4,zmm0
    vpsrld zmm0,zmm0,16
    vpmovdw ymm5,zmm0
    vcvtph2ps zmm4,ymm4
    vcvtph2ps zmm5,ymm5
    // ggml_fp16_to_fp32(+0) returns -0 under downward rounding.
    vxorps zmm0,zmm0,zmm0
    vsubps zmm4,zmm4,zmm0
    vsubps zmm5,zmm5,zmm0
    vmovaps [rdx+5120],zmm4
    vmovaps [rdx+5184],zmm5

    // The two high bits of each earlier scale or minimum complete
    // the corresponding nibble of the last header dword.
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    mov eax,0x30303030
    vpbroadcastd zmm29,eax
    mov eax,63
    vpbroadcastd zmm28,eax
    vpsrld zmm4,zmm1,2
    vpsrld zmm5,zmm2,2
    vpandd zmm4,zmm4,zmm29
    vpandd zmm5,zmm5,zmm29
    vpternlogd zmm4,zmm3,zmm30,0xf8
    vpsrld zmm3,zmm3,4
    vpternlogd zmm5,zmm3,zmm30,0xf8
    .irp i,0,1,2,3
        vpandd zmm6,zmm1,zmm28
        vpandd zmm8,zmm4,zmm28
        vmovdqa64 [rdx+640*\i+512],zmm6
        vmovdqa64 [rdx+640*\i+3072],zmm8
        .if (\i & 1)==0
            vpandd zmm7,zmm2,zmm28
            vpandd zmm9,zmm5,zmm28
            vpsrld zmm10,zmm2,8
            vpsrld zmm11,zmm5,8
            vpandd zmm10,zmm10,zmm28
            vpandd zmm11,zmm11,zmm28
            vpslld zmm10,zmm10,16
            vpslld zmm11,zmm11,16
            vpord zmm7,zmm7,zmm10
            vpord zmm9,zmm9,zmm11
            vmovdqa64 [rdx+640*\i+576],zmm7
            vmovdqa64 [rdx+640*\i+3136],zmm9
        .endif
        .if \i < 3
            .irp r,1,2,4,5
                vpsrld zmm\r,zmm\r,8
            .endr
        .endif
    .endr

    add r8,16
    mov r11d,2
.Lf4w_half:
    mov rax,r8
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vmovdqu64 zmm\i,[rax]
        add rax,rcx
    .endr
    f6_transpose
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vpandd zmm16,zmm\i,zmm30
        vpsrld zmm\i,zmm\i,4
        vpandd zmm\i,zmm\i,zmm30
        vmovdqa64 [rdx+64*\i+768*(\i/8)],zmm16
        vmovdqa64 [rdx+64*\i+768*(\i/8)+640],zmm\i
    .endr
    add r8,64
    add rdx,2560
    dec r11d
    jne .Lf4w_half
end_kernel llmcpu_f4w16

// (groups of 8, partial outputs, packed W, packed X, output pitch)
// A signed 32-term dot fits int32, including Q8=-128. Each minimum
// pair uses two checked, signed 32-code sums.
.macro f4w_dot index,weight
    .irp i,0,1,2,3,4,5,6,7
        vpdpbusd zmm\i,zmm\weight,[r9+32*\i+4*\index]{1to16}
    .endr
.endm
.macro f4w_kernel name,fused
kernel \name,1
.Lf4w_group\@:
    .irp i,8,9,10,11,12,13,14,15,20,21,22,23,24,25,26,27
        vpxord zmm\i,zmm\i,zmm\i
    .endr
    mov eax,8
.p2align 5
.Lf4w_inner\@:
    .irp i,0,1,2,3,4,5,6,7
        vpxord zmm\i,zmm\i,zmm\i
    .endr
    vmovdqa64 zmm16,[r8]
    vmovdqa64 zmm17,[r8+64]
    vmovdqa64 zmm18,[r8+128]
    vmovdqa64 zmm19,[r8+192]
    vmovdqa64 zmm28,[r8+256]
    vmovdqa64 zmm29,[r8+320]
    vmovdqa64 zmm30,[r8+384]
    vmovdqa64 zmm31,[r8+448]
    f4w_dot 0,16
    f4w_dot 1,17
    f4w_dot 2,18
    f4w_dot 3,19
    f4w_dot 4,28
    f4w_dot 5,29
    f4w_dot 6,30
    f4w_dot 7,31
    vmovdqa64 zmm16,[r8+512]
    .irp i,0,1,2,3,4,5,6,7
        vpmulld zmm\i,zmm\i,zmm16
    .endr
    .irp i,0,1,2,3,4,5,6,7
        vpaddd zmm2\i,zmm2\i,zmm\i
    .endr
    add r8,640
    add r9,256
    dec eax
    jne .Lf4w_inner\@

    .irp g,0,2,4,6
        vmovdqa64 zmm16,[r8-4544+640*\g]
        .irp i,8,9,10,11,12,13,14,15
            vpdpwssd zmm\i,zmm16,[r9+32*(\i-8)+2*\g]{1to16}
        .endr
    .endr
    vmovaps zmm16,[r8]
    vmovaps zmm17,[r8+64]
    .irp i,8,9,10,11,12,13,14,15
        vcvtdq2ps zmm\i,zmm\i
    .endr
    .irp i,20,21,22,23,24,25,26,27
        vcvtdq2ps zmm\i,zmm\i
        vmulps zmm\i,zmm\i,zmm16
    .endr
    .irp i,0,1,2,3,4,5,6,7
        vbroadcastss zmm\i,[r9+256+4*\i]
    .endr
    f4w_step 20,8,0,\fused
    f4w_step 21,9,1,\fused
    f4w_step 22,10,2,\fused
    f4w_step 23,11,3,\fused
    f4w_step 24,12,4,\fused
    f4w_step 25,13,5,\fused
    f4w_step 26,14,6,\fused
    f4w_step 27,15,7,\fused
    sub r8,5120
    add r9,320
    dec ecx
    jne .Lf4w_group\@
end_kernel \name
.endm

// Respect the two rounding paths of the compiled tiled kernel.
.macro f4w_step prod,corr,delta,fused
    .if \fused
        vfnmadd231ps zmm\prod,zmm\corr,zmm17
        vfmadd213ps zmm\prod,zmm\delta,[rdx]
    .else
        vmulps zmm\corr,zmm\corr,zmm17
        vsubps zmm\prod,zmm\prod,zmm\corr
        vmulps zmm\prod,zmm\prod,zmm\delta
        vaddps zmm\prod,zmm\prod,[rdx]
    .endif
    vmovaps [rdx],zmm\prod
    add rdx,r10
.endm
f4w_kernel llmcpu_f4w_tile_512,0
f4w_kernel llmcpu_f4w_fma_512,1
.purgem f4w_dot
.purgem f4w_step
.purgem f4w_kernel
