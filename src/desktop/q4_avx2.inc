// Q4_Kx8 x Q8_K on CPUs without VNNI. Each qword holds eight
// weights from one row. VPMADDUBSW adds pairs without saturation
// (2*15*128 = 3840). Four stripes accumulate eight products per word.
// VPHADDW merges the neighboring words for 16*15*128 <= 30720 and
// gives the same 0,1,4,5,2,3,6,7 neuron order as the VNNI pack.
.macro avx2_q4_dot a,b,wa,wb,ptr,j
    vpbroadcastq ymm15,[\ptr]
    .if \j == 0
        vpmaddubsw ymm\a,ymm\wa,ymm15
        vpmaddubsw ymm\b,ymm\wb,ymm15
    .else
        vpmaddubsw ymm14,ymm\wa,ymm15
        vpmaddubsw ymm15,ymm\wb,ymm15
        vpaddw ymm\a,ymm\a,ymm14
        vpaddw ymm\b,ymm\b,ymm15
    .endif
.endm

kernel llmcpu_q4k_avx2,1
    mov r11,r9
    vmovdqa ymm12,[rip+.Lnibbles]
.Lavx2_q4_tile:
    mov r9,r11
    mov eax,ecx
    vxorps ymm0,ymm0,ymm0
    vxorps ymm1,ymm1,ymm1
.p2align 5
.Lavx2_q4_block:
    vmovdqu xmm13,[r9+260]
    vphaddw xmm13,xmm13,[r9+276]
    vinserti128 ymm13,ymm13,xmm13,1
    .irp i,0,1,2,3
        .irp j,0,1,2,3
            vmovdqu ymm10,[r8+128+256*\i+64*\j]
            vmovdqu ymm11,[r8+160+256*\i+64*\j]
            vpand ymm8,ymm12,ymm10
            vpand ymm9,ymm12,ymm11
            avx2_q4_dot 4,5,8,9,r9+4+64*\i+8*\j,\j
            // Extract high nibbles before multiplying. Keeping the factor
            // of 16 through VPMADDUBSW could saturate a signed word.
            vpsrlw ymm10,ymm10,4
            vpsrlw ymm11,ymm11,4
            vpand ymm10,ymm12,ymm10
            vpand ymm11,ymm12,ymm11
            avx2_q4_dot 6,7,10,11,r9+36+64*\i+8*\j,\j
        .endr
        vphaddw ymm4,ymm4,ymm5
        vphaddw ymm6,ymm6,ymm7
        scales 24*\i
        vpshufd ymm11,ymm13,0x55*\i
        vpmaddwd ymm4,ymm4,ymm8
        vpmaddwd ymm6,ymm6,ymm9
        .if \i == 0
            vpmaddwd ymm3,ymm10,ymm11
            vpaddd ymm2,ymm4,ymm6
        .else
            vpmaddwd ymm10,ymm10,ymm11
            vpaddd ymm4,ymm4,ymm6
            vpaddd ymm3,ymm3,ymm10
            vpaddd ymm2,ymm2,ymm4
        .endif
    .endr
    // GEMV rounds once per block. Keep minimum and product separate.
    quad_deltas 0
    vbroadcastss ymm10,[r9]
    vmulps ymm8,ymm8,ymm10
    vmulps ymm9,ymm9,ymm10
    vcvtdq2ps ymm2,ymm2
    vcvtdq2ps ymm3,ymm3
    vfmadd231ps ymm0,ymm2,ymm8
    vfmadd231ps ymm1,ymm3,ymm9
    add r8,1152
    add r9,292
    dec eax
    jne .Lavx2_q4_block
    vsubps ymm0,ymm0,ymm1
    vpermq ymm0,ymm0,0xd8
    vmovups [rdx],ymm0
    add rdx,32
    dec r10d
    jne .Lavx2_q4_tile
end_kernel llmcpu_q4k_avx2

// Dense Q8_Kx4 input. All four tokens share each decoded weight stripe.
// Low sums use ymm0..3 after merging, leaving ymm4..11 free for high.
.macro avx2_q4_part i,high,a,b,c,d,e,f,g,h
    .if !\high
        vmovdqa ymm11,[rip+.Lnibbles]
    .endif
    .irp j,0,1,2,3
        .if \high
            vmovdqu ymm12,[r8+128+256*\i+64*\j]
            vmovdqu ymm13,[r8+160+256*\i+64*\j]
            vpsrlw ymm12,ymm12,4
            vpsrlw ymm13,ymm13,4
            vpand ymm12,ymm12,[rip+.Lnibbles]
            vpand ymm13,ymm13,[rip+.Lnibbles]
        .else
            vpand ymm12,ymm11,[r8+128+256*\i+64*\j]
            vpand ymm13,ymm11,[r8+160+256*\i+64*\j]
        .endif
        avx2_q4_dot \a,\b,12,13,r9+16+256*\i+128*\high+32*\j,\j
        avx2_q4_dot \c,\d,12,13,r9+24+256*\i+128*\high+32*\j,\j
        avx2_q4_dot \e,\f,12,13,r9+32+256*\i+128*\high+32*\j,\j
        avx2_q4_dot \g,\h,12,13,r9+40+256*\i+128*\high+32*\j,\j
    .endr
    vphaddw ymm\a,ymm\a,ymm\b
    vphaddw ymm\b,ymm\c,ymm\d
    vphaddw ymm\c,ymm\e,ymm\f
    vphaddw ymm\d,ymm\g,ymm\h
.endm

.macro avx2_q4_pair lo,hi
    vpmaddwd ymm\lo,ymm\lo,ymm8
    vpmaddwd ymm\hi,ymm\hi,ymm9
    vpshufd ymm12,ymm11,0x55*\lo
    vpaddd ymm\lo,ymm\lo,ymm\hi
    vpmaddwd ymm\hi,ymm10,ymm12
.endm

// The dense path rounds after every 64 terms. Match dense_quad's
// workspace, row order and two independent FMA chains per token.
.macro avx2_q4_quad name,prepared
kernel \name,2
    .if \prepared
        mov rax,[r11+256]
    .endif
    vxorps ymm0,ymm0,ymm0
    .irp j,0,1,2,3,4,5,6,7
        vmovups [r11+32*\j],ymm0
    .endr
.p2align 5
.Lavx2_q4_quad\@:
    quad_deltas \prepared
    .irp t,0,1,2,3
        vbroadcastss ymm10,[r9+4*\t]
        vmulps ymm11,ymm8,ymm10
        vmulps ymm12,ymm9,ymm10
        vmovaps [r11+288+32*\t],ymm11
        vmovaps [r11+416+32*\t],ymm12
    .endr
    .irp i,0,1,2,3
        avx2_q4_part \i,0,0,1,2,3,4,5,6,7
        avx2_q4_part \i,1,4,5,6,7,8,9,10,11
        .if \prepared
            vmovdqa ymm8,[rax+64+96*\i]
            vmovdqa ymm9,[rax+96+96*\i]
            vmovdqa ymm10,[rax+128+96*\i]
        .else
            scales 24*\i
        .endif
        vmovdqu xmm11,[r9+1040+32*\i]
        vphaddw xmm11,xmm11,[r9+1056+32*\i]
        vinserti128 ymm11,ymm11,xmm11,1
        avx2_q4_pair 0,4
        avx2_q4_pair 1,5
        avx2_q4_pair 2,6
        avx2_q4_pair 3,7
        .irp t,0,1,2,3,4,5,6,7
            vcvtdq2ps ymm\t,ymm\t
            vmovaps ymm8,[r11+288+32*\t]
            vfmadd213ps ymm\t,ymm8,[r11+32*\t]
            vmovaps [r11+32*\t],ymm\t
        .endr
    .endr
    add r8,1152
    add r9,1168
    .if \prepared
        add rax,448
    .endif
    dec ecx
    jne .Lavx2_q4_quad\@
    vsubps ymm0,ymm0,ymm4
    vpermq ymm0,ymm0,0xd8
    vsubps ymm1,ymm1,ymm5
    vpermq ymm1,ymm1,0xd8
    vsubps ymm2,ymm2,ymm6
    vpermq ymm2,ymm2,0xd8
    vsubps ymm3,ymm3,ymm7
    vpermq ymm3,ymm3,0xd8
    vmovups [rdx],ymm0
    vmovups [rdx+4*r10],ymm1
    lea rdx,[rdx+8*r10]
    vmovups [rdx],ymm2
    vmovups [rdx+4*r10],ymm3
end_kernel \name
.endm
avx2_q4_quad llmcpu_q4k_quad_avx2,0
avx2_q4_quad llmcpu_q4k_quad_avx2_prepared,1

.purgem avx2_q4_quad
.purgem avx2_q4_pair
.purgem avx2_q4_part
.purgem avx2_q4_dot
