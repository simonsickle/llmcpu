// Tiled Q4_K and Q5_K x Q8_K. The activation tile holds two
// banks of eight tokens. Each dword lane carries one token throughout.
// All workspace is private to one worker and matches fold4.cpp's sizes.
.text
#ifndef LLMCPU_VL

// Transpose 8x8 dwords from ymm0..7 to ymm8..15.
.macro f4v_transpose
    vpunpckldq ymm8,ymm0,ymm1
    vpunpckhdq ymm9,ymm0,ymm1
    vpunpckldq ymm10,ymm2,ymm3
    vpunpckhdq ymm11,ymm2,ymm3
    vpunpckldq ymm12,ymm4,ymm5
    vpunpckhdq ymm13,ymm4,ymm5
    vpunpckldq ymm14,ymm6,ymm7
    vpunpckhdq ymm15,ymm6,ymm7
    vpunpcklqdq ymm0,ymm8,ymm10
    vpunpckhqdq ymm1,ymm8,ymm10
    vpunpcklqdq ymm2,ymm9,ymm11
    vpunpckhqdq ymm3,ymm9,ymm11
    vpunpcklqdq ymm4,ymm12,ymm14
    vpunpckhqdq ymm5,ymm12,ymm14
    vpunpcklqdq ymm6,ymm13,ymm15
    vpunpckhqdq ymm7,ymm13,ymm15
    vperm2i128 ymm8,ymm0,ymm4,0x20
    vperm2i128 ymm9,ymm1,ymm5,0x20
    vperm2i128 ymm10,ymm2,ymm6,0x20
    vperm2i128 ymm11,ymm3,ymm7,0x20
    vperm2i128 ymm12,ymm0,ymm4,0x31
    vperm2i128 ymm13,ymm1,ymm5,0x31
    vperm2i128 ymm14,ymm2,ymm6,0x31
    vperm2i128 ymm15,ymm3,ymm7,0x31
.endm

// (groups of 16, code and scale panel, input pointers, K offset, sums)
// Transpose the final 32 bytes verbatim too. Keeping both 16-bit sums
// avoids overflow if a pre-quantized input carries extreme bsums.
.macro f4v_read dst
    .irp i,0,1,2,3,4,5,6,7
        mov rax,[r8+8*\i]
        vmovdqu ymm\i,[rax+r9+4]
    .endr
    f4v_transpose
    .irp i,8,9,10,11,12,13,14,15
        vmovdqa [\dst+64*(\i-8)],ymm\i
    .endr
.endm
kernel llmcpu_fold4_x16_avx2,-1
    add ecx,ecx
.Lf4v_bank:
    .irp i,0,1,2,3,4,5,6,7
        mov rax,[r8+8*\i]
        vmovss xmm0,[rax+r9]
        vmovss [rdx+4096+4*\i],xmm0
    .endr
    lea r11,[r9+256]
.p2align 5
.Lf4v_codes:
    f4v_read rdx
    add rdx,512
    add r9,32
    cmp r9,r11
    jb .Lf4v_codes
    f4v_read r10
    sub r9,256
    add r8,64
    dec ecx
    jz .Lf4v_done
    test cl,1
    jz .Lf4v_next
    sub rdx,4096-32
    add r10,32
    jmp .Lf4v_bank
.Lf4v_next:
    add rdx,32
    add r10,512-32
    jmp .Lf4v_bank
.Lf4v_done:
end_kernel llmcpu_fold4_x16_avx2
.purgem f4v_read

// (positive multiple of eight rows, destination, tile, token stride)
// Scatter instead takes llmcpu_row pointers, a row offset and the
// count of available destination pointers, including the final tail.
.macro f4v_store name,scatter
kernel \name,\scatter
    .if !\scatter
        mov r10,rdx
    .endif
.Lf4v_store\@:
    .irp bank,0,1
        .irp i,0,1,2,3,4,5,6,7
            vmovaps ymm\i,[r8+64*\i+32*\bank]
        .endr
        f4v_transpose
        .irp i,8,9,10,11,12,13,14,15
            .if \scatter
                .if \bank || \i > 8
                    cmp r10d,8*\bank+\i-8
                    je .Lf4v_next_store\@
                .endif
                mov rax,[rdx+16*(8*\bank+\i-8)+8]
                vmovups [rax+r9],ymm\i
            .else
                vmovups [rdx],ymm\i
                add rdx,r9
            .endif
        .endr
    .endr
.Lf4v_next_store\@:
    add r8,512
    .if \scatter
        add r9,32
    .else
        add r10,32
        mov rdx,r10
    .endif
    sub ecx,8
    jne .Lf4v_store\@
end_kernel \name
.endm
f4v_store llmcpu_fold4_store16_avx2,0
f4v_store llmcpu_fold4_scatter16_avx2,1
.purgem f4v_store
.purgem f4v_transpose

// Select a bit of Q5_K.qh into bit four of every byte. The mask
// discards any crossing bits from the neighboring bytes in the shift.
.macro f5v_high dst,bit
    .if (\bit) < 4
        vpslld ymm3,ymm0,4-(\bit)
    .else
        vpsrld ymm3,ymm0,(\bit)-4
    .endif
    vpand ymm3,ymm3,ymm4
    vpor ymm\dst,ymm\dst,ymm3
.endm

// (weight row stride, 3072-byte scratch, first Q4_K or Q5_K block)
// Eight 384-byte rows. Each holds 256 unsigned codes, 8 scales,
// 8 [minimum,minimum] pairs and two FP32 deltas.
.macro f4v_weights name,five
kernel \name,0,0
    mov ecx,ecx
    .if \five
        mov eax,0x10101010
        vmovd xmm4,eax
        vpbroadcastd ymm4,xmm4
    .endif
    mov eax,8
    vmovdqa ymm5,[rip+.Lf4v_nib]
.p2align 5
.Lf4v_weight\@:
    vmovdqu xmm0,[r8]
    vpshufd xmm1,xmm0,0xa5
    vpshufd xmm2,xmm0,0xff
    vpsrlvd xmm1,xmm1,[rip+.Lf4v_top]
    vpsrlvd xmm2,xmm2,[rip+.Lf4v_low]
    vpand xmm1,xmm1,[rip+.Lf4v_mask]
    vpand xmm2,xmm2,xmm5
    vpor xmm1,xmm1,xmm2
    vpmovzxbd ymm3,xmm1
    vpshufb xmm2,xmm1,[rip+.Lf4v_mins]
    vpmovzxbw ymm2,xmm2
    vmovdqa [rdx+256],ymm3
    vmovdqa [rdx+288],ymm2
    vmovd xmm3,[r8]
    vcvtph2ps xmm3,xmm3
    // GGML converts half zero with 0.5f - 0.5f. Subtracting +0 here
    // reproduces its -0 under round-down and preserves nonzero scales.
    vxorps xmm2,xmm2,xmm2
    vsubps xmm3,xmm3,xmm2
    vmovq [rdx+320],xmm3
    .if \five
        vmovdqu ymm0,[r8+16]
    .endif
    .irp i,0,1,2,3
        vmovdqu ymm1,[r8+16+32*\five+32*\i]
        vpand ymm2,ymm1,ymm5
        vpsrld ymm1,ymm1,4
        vpand ymm1,ymm1,ymm5
        .if \five
            f5v_high 2,2*\i
            f5v_high 1,2*\i+1
        .endif
        vmovdqa [rdx+64*\i],ymm2
        vmovdqa [rdx+64*\i+32],ymm1
    .endr
    add r8,rcx
    add rdx,384
    dec eax
    jne .Lf4v_weight\@
end_kernel \name,0
.endm
f4v_weights llmcpu_fold4_w8_avx2,0
f4v_weights llmcpu_fold5_w8_avx2,1
.purgem f4v_weights
.purgem f5v_high

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 5
.Lf4v_nib: .fill 8,4,0x0f0f0f0f
.Lf4v_top: .long 0,2,0,2
.Lf4v_low: .long 32,0,32,4
.Lf4v_mask: .long 0x3f3f3f3f,0x30303030,0x3f3f3f3f,0x30303030
.Lf4v_mins: .byte 8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15
#endif
.text

// Each bank of eight input dwords contributes to an output row.
// Unsigned Q4/Q5 codes multiply signed Q8 inputs directly, including
// -128. The minimum dot instead multiplies both original int16 sums.
.macro f4v_mac a,b,w,t,vnni,minimum,split=0
    .if \vnni
        .if \minimum
            {vex} vpdpwssd ymm\a,ymm\w,ymm12
            {vex} vpdpwssd ymm\b,ymm\w,ymm13
        .else
            {vex} vpdpbusd ymm\a,ymm\w,ymm12
            {vex} vpdpbusd ymm\b,ymm\w,ymm13
        .endif
    .elseif \t == 0 || (\split && \t == 4)
        .if \minimum
            vpmaddwd ymm\a,ymm\w,ymm12
            vpmaddwd ymm\b,ymm\w,ymm13
        .else
            vpmaddubsw ymm\a,ymm\w,ymm12
            vpmaddubsw ymm\b,ymm\w,ymm13
        .endif
    .elseif \minimum
        vpmaddwd ymm4,ymm\w,ymm12
        vpmaddwd ymm5,ymm\w,ymm13
        vpaddd ymm\a,ymm\a,ymm4
        vpaddd ymm\b,ymm\b,ymm5
    .else
        // A signed word holds 16 Q4 products (16*15*128=30720)
        // or eight Q5 products (8*31*128=31744).
        vpmaddubsw ymm4,ymm\w,ymm12
        vpmaddubsw ymm5,ymm\w,ymm13
        vpaddw ymm\a,ymm\a,ymm4
        vpaddw ymm\b,ymm\b,ymm5
    .endif
.endm

.macro f4v_partial rows,vnni,minimum,split=0
    .if \vnni
        .irp i,6,7,8,9,10,11
            .if \i < 6+2*\rows
                vpxor ymm\i,ymm\i,ymm\i
            .endif
        .endr
    .endif
    .irp t,0,1,2,3,4,5,6,7
        .if \split && \t == 4
            // Widen and apply the same scale before the Q5_K words
            // overflow. The second half starts fresh in f4v_mac.
            f4v_scaled 0,1,6,7,0,0
            f4v_scaled 2,3,8,9,1,0
        .endif
        .if \minimum
            vmovdqa ymm12,[r11+64*\t]
            vmovdqa ymm13,[r11+64*\t+32]
            vpbroadcastd ymm14,[r8+288+4*\t]
            vpbroadcastd ymm15,[r8+384+288+4*\t]
        .else
            vmovdqa ymm12,[r9+64*\t]
            vmovdqa ymm13,[r9+64*\t+32]
            vpbroadcastd ymm14,[r8+rax*8+4*\t]
            vpbroadcastd ymm15,[r8+rax*8+384+4*\t]
        .endif
        f4v_mac 6,7,14,\t,\vnni,\minimum,\split
        f4v_mac 8,9,15,\t,\vnni,\minimum,\split
        .if \rows == 3
            .if \minimum
                vpbroadcastd ymm14,[r8+768+288+4*\t]
            .else
                vpbroadcastd ymm14,[r8+rax*8+768+4*\t]
            .endif
            f4v_mac 10,11,14,\t,\vnni,\minimum
        .endif
    .endr
.endm

.macro f4v_scaled a,b,c,d,off,vnni
    .if \vnni
        vpbroadcastd ymm14,[r8+rax+256+384*\off]
        vpmulld ymm\c,ymm\c,ymm14
        vpmulld ymm\d,ymm\d,ymm14
    .else
        vpbroadcastw ymm14,[r8+rax+256+384*\off]
        vpmaddwd ymm\c,ymm\c,ymm14
        vpmaddwd ymm\d,ymm\d,ymm14
    .endif
    vpaddd ymm\a,ymm\a,ymm\c
    vpaddd ymm\b,ymm\b,ymm\d
.endm

// Match tiled-kernel.cpp. Round d*sum once, apply the minimum
// correction, then update each FP32 lane once per 256 products.
.macro f4v_finish a,b,c,d,off,fused
    vbroadcastss ymm14,[r8+320+384*\off]
    vbroadcastss ymm15,[r8+324+384*\off]
    vcvtdq2ps ymm\a,ymm\a
    vcvtdq2ps ymm\b,ymm\b
    vcvtdq2ps ymm\c,ymm\c
    vcvtdq2ps ymm\d,ymm\d
    vmulps ymm\a,ymm\a,ymm14
    vmulps ymm\b,ymm\b,ymm14
    .if \fused
        vfnmadd231ps ymm\a,ymm15,ymm\c
        vfnmadd231ps ymm\b,ymm15,ymm\d
        vfmadd213ps ymm\a,ymm12,[rdx+64*\off]
        vfmadd213ps ymm\b,ymm13,[rdx+64*\off+32]
    .else
        vmulps ymm\c,ymm\c,ymm15
        vmulps ymm\d,ymm\d,ymm15
        vsubps ymm\a,ymm\a,ymm\c
        vsubps ymm\b,ymm\b,ymm\d
        vmulps ymm\a,ymm\a,ymm12
        vmulps ymm\b,ymm\b,ymm13
        vaddps ymm\a,ymm\a,[rdx+64*\off]
        vaddps ymm\b,ymm\b,[rdx+64*\off+32]
    .endif
    vmovaps [rdx+64*\off],ymm\a
    vmovaps [rdx+64*\off+32],ymm\b
.endm

.macro f4v_rows rows,fused,vnni,split=0
    .irp i,0,1,2,3,4,5
        .if \i < 2*\rows
            vpxor ymm\i,ymm\i,ymm\i
        .endif
    .endr
    xor eax,eax
.p2align 5
.Lf4v_scale\@:
    f4v_partial \rows,\vnni,0,\split
    f4v_scaled 0,1,6,7,0,\vnni
    f4v_scaled 2,3,8,9,1,\vnni
    .if \rows == 3
        f4v_scaled 4,5,10,11,2,\vnni
    .endif
    add r9,512
    add eax,4
    cmp eax,32
    jb .Lf4v_scale\@
    f4v_partial \rows,\vnni,1
    vmovaps ymm12,[r9]
    vmovaps ymm13,[r9+32]
    f4v_finish 0,1,6,7,0,\fused
    f4v_finish 2,3,8,9,1,\fused
    .if \rows == 3
        f4v_finish 4,5,10,11,2,\fused
    .endif
    sub r9,4096
.endm

// (groups of 16, output tile, eight unpacked rows, signed input
// panel, byte pitch between output groups, transposed signed sums)
// AVX2 keeps two rows in registers. VNNI frees two temporaries for
// a third row, so each group of eight can use a 3+3+2 schedule.
.macro f4v_kernel name,fused,vnni,split=0
    .if \vnni
        vnni_entry \name,2
        add ecx,ecx
.Lf4v_group\@:
        f4v_rows 3,\fused,1
        add r8,3*384
        add rdx,3*64
        dec ecx
        test cl,1
        jnz .Lf4v_group\@
        f4v_rows 2,\fused,1
        sub r8,6*384
        sub rdx,6*64
        test ecx,ecx
        jz .Lf4v_end\@
    .else
        kernel \name,2
        shl ecx,2
.Lf4v_group\@:
        f4v_rows 2,\fused,0,\split
        add r8,2*384
        add rdx,2*64
        dec ecx
        jz .Lf4v_end\@
        test cl,3
        jnz .Lf4v_group\@
        sub r8,8*384
        sub rdx,8*64
    .endif
    add r9,4160
    add r11,512
    add rdx,r10
    jmp .Lf4v_group\@
.Lf4v_end\@:
    .if \vnni
        finish \name
    .else
        end_kernel \name
    .endif
.endm
#ifndef LLMCPU_VL
f4v_kernel llmcpu_fold4_tile_avx2,0,0
f4v_kernel llmcpu_fold4_fma_avx2,1,0
f4v_kernel llmcpu_fold5_tile_avx2,0,0,1
f4v_kernel llmcpu_fold5_fma_avx2,1,0,1
#endif
#ifndef LLMCPU_TEST_AVX2_ONLY
f4v_kernel llmcpu_fold4_tile_vnni,0,1
f4v_kernel llmcpu_fold4_fma_vnni,1,1
#endif
.purgem f4v_kernel
.purgem f4v_rows
.purgem f4v_partial
.purgem f4v_scaled
.purgem f4v_finish
.purgem f4v_mac
