// System V AMD64. Each tile covers 64 outputs, in 32 row pairs.
// rdi = output, rsi = packed weights, rdx = interleaved 64-element inputs,
// rcx = half the input width, r8 = literal flags, r9 = 16-byte dictionary.
// Each block reconstructs the original 128 BF16 bit patterns before the dot.
// Each pair of input vectors feeds the same four weight vectors.
.intel_syntax noprefix
.text
.macro madd a,b,c,d,i
    // Two rows by 64 columns. Match the two independent dot chains
    // used by the reference's one-token AVX-512 BF16 implementation.
    vmovdqu64 zmm28,[rdx+128*\i]
    vmovdqu64 zmm29,[rdx+128*\i+64]
    vdpbf16ps \a,zmm24,zmm28
    vdpbf16ps \b,zmm25,zmm29
    vdpbf16ps \c,zmm26,zmm28
    vdpbf16ps \d,zmm27,zmm29
.endm

.macro sum16 reg
    vextractf64x4 ymm28, zmm\reg, 1
    vaddps ymm\reg, ymm\reg, ymm28
    vextractf32x4 xmm28, ymm\reg, 1
    vaddps xmm\reg, xmm\reg, xmm28
    vpermilps xmm28, xmm\reg, 0x4e
    vaddps xmm\reg, xmm\reg, xmm28
    vpermilps xmm28, xmm\reg, 0x55
    vaddss xmm\reg, xmm\reg, xmm28
.endm
.macro two_rows a,b,c,d,off
    sum16 \a
    sum16 \b
    sum16 \c
    sum16 \d
    vaddss xmm\a,xmm\a,xmm\b
    vaddss xmm\c,xmm\c,xmm\d
    vmovss [rdi+\off],xmm\a
    vmovss [rdi+\off+4],xmm\c
.endm

.macro prompt_rows a,b,off
    sum16 \a
    sum16 \b
    vmovss [rdi+\off],xmm\a
    vmovss [rdi+\off+4],xmm\b
.endm

// llama.cpp's multi-token BF16 GEMM accumulates successive 32-element
// blocks in one chain. Use the spare registers for twelve prompt columns.
.macro tile name, batch, compressed, prompt=0, mapped=0
.p2align 6
.globl \name
.type \name,@function
\name:
    .if \compressed
#ifndef __AVX512VBMI__
        mov eax, 0x0f0f0f0f
        vpbroadcastd zmm31, eax
#endif
        vbroadcasti32x4 zmm30, [r9]
    .endif
    .if \mapped
        // One column from the interleaved inputs. r8 is the byte stride
        // to its next 64 elements, r9 the row stride of the GGUF weights.
        lea r9, [rcx*4]
    .endif
    mov r10, rcx
    shr r10, 5
    mov r11, rdx
    mov eax, 32
.Lrow\@:
    mov rdx, r11
    mov rcx, r10
    .irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
    .if \n < (4-2*\prompt)*\batch
        vxorps zmm\n, zmm\n, zmm\n
    .endif
    .endr
.p2align 5
.Lloop\@:
    .if \compressed
        cmp byte ptr [r8], 0
        jne .Lliteral\@
        // Each dictionary index is a nibble. The other byte is verbatim.
        vmovdqa64 zmm28, [rsi]
        vmovdqa64 zmm25, [rsi+64]
        vmovdqa64 zmm26, [rsi+128]
        vpsrlw zmm29, zmm28, 4
#ifdef __AVX512VBMI__
        // The same 16 bytes fill all four lanes. VPERMB ignores bits 6-7,
        // and bits 4-5 select identical copies of the dictionary.
        vpermb zmm28, zmm28, zmm30
        vpermb zmm29, zmm29, zmm30
#else
        vpandd zmm28, zmm28, zmm31
        vpandd zmm29, zmm29, zmm31
        vpshufb zmm28, zmm30, zmm28
        vpshufb zmm29, zmm30, zmm29
#endif
        vpunpcklbw zmm24, zmm25, zmm28
        vpunpckhbw zmm25, zmm25, zmm28
        vpunpckhbw zmm27, zmm26, zmm29
        vpunpcklbw zmm26, zmm26, zmm29
        add rsi,192
.Lready\@:
        inc r8
    .elseif \mapped
        vmovdqu64 zmm24, [rsi]
        vmovdqu64 zmm25, [rsi+64]
        vmovdqu64 zmm26, [rsi+r9]
        vmovdqu64 zmm27, [rsi+r9+64]
        add rsi,128
    .else
        vmovdqa64 zmm24, [rsi]
        vmovdqa64 zmm25, [rsi+64]
        vmovdqa64 zmm26, [rsi+128]
        vmovdqa64 zmm27, [rsi+192]
        add rsi,256
    .endif
    .if \prompt
        .if \batch > 0
            madd zmm0,zmm0,zmm1,zmm1,0
        .endif
        .if \batch > 1
            madd zmm2,zmm2,zmm3,zmm3,1
        .endif
        .if \batch > 2
            madd zmm4,zmm4,zmm5,zmm5,2
        .endif
        .if \batch > 3
            madd zmm6,zmm6,zmm7,zmm7,3
        .endif
        .if \batch > 4
            madd zmm8,zmm8,zmm9,zmm9,4
        .endif
        .if \batch > 5
            madd zmm10,zmm10,zmm11,zmm11,5
        .endif
        .if \batch > 6
            madd zmm12,zmm12,zmm13,zmm13,6
        .endif
        .if \batch > 7
            madd zmm14,zmm14,zmm15,zmm15,7
        .endif
        .if \batch > 8
            madd zmm16,zmm16,zmm17,zmm17,8
        .endif
        .if \batch > 9
            madd zmm18,zmm18,zmm19,zmm19,9
        .endif
        .if \batch > 10
            madd zmm20,zmm20,zmm21,zmm21,10
        .endif
        .if \batch > 11
            madd zmm22,zmm22,zmm23,zmm23,11
        .endif
    .else
        madd zmm0,zmm1,zmm2,zmm3,0
        .if \batch >= 2
            madd zmm4,zmm5,zmm6,zmm7,1
        .endif
        .if \batch >= 3
            madd zmm8,zmm9,zmm10,zmm11,2
        .endif
        .if \batch >= 4
            madd zmm12,zmm13,zmm14,zmm15,3
        .endif
        .if \batch >= 5
            madd zmm16,zmm17,zmm18,zmm19,4
        .endif
        .if \batch >= 6
            madd zmm20,zmm21,zmm22,zmm23,5
        .endif
    .endif
    .if \mapped
        add rdx,r8
    .else
        add rdx,128*\batch
    .endif
    dec rcx
    jne .Lloop\@
    .if \prompt
        .if \batch > 0
            prompt_rows 0,1,0
        .endif
        .if \batch > 1
            prompt_rows 2,3,256
        .endif
        .if \batch > 2
            prompt_rows 4,5,512
        .endif
        .if \batch > 3
            prompt_rows 6,7,768
        .endif
        .if \batch > 4
            prompt_rows 8,9,1024
        .endif
        .if \batch > 5
            prompt_rows 10,11,1280
        .endif
        .if \batch > 6
            prompt_rows 12,13,1536
        .endif
        .if \batch > 7
            prompt_rows 14,15,1792
        .endif
        .if \batch > 8
            prompt_rows 16,17,2048
        .endif
        .if \batch > 9
            prompt_rows 18,19,2304
        .endif
        .if \batch > 10
            prompt_rows 20,21,2560
        .endif
        .if \batch > 11
            prompt_rows 22,23,2816
        .endif
    .else
        two_rows 0,1,2,3,0
        .if \batch >= 2
            two_rows 4,5,6,7,256
        .endif
        .if \batch >= 3
            two_rows 8,9,10,11,512
        .endif
        .if \batch >= 4
            two_rows 12,13,14,15,768
        .endif
        .if \batch >= 5
            two_rows 16,17,18,19,1024
        .endif
        .if \batch >= 6
            two_rows 20,21,22,23,1280
        .endif
    .endif
    .if \mapped
        add rsi,r9
    .endif
    add rdi,8
    dec eax
    jne .Lrow\@
    vzeroupper
    ret
    .if \compressed
.Lliteral\@:
        vmovdqa64 zmm24, [rsi]
        vmovdqa64 zmm25, [rsi+64]
        vmovdqa64 zmm26, [rsi+128]
        vmovdqa64 zmm27, [rsi+192]
        add rsi,256
        jmp .Lready\@
    .endif
.size \name,.-\name
.endm
.irp b,1,2,3,4,5,6
    tile bf_raw_\b,\b,0
    tile bf_dict_\b,\b,1
.endr
.irp b,1,2,3,4,5,6,7,8,9,10,11,12
    tile bf_prompt_raw_\b,\b,0,1
    tile bf_prompt_dict_\b,\b,1,1
.endr
// Keep madd, sum16 and the final adds identical, including NaN ordering.
tile bf_mapped,1,0,0,1
tile bf_prompt_mapped,1,0,1,1
.section .note.GNU-stack,"",@progbits
