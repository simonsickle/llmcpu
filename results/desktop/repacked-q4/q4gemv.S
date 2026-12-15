// Synthetic Linux/SysV study of GGML's CPU_REPACK Q4_Kx8 by Q8_K GEMV.
// Inputs: edi positive block count, rsi output, rdx packed, rcx Q8_K, r8d x8 tiles.
// Requires AVX-512F, BW, DQ, VL and VNNI. No VBMI or VEX VNNI instruction.
.intel_syntax noprefix
.section .rodata
.p2align 6
.Ld4_fields:
    .long 0,3,1,4,0,3,1,4,6,9,7,10,6,9,7,10
.Ld4_bits:
    .long 2,5,2,5,2,5,2,5,8,11,8,11,8,11,8,11
.Ld4_hshift:
    .rept 2
        .long 0,0,0,0,2,2,2,2
    .endr
.Ld4_lshift:
    .rept 2
        .long 32,32,32,32,0,0,4,4
    .endr
.Ld4_hmask:
    .rept 2
        .fill 4,4,0x3f3f3f3f
        .fill 4,4,0x30303030
    .endr
.Ld4_min:
    .rept 4
        .byte 8,128,12,128,9,128,13,128,10,128,14,128,11,128,15,128
    .endr
.Ld4_scales:
    .irp i,0,2,0,2
        .byte \i,128,\i+4,128,\i,128,\i+4,128,\i+1,128,\i+5,128,\i+1,128,\i+5,128
    .endr
.Ld4_sum0:
    .fill 8,4,0
    .fill 8,4,1
.Ld4_sum1:
    .fill 8,4,2
    .fill 8,4,3

.text
// Decode four 12-byte records in one register. Each 128-bit lane now has
// (scales g, scales g+1, mins g, mins g+1), four consecutive rows per field.
// The 16 bytes after the last record belong to the first weight stripe.
// All reads stay within the current 1152-byte block.
.macro d4_head w,off,h
    vmovdqu64 zmm14,[\w+32+\off]
    vpermd zmm\h,zmm19,zmm14
    vpermd zmm14,zmm20,zmm14
    vpsrlvd zmm\h,zmm\h,zmm21
    vpsrlvd zmm14,zmm14,zmm22
    vpandd zmm\h,zmm\h,zmm23
    vpternlogd zmm\h,zmm14,zmm24,0xf8
.endm

.macro d4_product w,off,lo,hi
    vmovdqu64 zmm14,[\w+\off]
    vpandd zmm15,zmm14,zmm25
    vpandnd zmm14,zmm25,zmm14
    vpdpbusd zmm\lo,zmm15,zmm12
    vpdpbusd zmm\hi,zmm14,zmm13
.endm

// Each dword holds at most 16 * 15 * 128 = 30720 after removing
// the high nibble's factor of 16. Keep the low dot in the low word
// and put the high dot into the high word via (dot * 16) << 12.
// Each result dword still corresponds to one half of a row.
.macro d4_fold lo,hi,h,acc,grp
    .if (\grp & 1) == 0
        vshufi64x2 zmm14,zmm\h,zmm\h,0x50
    .else
        vshufi64x2 zmm14,zmm\h,zmm\h,0xfa
    .endif
    vpslld zmm\hi,zmm\hi,12
    vpblendmw zmm\lo{k1},zmm\lo,zmm\hi
    vpshufb zmm14,zmm14,zmm27
    .if \grp == 0
        vpmaddwd zmm\acc,zmm14,zmm\lo
    .else
        vpdpwssd zmm\acc,zmm14,zmm\lo
    .endif
.endm

.macro d4_min h,acc,first
    vpshufb zmm14,zmm\h,zmm26
    .if \first
        vpmaddwd zmm\acc,zmm14,zmm30
    .else
        vpdpwssd zmm\acc,zmm14,zmm30
    .endif
.endm

// Combine both integer half-rows before conversion, just as the original
// kernel does. The separate scale and minimum floating accumulators run
// through every K block in ascending order. Worst-case full-row magnitude
// is 256 * 15 * 128 * 63 = 30,965,760. Fit is exact up to VCVTDQ2PS.
.macro d4_delta w,a,m,f
    vextracti64x4 ymm14,zmm\m,1
    vpsrlq zmm15,zmm\a,32
    vpaddd ymm\m,ymm\m,ymm14
    vpaddd zmm\a,zmm\a,zmm15
    vpmovqd ymm\a,zmm\a
    vcvtph2ps zmm15,[\w]
    vinserti64x4 zmm\a,zmm\a,ymm\m,1
    vmulps zmm15,zmm15,DWORD PTR [rcx]{1to16}
    vcvtdq2ps zmm\a,zmm\a
    vfmadd231ps zmm\f,zmm\a,zmm15
.endm

.macro d4_store p,f
    vextractf64x4 ymm0,zmm\f,1
    vsubps ymm0,ymm\f,ymm0
    vmovups [\p],ymm0
    add \p,32
.endm

.macro d4_kernel name,dual
.p2align 5
.globl \name
.type \name,@function
\name:
    push r12
    mov r12,rcx
    mov r11d,r8d
    .if \dual
        shr r11d,1
        jz .Ld4_tail\@
        mov eax,r11d
        shl rax,5
        lea r10,[rsi+rax]
        mov eax,r11d
        mov edi,edi
        imul rax,rdi
        imul rax,rax,1152
        lea r9,[rdx+rax]
    .endif
    mov eax,0xaaaaaaaa
    kmovd k1,eax
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm24,eax
    vmovdqa64 zmm25,zmm24
    vmovdqa64 zmm19,[rip+.Ld4_fields]
    vmovdqa64 zmm20,[rip+.Ld4_bits]
    vmovdqa64 zmm21,[rip+.Ld4_hshift]
    vmovdqa64 zmm22,[rip+.Ld4_lshift]
    vmovdqa64 zmm23,[rip+.Ld4_hmask]
    vmovdqa64 zmm26,[rip+.Ld4_min]
    vmovdqa64 zmm27,[rip+.Ld4_scales]
    vmovdqa64 zmm28,[rip+.Ld4_sum0]
    vmovdqa64 zmm29,[rip+.Ld4_sum1]
.Ld4_tile\@:
    mov eax,edi
    mov rcx,r12
    vpxord zmm8,zmm8,zmm8
    .if \dual
        vpxord zmm9,zmm9,zmm9
    .endif
.p2align 5
.Ld4_block\@:
    vmovdqu xmm12,[rcx+260]
    vphaddw xmm12,xmm12,[rcx+276]
    vmovdqa32 xmm18,xmm12
    .irp i,0,1,2,3
        .if (\i & 1) == 0
            d4_head rdx,24*\i,10
            .if \dual
                d4_head r9,24*\i,11
            .endif
            .if \i == 0
                vpermd zmm30,zmm28,zmm18
            .else
                vpermd zmm30,zmm29,zmm18
            .endif
            d4_min 10,6,(\i==0)
            .if \dual
                d4_min 11,7,(\i==0)
            .endif
        .endif
        vpxord zmm0,zmm0,zmm0
        vpxord zmm1,zmm1,zmm1
        .if \dual
            vpxord zmm2,zmm2,zmm2
            vpxord zmm3,zmm3,zmm3
        .endif
        .irp j,0,1,2,3
            vpbroadcastq zmm12,[rcx+4+64*\i+8*\j]
            vpbroadcastq zmm13,[rcx+36+64*\i+8*\j]
            d4_product rdx,128+256*\i+64*\j,0,1
            .if \dual
                d4_product r9,128+256*\i+64*\j,2,3
            .endif
        .endr
        d4_fold 0,1,10,4,\i
        .if \dual
            d4_fold 2,3,11,5,\i
        .endif
    .endr
    d4_delta rdx,4,6,8
    add rdx,1152
    .if \dual
        d4_delta r9,5,7,9
        add r9,1152
    .endif
    add rcx,292
    dec eax
    jnz .Ld4_block\@
    d4_store rsi,8
    .if \dual
        d4_store r10,9
    .endif
    dec r11d
    jnz .Ld4_tile\@
    .if \dual
        test r8d,1
        jz .Ld4_done\@
        mov rsi,r10
        mov rdx,r9
.Ld4_tail\@:
        mov rcx,r12
        mov r8d,1
        pop r12
        jmp d4_single
    .endif
.Ld4_done\@:
    pop r12
    vzeroupper
    ret
.size \name,.-\name
.endm
d4_kernel d4_single,0
d4_kernel d4_dual,1
.section .note.GNU-stack,"",@progbits
