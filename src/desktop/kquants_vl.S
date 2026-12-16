// AVX-512VL can encode the same 256-bit dot products without AVX-VNNI.
// Assemble a separate object so the original object stays entirely VEX.
#define LLMCPU_VL
#define vex evex
#include "kquants.S"

// 512-bit Q4_Kx8. A 64-byte load now spans all eight rows, with two
// int32 lanes per row. Each qword of Q8_K is broadcast just once.
// The upper nibble stays scaled by 16 through all four byte dots.
.text
.macro q4_init
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm15,eax
.endm

.macro q4_codes pair,j
    vmovdqu64 zmm12,[r8+128+256*\pair+64*\j]
    vpandd zmm11,zmm15,zmm12
    vpandnd zmm12,zmm15,zmm12
.endm

.macro q4_dot lo,hi,ptr,step,pair,j
    vpbroadcastq zmm13,[\ptr+\step*(8*\pair+\j)]
    vpbroadcastq zmm14,[\ptr+\step*(8*\pair+\j+4)]
    vpdpbusd zmm\lo,zmm11,zmm13
    vpdpbusd zmm\hi,zmm12,zmm14
.endm

// VPMOVDW keeps rows 0..7 in order. Narrowing is exact, even for
// -128 activations: each lane contains at most 16*15*128 = 30720.
.macro q4_scales pair
    scale_fields 24*\pair
    vpermq ymm10,ymm8,0xdd
    vpshufb ymm8,ymm8,[rip+.Lrepeat_rows]
    vpshufb ymm10,ymm10,[rip+.Lmin_rows]
    vextracti128 xmm9,ymm8,1
    vpmovzxbw ymm8,xmm8
    vpmovzxbw ymm9,xmm9
.endm

.macro q4_scaled lo,hi,acc,first
    vpsrad zmm\hi,zmm\hi,4
    vpmovdw ymm\lo,zmm\lo
    vpmovdw ymm\hi,zmm\hi
    .if \first
        vpmaddwd ymm\acc,ymm\lo,ymm8
    .else
        vpdpwssd ymm\acc,ymm\lo,ymm8
    .endif
    vpdpwssd ymm\acc,ymm\hi,ymm9
.endm

// Accumulate products in the low 256 bits, minima in the high 256.
// The two chains meet once, after the last block, as in the AVX2 code.
.macro q4_float acc,mins,delta,dst
    vinserti64x4 zmm\acc,zmm\acc,ymm\mins,1
    vcvtdq2ps zmm\acc,zmm\acc
    vfmadd231ps zmm\dst,zmm\acc,zmm\delta
.endm

.macro q4_store reg,ptr
    vextractf64x4 ymm0,zmm\reg,1
    vsubps ymm0,ymm\reg,ymm0
    vmovups [\ptr],ymm0
.endm

kernel llmcpu_q4k_512,1
    mov r11,r9
    q4_init
.Lwide_tile:
    mov eax,ecx
    mov r9,r11
    vxorps zmm16,zmm16,zmm16
.p2align 5
.Lwide_block:
    vmovdqu xmm5,[r9+260]
    vphaddw xmm5,xmm5,[r9+276]
    vinserti128 ymm5,ymm5,xmm5,1
    .irp i,0,1,2,3
        vpxord zmm0,zmm0,zmm0
        vpxord zmm1,zmm1,zmm1
        .irp j,0,1,2,3
            q4_codes \i,\j
            q4_dot 0,1,r9+4,8,\i,\j
        .endr
        q4_scales \i
        vpshufd ymm4,ymm5,0x55*\i
        .if \i == 0
            vpmaddwd ymm3,ymm10,ymm4
        .else
            vpdpwssd ymm3,ymm10,ymm4
        .endif
        q4_scaled 0,1,2,(\i==0)
    .endr
    vcvtph2ps zmm4,[r8]
    vmulps zmm4,zmm4,[r9]{1to16}
    q4_float 2,3,4,16
    add r8,1152
    add r9,292
    dec eax
    jne .Lwide_block
    q4_store 16,rdx
    add rdx,32
    dec r10d
    jne .Lwide_tile
end_kernel llmcpu_q4k_512

// Dense prompt: four independent inputs, same 8 output rows. Keep all
// eight FP32 chains and their scale products in registers. GGML rounds
// after every 64 terms here, unlike routed experts and single tokens.
// A pair of tokens can share a ZMM accumulator: each 128-bit lane
// contains two rows for A, followed by those same two rows for B.
.macro q4_pack a,b,c,d
    vpsrad zmm\c,zmm\c,4
    vpsrad zmm\d,zmm\d,4
    vpackssdw zmm\a,zmm\a,zmm\b
    vpackssdw zmm\c,zmm\c,zmm\d
.endm
.macro q4_pair_init prep
    .irp t,16,17,18,19
        vxorps zmm\t,zmm\t,zmm\t
    .endr
    vmovdqa64 zmm28,[rip+.Ldup_rows]
    vmovdqa64 zmm29,[rip+.Lsort_rows]
    .if !\prep
        vmovdqa64 zmm30,[rip+.Ldelta_rows]
        vmovdqa64 zmm31,[rip+.Ldelta_rows+64]
    .endif
.endm
.macro q4_pair_deltas prep,header
    .if \prep
        vmovups ymm0,[\header]
        vmovups ymm1,[\header+32]
        vpermq zmm0,zmm28,zmm0
        vpermq zmm1,zmm28,zmm1
    .else
        vcvtph2ps zmm0,[r8]
        vpermq zmm1,zmm31,zmm0
        vpermq zmm0,zmm30,zmm0
    .endif
.endm
.macro q4_pair_scales i,prep,header
    .if \prep
        vmovdqu ymm8,[\header+64+96*\i]
        vmovdqu ymm9,[\header+96+96*\i]
        vmovdqu ymm10,[\header+128+96*\i]
    .else
        scales 24*\i
    .endif
    .irp t,8,9,10
        vpermq zmm\t,zmm28,zmm\t
    .endr
.endm
.macro q4_pairdot a,b,c,d,prod,mins,delta,mdelta,imm
    q4_pack \a,\b,\c,\d
    vpmaddwd zmm\a,zmm\a,zmm8
    vpshufd zmm\b,zmm11,\imm
    vpdpwssd zmm\a,zmm\c,zmm9
    vpmaddwd zmm\b,zmm\b,zmm10
    vcvtdq2ps zmm\a,zmm\a
    vcvtdq2ps zmm\b,zmm\b
    vfmadd231ps zmm\prod,zmm\a,zmm\delta
    vfmadd231ps zmm\mins,zmm\b,zmm\mdelta
.endm
.macro q4_store_pair prod,mins,ptr0,ptr1
    vsubps zmm\prod,zmm\prod,zmm\mins
    vpermq zmm\prod,zmm29,zmm\prod
    vmovups [\ptr0],ymm\prod
    .ifnb \ptr1
        vextractf64x4 [\ptr1],zmm\prod,1
    .endif
.endm
// Both variants use the same order. The prepared variant reads the
// existing 448-byte per-block header, in 0,1,4,5,2,3,6,7 order.
.macro q4_2x2 name,prep
kernel \name,2
    q4_init
    q4_pair_init \prep
    .if \prep
        mov r11,[r11+256]
    .endif
.p2align 5
.Lpair_quad\@:
    vbroadcastf32x4 zmm2,[r9]
    vpshufd zmm3,zmm2,0x50
    vpshufd zmm4,zmm2,0xfa
    q4_pair_deltas \prep,r11
    vmulps zmm20,zmm0,zmm3
    vmulps zmm21,zmm1,zmm3
    vmulps zmm22,zmm0,zmm4
    vmulps zmm23,zmm1,zmm4
    .irp i,0,1,2,3
        .irp t,0,1,2,3,4,5,6,7
            vpxord zmm\t,zmm\t,zmm\t
        .endr
        .irp j,0,1,2,3
            q4_codes \i,\j
            q4_dot 0,4,r9+16,32,\i,\j
            q4_dot 1,5,r9+24,32,\i,\j
            q4_dot 2,6,r9+32,32,\i,\j
            q4_dot 3,7,r9+40,32,\i,\j
        .endr
        q4_pair_scales \i,\prep,r11
        vmovdqu xmm11,[r9+1040+32*\i]
        vphaddw xmm11,xmm11,[r9+1056+32*\i]
        vshufi32x4 zmm11,zmm11,zmm11,0
        q4_pairdot 0,1,4,5,16,17,20,21,0x50
        q4_pairdot 2,3,6,7,18,19,22,23,0xfa
    .endr
    add r8,1152
    add r9,1168
    .if \prep
        add r11,448
    .endif
    dec ecx
    jne .Lpair_quad\@
    q4_store_pair 16,17,rdx,rdx+4*r10
    lea rdx,[rdx+8*r10]
    q4_store_pair 18,19,rdx,rdx+4*r10
end_kernel \name
.endm
q4_2x2 llmcpu_q4k_quad_512,0
q4_2x2 llmcpu_q4k_quad_512_prepared,1

// Routed inputs are separate Q8_K rows. Their outputs must have GEMV's
// rounding (one FMA per 256 terms). Pair up only the lanes, leaving
// individual feature sums, scales, and output addresses independent.
.macro routed_sums a,b,lo,hi
    vmovdqu xmm0,[\a+260]
    vphaddw xmm0,xmm0,[\a+276]
    .ifnb \b
        vmovdqu xmm1,[\b+260]
        vphaddw xmm1,xmm1,[\b+276]
    .else
        vpxor xmm1,xmm1,xmm1
    .endif
    vpunpckldq xmm2,xmm0,xmm1
    vpunpckhdq xmm3,xmm0,xmm1
    vshufi32x4 zmm\lo,zmm2,zmm2,0
    vshufi32x4 zmm\hi,zmm3,zmm3,0
.endm

.macro routed_pair a,b,c,d,prod,mins,lo,hi,i
    q4_pack \a,\b,\c,\d
    .if \i < 2
        vpshufd zmm\b,zmm\lo,0x50+0xaa*(\i%2)
    .else
        vpshufd zmm\b,zmm\hi,0x50+0xaa*(\i%2)
    .endif
    .if \i == 0
        vpmaddwd zmm\prod,zmm\a,zmm8
        vpmaddwd zmm\mins,zmm\b,zmm10
    .else
        vpdpwssd zmm\prod,zmm\a,zmm8
        vpdpwssd zmm\mins,zmm\b,zmm10
    .endif
    vpdpwssd zmm\prod,zmm\c,zmm9
.endm

.macro routed_fma p,m,prod,mins,a,b
    vbroadcastss zmm2,[\a]
    .ifnb \b
        vbroadcastss zmm3,[\b]
        vshufps zmm2,zmm2,zmm3,0
    .endif
    vmulps zmm3,zmm0,zmm2
    vmulps zmm4,zmm1,zmm2
    vcvtdq2ps zmm\p,zmm\p
    vcvtdq2ps zmm\m,zmm\m
    vfmadd231ps zmm\prod,zmm\p,zmm3
    vfmadd231ps zmm\mins,zmm\m,zmm4
.endm

.macro route_wide name,nt,prep=0
kernel \name,0
    q4_init
    q4_pair_init \prep
    .if \prep
        mov rax,[rdx+576]
    .else
        mov eax,ecx
    .endif
    mov r9,[rdx]
    mov rcx,[rdx+8]
    .if \nt >= 3
        mov r10,[rdx+16]
    .endif
    .if \nt == 4
        mov r11,[rdx+24]
    .endif
.p2align 5
.Lwide_route\@:
    routed_sums r9,rcx,24,25
    .if \nt == 4
        routed_sums r10,r11,26,27
    .elseif \nt == 3
        routed_sums r10,,26,27
    .endif
    .irp i,0,1,2,3
        .irp t,0,1,4,5
            vpxord zmm\t,zmm\t,zmm\t
        .endr
        .if \nt >= 3
            .irp t,2,3,6,7
                vpxord zmm\t,zmm\t,zmm\t
            .endr
        .endif
        .irp j,0,1,2,3
            q4_codes \i,\j
            q4_dot 0,4,r9+4,8,\i,\j
            q4_dot 1,5,rcx+4,8,\i,\j
            .if \nt >= 3
                q4_dot 2,6,r10+4,8,\i,\j
            .endif
            .if \nt == 4
                q4_dot 3,7,r11+4,8,\i,\j
            .endif
        .endr
        q4_pair_scales \i,\prep,rax
        routed_pair 0,1,4,5,20,21,24,25,\i
        .if \nt >= 3
            routed_pair 2,3,6,7,22,23,26,27,\i
        .endif
    .endr
    q4_pair_deltas \prep,rax
    routed_fma 20,21,16,17,r9,rcx
    .if \nt == 4
        routed_fma 22,23,18,19,r10,r11
        add r11,292
    .elseif \nt == 3
        routed_fma 22,23,18,19,r10,
    .endif
    .if \nt >= 3
        add r10,292
    .endif
    add r9,292
    add rcx,292
    add r8,1152
    .if \prep
        add rax,448
        cmp rax,[rdx+584]
    .else
        dec eax
    .endif
    jne .Lwide_route\@
    mov rax,[rdx+32]
    mov r8,[rdx+40]
    q4_store_pair 16,17,rax,r8
    .if \nt >= 3
        mov rax,[rdx+48]
        .if \nt == 4
            mov r8,[rdx+56]
            q4_store_pair 18,19,rax,r8
        .else
            q4_store_pair 18,19,rax,
        .endif
    .endif
end_kernel \name
.endm
route_wide llmcpu_q4k_route2_512,2
route_wide llmcpu_q4k_route3_512,3
route_wide llmcpu_q4k_route4_512,4
route_wide llmcpu_q4k_route4_512_prepared,4,1

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 5
.Lrepeat_rows:
    .rept 2
        .byte 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7
    .endr
.Lmin_rows:
    .irp r,0,1,2,3,4,5,6,7
        .byte \r,255,\r+8,255
    .endr

.p2align 6
.Ldup_rows:
    .quad 0,0,2,2,1,1,3,3
.Lsort_rows:
    .quad 0,2,4,6,1,3,5,7
.Ldelta_rows:
    .quad 0,0,1,1,2,2,3,3
    .quad 4,4,5,5,6,6,7,7

// Q6_K. Combine two adjacent groups of 32 at once. A 32-bit shift
// cannot move bits across a byte that survive the 0x30 and 0x0f masks.
// Each scale applies to eight pairs. Sum the two halves in integers
// *before* applying the per-lane -32 correction and the eight FP32 FMAs.
.text
.macro q6_constants
    vmovdqa64 zmm28,[rip+.Lleft]
    vmovdqa64 zmm29,[rip+.Lright]
    mov eax,0x30303030
    vpbroadcastd zmm30,eax
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm31,eax
    .irp t,24,25,26,27
        vmovdqa64 zmm\t,[rip+.Lgroups+64*(\t-24)]
    .endr
.endm

.macro q6_codes i,lo,hi,s0,s1,idx0,idx1
    vmovdqu64 zmm2,[r8+64*\i]
    vbroadcasti64x4 zmm3,[r8+128+32*\i]
    vpsllvd zmm\lo,zmm3,zmm28
    vpsrlvd zmm\hi,zmm3,zmm29
    vpandd zmm\lo,zmm\lo,zmm30
    vpandd zmm\hi,zmm\hi,zmm30
    vpternlogd zmm\lo,zmm2,zmm31,0xf8
    vpsrld zmm2,zmm2,4
    vpternlogd zmm\hi,zmm2,zmm31,0xf8
    vpermw zmm\s0,zmm\idx0,zmm1
    vpermw zmm\s1,zmm\idx1,zmm1
.endm

kernel llmcpu_q6k_512,0,0
    q6_constants
    vxorps ymm0,ymm0,ymm0
.p2align 5
.Lq6_block:
    vpmovsxbw ymm1,[r8+192]
    vpmaddwd ymm4,ymm1,[r9+260]
    vpslld ymm4,ymm4,5
    q6_codes 0,16,17,20,21,24,25
    q6_codes 1,18,19,22,23,26,27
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
    vfmadd231ps ymm0,ymm2,ymm3
    add r8,210
    add r9,292
    dec ecx
    jne .Lq6_block
    reduce8
end_kernel llmcpu_q6k_512,0

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lleft:
    .fill 8,4,4
    .fill 8,4,2
.Lright:
    .fill 8,4,0
    .fill 8,4,2
.Lgroups:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .fill 8,2,\i
    .endr

#include "fold6_512.inc"
#include "fold4_512.inc"
#include "rows_512.inc"
#include "q8tile_512.inc"
#include "q8k_quant_512.inc"
#include "q40raw_512.inc"

// EVEX-VL only. Three output rows by eight activations
// with independent four-product lanes. No 512-bit arithmetic or data move.
.text
.macro q40vl_lane a,b,c
    vmovdqa64 ymm27,[r9+32*\a]
    vpbroadcastd ymm28,[r8+96+4*\a]
    vpbroadcastd ymm29,[r8+128+4*\a]
    vpbroadcastd ymm30,[r8+160+4*\a]
    vpdpbusd ymm28,ymm27,[r8+4*\a]{1to8}
    vpdpbusd ymm29,ymm27,[r8+32+4*\a]{1to8}
    vpdpbusd ymm30,ymm27,[r8+64+4*\a]{1to8}
    vcvtdq2ps ymm28,ymm28
    vcvtdq2ps ymm29,ymm29
    vcvtdq2ps ymm30,ymm30
    vfmadd231ps ymm\a,ymm24,ymm28
    vfmadd231ps ymm\b,ymm25,ymm29
    vfmadd231ps ymm\c,ymm26,ymm30
.endm
.macro q40vl_reduce a,b,c,d,e,f,g,h,off
    vaddps ymm\a,ymm\e,ymm\a
    vaddps ymm\b,ymm\f,ymm\b
    vaddps ymm\c,ymm\g,ymm\c
    vaddps ymm\d,ymm\h,ymm\d
    vaddps ymm\a,ymm\a,ymm\c
    vaddps ymm\b,ymm\b,ymm\d
    vaddps ymm\a,ymm\a,ymm\b
    vmovaps [rdx+\off],ymm\a
.endm
kernel llmcpu_q40n_3x8_vl,2
    mov eax,ecx
    shl rax,32
    or r10,rax
.Lq40vl_group:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
        vxorps ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lq40vl_dot:
    vmovaps ymm27,[r9+256]
    vmulps ymm24,ymm27,[r8+192]{1to8}
    vmulps ymm25,ymm27,[r8+196]{1to8}
    vmulps ymm26,ymm27,[r8+200]{1to8}
    q40vl_lane 0,8,16
    q40vl_lane 1,9,17
    q40vl_lane 2,10,18
    q40vl_lane 3,11,19
    q40vl_lane 4,12,20
    q40vl_lane 5,13,21
    q40vl_lane 6,14,22
    q40vl_lane 7,15,23
    add r8,208
    add r9,288
    dec ecx
    jne .Lq40vl_dot
    q40vl_reduce 0,1,2,3,4,5,6,7,0
    q40vl_reduce 8,9,10,11,12,13,14,15,32
    q40vl_reduce 16,17,18,19,20,21,22,23,64
    dec r10
    test r10d,r10d
    jz .Lq40vl_done
    mov rcx,r10
    shr rcx,32
    imul eax,ecx,208
    sub r8,rax
    add rdx,r11
    jmp .Lq40vl_group
.Lq40vl_done:
end_kernel llmcpu_q40n_3x8_vl
.purgem q40vl_lane
.purgem q40vl_reduce

#include "q4packed_512.inc"
#include "q4raw_512.inc"
#include "q4rows_512.inc"
#include "q5four_512.inc"
#include "read_router_512.inc"
#include "mxfp4_512.inc"
#include "mxrows_512.inc"
#include "mxtriple_512.inc"
