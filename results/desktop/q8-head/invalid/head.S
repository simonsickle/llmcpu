// Exact Q8_0 study, Linux x86-64 SysV. All positive dimensions, 64-byte aligned
// immutable weights. Activation record from llmcpu_prepare32(blocks,...,128).
// Group i holds rowwise bytes [4*i,4*i+4), 16 output rows per ZMM.
// 32-row slab, one 1088-byte block per K iteration, in increasing K order.
//   +0   FP16 deltas[32]
//   +64  unsigned bytes[2][8][16][4]  (2 x 16 rows, signed code XOR 128)
.intel_syntax noprefix
.text
.macro clear
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vxorps zmm\i,zmm\i,zmm\i
    .endr
.endm
// Each lane corresponds to a different row. Exact hsum_float_8 ordering.
.macro reduce
    vaddps zmm0,zmm4,zmm0
    vaddps zmm1,zmm5,zmm1
    vaddps zmm2,zmm6,zmm2
    vaddps zmm3,zmm7,zmm3
    vaddps zmm8,zmm12,zmm8
    vaddps zmm9,zmm13,zmm9
    vaddps zmm10,zmm14,zmm10
    vaddps zmm11,zmm15,zmm11
    vaddps zmm0,zmm0,zmm2
    vaddps zmm1,zmm1,zmm3
    vaddps zmm8,zmm8,zmm10
    vaddps zmm9,zmm9,zmm11
    vaddps zmm0,zmm0,zmm1
    vaddps zmm8,zmm8,zmm9
.endm

.macro group lo,hi,pair,half
    vmovdqa64 zmm22,[rdx+64+512*\half+64*\lo]
    vpbroadcastd zmm20,[rcx+32+4*\lo]
    .if \pair
        vpbroadcastd zmm21,[r8+32+4*\lo]
        vpdpbusd zmm20,zmm22,[rcx+4*\lo]{1to16}
        vpdpbusd zmm21,zmm22,[r8+4*\lo]{1to16}
    .else
        vmovdqa64 zmm23,[rdx+576+64*\lo]
        vmovdqa32 zmm21,zmm20
        vpdpbusd zmm20,zmm22,[rcx+4*\lo]{1to16}
        vpdpbusd zmm21,zmm23,[rcx+4*\lo]{1to16}
    .endif
    vcvtdq2ps zmm20,zmm20
    vcvtdq2ps zmm21,zmm21
    vfmadd231ps zmm\lo,zmm16,zmm20
    vfmadd231ps zmm\hi,zmm17,zmm21
.endm

.macro run pair=0,half=0
    mov eax,edi
    clear
    .p2align 5
.Lblock\@:
    vcvtph2ps zmm16,[rdx+32*\half]
    .if \pair
        vmulps zmm17,zmm16,[r8+64]{1to16}
    .else
        vcvtph2ps zmm17,[rdx+32]
        vmulps zmm17,zmm17,[rcx+64]{1to16}
    .endif
    vmulps zmm16,zmm16,[rcx+64]{1to16}
    group 0,8,\pair,\half
    group 1,9,\pair,\half
    group 2,10,\pair,\half
    group 3,11,\pair,\half
    group 4,12,\pair,\half
    group 5,13,\pair,\half
    group 6,14,\pair,\half
    group 7,15,\pair,\half
    add rdx,1088
    add rcx,96
    .if \pair
        add r8,96
    .endif
    dec eax
    jne .Lblock\@
    reduce
    vmovups [rsi+64*\half],zmm0
    .if \pair
        vmovups [rsi+r9+64*\half],zmm8
    .else
        vmovups [rsi+64],zmm8
    .endif
.endm

// (blocks, out, weights, input, count32)
.p2align 5
.globl head50_one
.type head50_one,@function
head50_one:
    mov r9,rcx
.Ltile:
    mov rcx,r9
    run
    add rsi,128
    dec r8d
    jne .Ltile
    vzeroupper
    ret
.size head50_one,.-head50_one

// (blocks, out, weights, input0, input1, output_stride_in_bytes)
// One 32-row tile. Share each loaded vector across two independent inputs.
// Each pass reads one half of every block and revisits just the scale line.
.p2align 5
.globl head50_pair
.type head50_pair,@function
head50_pair:
    run 1,0
    imul eax,edi,1088
    sub rdx,rax
    imul eax,edi,96
    sub rcx,rax
    sub r8,rax
    run 1,1
    vzeroupper
    ret
.size head50_pair,.-head50_pair
.section .note.GNU-stack,"",@progbits
