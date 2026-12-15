// One 16-token X panel, eight four-byte lanes and a vector of scales.
.text
.macro q8t_load t,u,v,d,i,j
    mov r10,[r8+16*\t]
    mov r11,[r8+16*\u]
    vmovdqu ymm\v,[r10+rax+2]
    vinserti64x4 zmm\v,zmm\v,[r11+rax+2],1
    vpinsrw xmm\d,xmm\d,[r10+rax],\i
    vpinsrw xmm\d,xmm\d,[r11+rax],\j
    vpminsb zmm31,zmm31,zmm\v
    vpxord zmm\v,zmm\v,zmm30
.endm
.macro q8t_store lo,hi
    vshufi32x4 zmm16,zmm\lo,zmm\hi,0x88
    vshufi32x4 zmm17,zmm\lo,zmm\hi,0xdd
    vmovdqa64 [rdx+64*\lo],zmm16
    vmovdqa64 [rdx+64*\hi],zmm17
.endm
kernel llmcpu_q8t_x16,0
    mov eax,0x80808080
    vpbroadcastd zmm30,eax
    xor eax,eax
    vpxord zmm31,zmm31,zmm31
.Lq8t_x:
    vpxor xmm8,xmm8,xmm8
    vpxor xmm9,xmm9,xmm9
    q8t_load 0,4,0,8,0,4
    q8t_load 1,5,1,8,1,5
    q8t_load 2,6,2,8,2,6
    q8t_load 3,7,3,8,3,7
    q8t_load 8,12,4,9,0,4
    q8t_load 9,13,5,9,1,5
    q8t_load 10,14,6,9,2,6
    q8t_load 11,15,7,9,3,7
    vinserti128 ymm8,ymm8,xmm9,1
    vcvtph2ps zmm8,ymm8
    vmovaps [rdx+512],zmm8
    f6_interleave 0,1,2,3,16,17,18,19
    f6_interleave 4,5,6,7,20,21,22,23
    q8t_store 0,4
    q8t_store 1,5
    q8t_store 2,6
    q8t_store 3,7
    add rax,34
    add rdx,576
    dec ecx
    jne .Lq8t_x
    vpcmpeqb k1,zmm31,zmm30
    kortestq k1,k1
    setne al
    movzx eax,al
end_kernel llmcpu_q8t_x16

// Each signed quartet has an independent -128*sum(W) correction.
// 0x4b400000 represents 12582912 with unit spacing. Signed four-code
// dots stay within +/-65024 so the final subtraction recovers them
// exactly. The shifted X and signed W operands fit VPDPBUSD directly.
kernel llmcpu_q8t_w3,0,0
    mov eax,0x80808080
    vpbroadcastd zmm30,eax
    mov eax,0x4b400000
    vpbroadcastd zmm31,eax
.Lq8t_pack:
    vmovdqu8 ymm16,[r8+2]
    vinserti64x4 zmm16,zmm16,[r8+r9+2],1
    vmovdqu8 ymm17,[r8+2*r9+2]
    vpxord zmm18,zmm18,zmm18
    vpxord ymm19,ymm19,ymm19
    vpdpbusd zmm18,zmm30,zmm16
    {evex} vpdpbusd ymm19,ymm30,ymm17
    vmovd xmm0,[r8]
    vpinsrw xmm0,xmm0,[r8+r9],1
    vpinsrw xmm0,xmm0,[r8+2*r9],2
    vcvtph2ps xmm0,xmm0
    vpsubd zmm18,zmm31,zmm18
    vpsubd ymm19,ymm31,ymm19
    vmovdqu64 [rdx],zmm16
    vmovdqu64 [rdx+64],ymm17
    vmovdqu64 [rdx+96],zmm18
    vmovdqu64 [rdx+160],ymm19
    vmovups [rdx+192],xmm0
    add r8,34
    add rdx,208
    dec ecx
    jne .Lq8t_pack
end_kernel llmcpu_q8t_w3,0

.macro q8t_lane a,b,c
    vmovdqa64 zmm27,[r9+64*\a]
    vpbroadcastd zmm28,[r8+96+4*\a]
    vpbroadcastd zmm29,[r8+128+4*\a]
    vpbroadcastd zmm30,[r8+160+4*\a]
    vpdpbusd zmm28,zmm27,[r8+4*\a]{1to16}
    vpdpbusd zmm29,zmm27,[r8+32+4*\a]{1to16}
    vpdpbusd zmm30,zmm27,[r8+64+4*\a]{1to16}
    .irp i,28,29,30
        // An exact cancellation converts to +0 like VCVTDQ2PS even
        // when MXCSR selects downward rounding for the following FMA.
        vsubps zmm\i,zmm\i,zmm31,{rn-sae}
    .endr
    vfmadd231ps zmm\a,zmm28,zmm24
    vfmadd231ps zmm\b,zmm29,zmm25
    vfmadd231ps zmm\c,zmm30,zmm26
.endm
.macro q8t_reduce a,b,c,d,e,f,g,h,off
    vaddps zmm\a,zmm\e,zmm\a
    vaddps zmm\b,zmm\f,zmm\b
    vaddps zmm\c,zmm\g,zmm\c
    vaddps zmm\d,zmm\h,zmm\d
    vaddps zmm\a,zmm\a,zmm\c
    vaddps zmm\b,zmm\b,zmm\d
    vaddps zmm\a,zmm\a,zmm\b
    vmovaps [rdx+\off],zmm\a
.endm
// Blocks, score scratch, packed W, packed X, group count and score
// stride in bytes. Each register carries the same quartet of K codes
// across sixteen tokens. Sum the eight quartets only after the final
// K block and in GGML's original reduction order.
kernel llmcpu_q8t_3x16,2
    mov eax,ecx
    shl rax,32
    or r10,rax
    mov eax,0x4b400000
    vpbroadcastd zmm31,eax
.Lq8t_group:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
        vpxord zmm\i,zmm\i,zmm\i
    .endr
.p2align 5
.Lq8t_dot:
    vmovaps zmm27,[r9+512]
    vmulps zmm24,zmm27,[r8+192]{1to16}
    vmulps zmm25,zmm27,[r8+196]{1to16}
    vmulps zmm26,zmm27,[r8+200]{1to16}
    q8t_lane 0,8,16
    q8t_lane 1,9,17
    q8t_lane 2,10,18
    q8t_lane 3,11,19
    q8t_lane 4,12,20
    q8t_lane 5,13,21
    q8t_lane 6,14,22
    q8t_lane 7,15,23
    add r8,208
    add r9,576
    dec ecx
    jne .Lq8t_dot
    q8t_reduce 0,1,2,3,4,5,6,7,0
    q8t_reduce 8,9,10,11,12,13,14,15,64
    q8t_reduce 16,17,18,19,20,21,22,23,128
    dec r10
    test r10d,r10d
    jz .Lq8t_out
    mov rcx,r10
    shr rcx,32
    imul eax,ecx,208
    sub r8,rax
    add rdx,r11
    jmp .Lq8t_group
.Lq8t_out:
end_kernel llmcpu_q8t_3x16
