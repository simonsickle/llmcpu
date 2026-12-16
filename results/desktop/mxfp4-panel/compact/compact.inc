// Included before mxrows_512.inc releases mxrows_weights and mxrows_sum.
// Keep the original 17-byte GGUF weight blocks, two output row streams,
// exponent conversion, FP32 accumulations and horizontal reduction.
.text

// (block pairs, workspace, scattered inputs, input count)
// Each pair stores the 64 Q8 codes of each input offset by 128, followed
// by a 64-byte record of two FP32 scales per input. As in the original
// path a single -128 activation rejects the entire strip before output.
kernel llmcpu_mxc_prepare,0,0
    mov r9d,r9d
    imul r10,r9,64
    lea r11,[rdx+r10]
    add r10,64
    mov eax,128
    vpbroadcastb zmm18,eax
    kxorq k2,k2,k2
    vmovd xmm19,r9d
.Lmxc_input:
    mov r9,[r8]
    mov eax,ecx
    vmovq xmm20,rdx
    vmovq xmm21,r11
.p2align 5
.Lmxc_pair:
    vmovdqu ymm0,[r9+2]
    vinserti64x4 zmm0,zmm0,[r9+36],1
    vpcmpeqb k1,zmm0,zmm18
    korq k2,k2,k1
    vpxord zmm0,zmm18,zmm0
    vpbroadcastw xmm2,[r9]
    vpblendw xmm2,xmm2,[r9+32],2
    vcvtph2ps xmm2,xmm2
    vmovdqu64 [rdx],zmm0
    vmovq [r11],xmm2
    add r9,68
    add rdx,r10
    add r11,r10
    dec eax
    jne .Lmxc_pair
    vmovq rdx,xmm20
    vmovq r11,xmm21
    add rdx,64
    add r11,8
    add r8,16
    vmovd eax,xmm19
    dec eax
    vmovd xmm19,eax
    jne .Lmxc_input
    kortestq k2,k2
    setne al
end_kernel llmcpu_mxc_prepare,0

// VPDPBUSD receives offset unsigned activations and signed weights.
// The correction register is disposable on the last input.
.macro mxc_dot a,b,c,d
    vpdpbusd zmm\c,zmm24,zmm16
    vpdpbusd zmm\d,zmm24,zmm17
    vmulps zmm30,zmm20,zmm26
    vcvtdq2ps zmm\c,zmm\c
    vfmadd231ps zmm\a,zmm30,zmm\c
    vmulps zmm30,zmm21,zmm26
    vcvtdq2ps zmm\d,zmm\d
    vfmadd231ps zmm\b,zmm30,zmm\d
.endm
.macro mxc_accum n,i,a,b
    vmovq xmm26,[r9+64*\n+8*\i]
    vpermps zmm26,zmm31,zmm26
    vmovdqu64 zmm24,[r9+64*\i]
    .if (\i+1)==\n
        mxc_dot \a,\b,18,19
    .else
        vmovdqa64 zmm25,zmm18
        vmovdqa64 zmm27,zmm19
        mxc_dot \a,\b,25,27
    .endif
.endm

.macro mxc_tile name,n
kernel \name,-1
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if \i<(\n+1)/2*4
            vxorps zmm\i,zmm\i,zmm\i
        .endif
    .endr
    lea r11,[rip+.Lmx_e8m0]
    mov eax,128
    vpbroadcastb zmm22,eax
    mov eax,-1
    vpbroadcastd zmm23,eax
    vpbroadcastd zmm28,[rip+.Lmx_mask]
    vbroadcasti32x4 zmm29,[rip+.Lmxc_signed]
    vmovdqa64 zmm31,[rip+.Lmx_perm]
.p2align 5
.Lmxc_body\@:
    vmovdqa64 zmm27,[rip+.Lmx_shift]
    mxrows_weights r8,16,20
    // For each pair of weight bytes |128*(w0+w1)| <= 3072.
    // Multiply the pair sums by -1 and add adjacent pairs. Each dword
    // starts at -128*sum(w0..w3), shared by all inputs on this row.
    vpmaddubsw zmm18,zmm22,zmm16
    mxrows_weights r8+r10,17,21
    vpmaddubsw zmm19,zmm22,zmm17
    vpmaddwd zmm18,zmm18,zmm23
    vpmaddwd zmm19,zmm19,zmm23
    mxc_accum \n,0,0,1
    mxc_accum \n,1,2,3
    mxc_accum \n,2,4,5
    mxc_accum \n,3,6,7
    mxc_accum \n,4,8,9
    .if \n>=6
        mxc_accum \n,5,10,11
    .endif
    .if \n>=7
        mxc_accum \n,6,12,13
    .endif
    .if \n>=8
        mxc_accum \n,7,14,15
    .endif
    add r9,64*\n+64
    add r8,34
    dec ecx
    jne .Lmxc_body\@
    vmovdqa64 zmm31,[rip+.Lmx_sort]
    mxrows_sum 0,0,1,2,3
    mxrows_sum 1,4,5,6,7
    mxrows_sum 2,8,9,10,11
    .if \n>=7
        mxrows_sum 3,12,13,14,15
    .endif
end_kernel \name
.endm
.irp n,5,6,7,8
    mxc_tile llmcpu_mxc_\n,\n
.endr
.purgem mxc_dot
.purgem mxc_accum
.purgem mxc_tile

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 4
.Lmxc_signed: .byte 0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12
.text
