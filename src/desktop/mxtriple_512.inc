// Append after mxrows_512.inc in kquants_vl.S. Use the same mapped
// 17-byte MXFP4 blocks, E8M0 table and Win64/SysV register convention.
.text

// Load adjacent Q8_0 blocks without crossing their boundaries. Pair the
// matching four-byte groups from even and odd blocks in each qword.
.macro mxt_load t,h,i,j
    mov r9,[r8+16*\t]
    vmovdqu ymm\t,[r9+rax+2]
    vinserti64x4 zmm\t,zmm\t,[r9+rax+36],1
    vpminsb zmm31,zmm31,zmm\t
    vpermd zmm\t,zmm16,zmm\t
    vpinsrw xmm\h,xmm\h,[r9+rax],\i
    vpinsrw xmm\h,xmm\h,[r9+rax+34],\j
.endm

// The panel layout is [quartet][input][block parity]. Each pair of
// signed byte products by 12 fits in a signed word (magnitude <=3072).
// Negate and add pairs to cancel the nibble table's offset exactly.
.macro mxt_store q,a,b,mask
    vshufi64x2 zmm24,zmm\a,zmm\b,\mask
    vpmaddubsw zmm25,zmm17,zmm24
    vpmaddwd zmm25,zmm25,zmm18
    vmovdqu64 [rdx+64*\q],zmm24
    vmovdqu64 [rdx+512+64*\q],zmm25
.endm

// (block pairs, activation panel, eight scattered inputs)
// One 1088-byte packet per pair. Return nonzero for an exceptional
// signed -128 activation, which requires GGML's sign operation.
kernel llmcpu_mxt_x8,0
    vmovdqa64 zmm16,[rip+.Lmxt_interleave]
    mov eax,12
    vpbroadcastb zmm17,eax
    mov eax,-1
    vpbroadcastw zmm18,eax
    mov eax,128
    vpbroadcastb zmm19,eax
    vpxord zmm31,zmm31,zmm31
    xor eax,eax
.p2align 5
.Lmxt_x:
    vpxor xmm8,xmm8,xmm8
    vpxor xmm9,xmm9,xmm9
    mxt_load 0,8,0,1
    mxt_load 1,8,2,3
    mxt_load 2,8,4,5
    mxt_load 3,8,6,7
    mxt_load 4,9,0,1
    mxt_load 5,9,2,3
    mxt_load 6,9,4,5
    mxt_load 7,9,6,7
    vinserti128 ymm8,ymm8,xmm9,1
    vcvtph2ps zmm8,ymm8
    vmovups [rdx+1024],zmm8
    vpunpcklqdq zmm8,zmm0,zmm1
    vpunpckhqdq zmm9,zmm0,zmm1
    vpunpcklqdq zmm10,zmm2,zmm3
    vpunpckhqdq zmm11,zmm2,zmm3
    vpunpcklqdq zmm12,zmm4,zmm5
    vpunpckhqdq zmm13,zmm4,zmm5
    vpunpcklqdq zmm14,zmm6,zmm7
    vpunpckhqdq zmm15,zmm6,zmm7
    vshufi64x2 zmm0,zmm8,zmm10,0x88
    vshufi64x2 zmm1,zmm9,zmm11,0x88
    vshufi64x2 zmm2,zmm8,zmm10,0xdd
    vshufi64x2 zmm3,zmm9,zmm11,0xdd
    vshufi64x2 zmm4,zmm12,zmm14,0x88
    vshufi64x2 zmm5,zmm13,zmm15,0x88
    vshufi64x2 zmm6,zmm12,zmm14,0xdd
    vshufi64x2 zmm7,zmm13,zmm15,0xdd
    mxt_store 0,0,4,0x88
    mxt_store 1,1,5,0x88
    mxt_store 2,2,6,0x88
    mxt_store 3,3,7,0x88
    mxt_store 4,0,4,0xdd
    mxt_store 5,1,5,0xdd
    mxt_store 6,2,6,0xdd
    mxt_store 7,3,7,0xdd
    add rax,68
    add rdx,1088
    dec ecx
    jne .Lmxt_x
    vpcmpeqb k1,zmm31,zmm19
    kortestq k1,k1
    setne al
    movzx eax,al
end_kernel llmcpu_mxt_x8
.purgem mxt_load
.purgem mxt_store

// Decode the even and odd E2M1 bytes together. Transpose their
// quartets exactly as in the activation panel.
.macro mxt_pack row,addr
    vbroadcasti32x4 ymm0,[\addr+1]
    vbroadcasti32x4 ymm1,[\addr+18]
    vinserti64x4 zmm0,zmm0,ymm1,1
    vpsrlvw zmm0,zmm0,zmm17
    vpandd zmm0,zmm0,zmm18
    vpshufb zmm0,zmm19,zmm0
    vpermd zmm0,zmm16,zmm0
    vmovdqu64 [rdx+64*\row],zmm0
    movzx eax,BYTE PTR [\addr]
    vmovd xmm2,[r11+rax*4]
    movzx eax,BYTE PTR [\addr+17]
    vpinsrd xmm2,xmm2,[r11+rax*4],1
    vmovq [rdx+192+8*\row],xmm2
.endm

// (block pairs, weight packet, first row, row stride)
kernel llmcpu_mxt_w3,0,0
    lea r11,[rip+.Lmx_e8m0]
    vmovdqa64 zmm16,[rip+.Lmxt_interleave]
    vmovdqa64 zmm17,[rip+.Lmx_shift]
    vpbroadcastd zmm18,[rip+.Lmx_mask]
    vbroadcasti32x4 zmm19,[rip+.Lmx_lut]
.p2align 5
.Lmxt_w:
    mxt_pack 0,r8
    mxt_pack 1,r8+r9
    mxt_pack 2,r8+2*r9
    add r8,34
    add rdx,216
    dec ecx
    jne .Lmxt_w
end_kernel llmcpu_mxt_w3,0
.purgem mxt_pack

// One quartet for three output rows and eight inputs. Each dword
// keeps a separate even or odd chain for the entire inner dimension.
.macro mxt_quartet a,b,c
    vmovdqu64 zmm27,[r9+64*\a]
    vmovdqu64 zmm29,[r9+512+64*\a]
    vpbroadcastq zmm28,[r8+8*\a]
    vmovdqa64 zmm30,zmm29
    vpdpbusd zmm30,zmm28,zmm27
    vpbroadcastq zmm28,[r8+8*\b]
    vmovdqa64 zmm31,zmm29
    vpdpbusd zmm31,zmm28,zmm27
    vpbroadcastq zmm28,[r8+8*\c]
    vpdpbusd zmm29,zmm28,zmm27
    vcvtdq2ps zmm30,zmm30
    vcvtdq2ps zmm31,zmm31
    vcvtdq2ps zmm29,zmm29
    vfmadd231ps zmm\a,zmm24,zmm30
    vfmadd231ps zmm\b,zmm25,zmm31
    vfmadd231ps zmm\c,zmm26,zmm29
.endm

// Merge even with odd before reducing quartet indices at offsets 4,
// 2, 1 in that order. Each shuffle operates on two adjacent inputs.
.macro mxt_half a,b,e,f
    vshufps zmm24,zmm\a,zmm\e,0x88
    vshufps zmm25,zmm\a,zmm\e,0xdd
    vshufps zmm26,zmm\b,zmm\f,0x88
    vshufps zmm27,zmm\b,zmm\f,0xdd
    vaddps zmm24,zmm24,zmm25
    vaddps zmm26,zmm26,zmm27
    vshufps zmm28,zmm24,zmm26,0x44
    vshufps zmm29,zmm24,zmm26,0xee
    vaddps zmm\a,zmm28,zmm29
.endm
.macro mxt_sum off,a,b,c,d,e,f,g,h
    mxt_half \a,\b,\e,\f
    mxt_half \c,\d,\g,\h
    vaddps zmm\a,zmm\a,zmm\c
    vpermpd zmm\a,zmm31,zmm\a
    vextractf64x4 ymm24,zmm\a,1
    vaddps ymm\a,ymm\a,ymm24
    vmovups [rdx+\off],ymm\a
.endm

// (block pairs, three output rows of sixteen floats, packed W, packed X)
// Stream one activation panel and the packet, then rewind only W.
kernel llmcpu_mxt_dot,0
    mov r11d,ecx
    mov r10d,2
.Lmxt_panel:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
        vxorps zmm\i,zmm\i,zmm\i
    .endr
.p2align 5
.Lmxt_body:
    vmovups zmm27,[r9+1024]
    vpbroadcastq zmm24,[r8+192]
    vpbroadcastq zmm25,[r8+200]
    vpbroadcastq zmm26,[r8+208]
    vmulps zmm24,zmm24,zmm27
    vmulps zmm25,zmm25,zmm27
    vmulps zmm26,zmm26,zmm27
    mxt_quartet 0,8,16
    mxt_quartet 1,9,17
    mxt_quartet 2,10,18
    mxt_quartet 3,11,19
    mxt_quartet 4,12,20
    mxt_quartet 5,13,21
    mxt_quartet 6,14,22
    mxt_quartet 7,15,23
    add r8,216
    add r9,1088
    dec ecx
    jne .Lmxt_body
    vmovdqa64 zmm31,[rip+.Lmx_sort]
    mxt_sum 0,0,1,2,3,4,5,6,7
    mxt_sum 64,8,9,10,11,12,13,14,15
    mxt_sum 128,16,17,18,19,20,21,22,23
    dec r10d
    jz .Lmxt_end
    mov ecx,r11d
    imul eax,ecx,216
    sub r8,rax
    add rdx,32
    jmp .Lmxt_panel
.Lmxt_end:
end_kernel llmcpu_mxt_dot
.purgem mxt_quartet
.purgem mxt_half
.purgem mxt_sum

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lmxt_interleave: .long 0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15
