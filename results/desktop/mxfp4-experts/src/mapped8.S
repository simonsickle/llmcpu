// Private SysV x86-64 proof. Input is unmodified GGML MXFP4x8.
// Each accumulator lane 2*r+t is one raw four-product group for row r.
// Keep even and odd blocks separate through the last FMA.
.intel_syntax noprefix
.section .rodata
.p2align 6
.Lduplicate: .long 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7
.Lvalues:    .byte 12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0
.text

.macro mapped_scale offset,parity
    vpmovzxbd ymm18,QWORD PTR [rdx+\offset]
    vpcmpud k1,ymm18,ymm25,1
    vpsubd ymm19,ymm18,ymm26
    vpslld ymm19,ymm19,23
    // e=0 -> 0x00200000, e=1 -> 0x00400000. e=255 remains finite.
    vpsllvd ymm19{k1},ymm27,ymm18
    vmulps ymm19,ymm19,DWORD PTR [rcx+128+4*\parity]{1to8}
    vpermps zmm19,zmm28,zmm19
.endm

.macro mapped_group wo,ao,lo,hi
    vmovdqu64 zmm10,[rdx+\wo]
    vpbroadcastq zmm11,[rcx+\ao]
    vpbroadcastq zmm12,[rcx+16+\ao]
    vpbroadcastq zmm13,[rcx+64+\ao]
    vpbroadcastq zmm14,[rcx+80+\ao]
    vpandd zmm15,zmm10,zmm29
    vpsrld zmm10,zmm10,4
    vpandd zmm10,zmm10,zmm29
    vpshufb zmm15,zmm30,zmm15
    vpshufb zmm10,zmm30,zmm10
    vpdpbusd zmm13,zmm15,zmm11
    vpdpbusd zmm14,zmm10,zmm12
    vcvtdq2ps zmm13,zmm13
    vcvtdq2ps zmm14,zmm14
    vfmadd231ps zmm\lo,zmm19,zmm13
    vfmadd231ps zmm\hi,zmm19,zmm14
.endm

// void oss47_mapped8(int pairs, float *out, const void *w, const void *panel, int tiles)
.globl oss47_mapped8
.type oss47_mapped8,@function
.p2align 5
oss47_mapped8:
    mov r9,rcx
    mov eax,2
    vpbroadcastd ymm25,eax
    mov eax,1
    vpbroadcastd ymm26,eax
    mov eax,0x00200000
    vpbroadcastd ymm27,eax
    vmovdqa64 zmm28,[rip+.Lduplicate]
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm29,eax
    vbroadcasti32x4 zmm30,[rip+.Lvalues]
.p2align 5
.Ltile:
    mov r10d,edi
    mov rcx,r9
    .irp i,0,1,2,3,4,5,6,7
        vxorps zmm\i,zmm\i,zmm\i
    .endr
.p2align 5
.Lpair:
    mapped_scale 0,0
    mapped_group 8,0,0,2
    mapped_group 72,8,1,3
    mapped_scale 136,1
    mapped_group 144,32,4,6
    mapped_group 208,40,5,7
    add rdx,272
    add rcx,192
    dec r10d
    jnz .Lpair

    vaddps zmm0,zmm0,zmm4
    vaddps zmm1,zmm1,zmm5
    vaddps zmm2,zmm2,zmm6
    vaddps zmm3,zmm3,zmm7
    // Raw hsum_float_8 adds g+4, then g+2 and finally g+1.
    vaddps zmm0,zmm0,zmm2
    vaddps zmm1,zmm1,zmm3
    vaddps zmm0,zmm0,zmm1
    vextractf64x4 ymm1,zmm0,1
    vhaddps ymm0,ymm0,ymm1
    vpermq ymm0,ymm0,0xd8
    vmovups [rsi],ymm0
    add rsi,32
    dec r8d
    jnz .Ltile
    vzeroupper
    ret
.size oss47_mapped8,.-oss47_mapped8
.section .note.GNU-stack,"",@progbits
