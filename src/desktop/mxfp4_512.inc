// MXFP4x8 × Q8_0. The repacked 136-byte block has eight E8M0
// exponents and two groups of eight rows of eight packed bytes.
// Each dword holds sixteen products. Adjacent dwords form one row.
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 4
.Lmx_e2m1:
    // Twice the E2M1 magnitudes. Both representations of zero map to 0.
    .byte 0,1,2,3,4,6,8,12,0,1,2,3,4,6,8,12
.text
.macro mx_init
    vbroadcasti32x4 zmm31,[rip+.Lmx_e2m1]
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    mov eax,0x08080808
    vpbroadcastd zmm21,eax
    vpxord zmm29,zmm29,zmm29
    mov eax,0x00010001
    vpbroadcastd ymm28,eax
    mov eax,2
    vpbroadcastd ymm27,eax
    mov eax,0x00200000
    vpbroadcastd ymm26,eax
    mov eax,1
    vpbroadcastd ymm25,eax
.endm
.macro mx_weight group,lo,hi,mlo,mhi
    vmovdqu64 zmm\hi,[r8+8+64*\group]
    // Sign bits 3 and 7 are independent of the magnitude lookup.
    vptestmb k\mlo,zmm\hi,zmm21
    vpmovb2m k\mhi,zmm\hi
    vpandd zmm\lo,zmm\hi,zmm30
    vpsrld zmm\hi,zmm\hi,4
    vpandd zmm\hi,zmm\hi,zmm30
    vpshufb zmm\lo,zmm31,zmm\lo
    vpshufb zmm\hi,zmm31,zmm\hi
.endm
.macro mx_decode
    // Bit construction avoids any floating-point rounding for the
    // two subnormal scales, 2^-128 and 2^-127, and for exponent 255.
    vpmovzxbd ymm24,QWORD PTR [r8]
    vpcmpud k5,ymm24,ymm27,1
    vpsubd ymm23,ymm24,ymm25
    vpslld ymm23,ymm23,23
    vpsllvd ymm23{k5},ymm26,ymm24
    mx_weight 0,0,2,1,3
    mx_weight 1,1,3,2,4
.endm
.macro mx_terms ptr,weight,mask
    vpbroadcastq zmm5,[\ptr+2+8*\weight]
    vpsubb zmm5{k\mask},zmm29,zmm5
    vpdpbusd zmm20,zmm\weight,zmm5
.endm
.macro mx_dot ptr,prod
    vpxord zmm20,zmm20,zmm20
    vpbroadcastw xmm4,[\ptr]
    vcvtph2ps ymm4,xmm4
    vmulps ymm4,ymm23,ymm4
    // Negate the activation in byte precision on negative weights.
    // For -128, wrapping to -128 matches the x86 PSIGNB reference.
    mx_terms \ptr,0,1
    mx_terms \ptr,1,2
    mx_terms \ptr,2,3
    mx_terms \ptr,3,4
    // A lane contains at most 16*12*128 = 24576 before narrowing.
    vpmovdw ymm20,zmm20
    vpmaddwd ymm20,ymm20,ymm28
    vcvtdq2ps ymm20,ymm20
    vfmadd231ps ymm\prod,ymm20,ymm4
    add \ptr,34
.endm

// Positive block count, destination, repacked weights, input, x8 tiles.
kernel llmcpu_mxfp4_512,1,0
    mx_init
    mov r11,r9
.Lmx_tile:
    mov eax,ecx
    mov r9,r11
    vxorps ymm16,ymm16,ymm16
.p2align 5
.Lmx_block:
    mx_decode
    mx_dot r9,16
    add r8,136
    dec eax
    jne .Lmx_block
    vmovups [rdx],ymm16
    add rdx,32
    dec r10d
    jne .Lmx_tile
end_kernel llmcpu_mxfp4_512,0

// Reuse the decoded weight bytes, sign masks and scales across up to
// four unrelated Q8_0 rows. Only the supplied addresses are touched.
.macro mx_route name,count
kernel \name,0,0
    mx_init
    mov eax,ecx
    mov r9,[rdx]
    mov rcx,[rdx+8]
    vxorps ymm16,ymm16,ymm16
    vxorps ymm17,ymm17,ymm17
    .if \count>=3
        mov r10,[rdx+16]
        vxorps ymm18,ymm18,ymm18
    .endif
    .if \count>=4
        mov r11,[rdx+24]
        vxorps ymm19,ymm19,ymm19
    .endif
.p2align 5
.Lmx_route\@:
    mx_decode
    mx_dot r9,16
    mx_dot rcx,17
    .if \count>=3
        mx_dot r10,18
    .endif
    .if \count>=4
        mx_dot r11,19
    .endif
    add r8,136
    dec eax
    jne .Lmx_route\@
    mov r9,[rdx+32]
    mov rcx,[rdx+40]
    vmovups [r9],ymm16
    vmovups [rcx],ymm17
    .if \count>=3
        mov r10,[rdx+48]
        vmovups [r10],ymm18
    .endif
    .if \count>=4
        mov r11,[rdx+56]
        vmovups [r11],ymm19
    .endif
end_kernel \name,0
.endm
mx_route llmcpu_mxfp4_route2_512,2
mx_route llmcpu_mxfp4_route3_512,3
mx_route llmcpu_mxfp4_route4_512,4
