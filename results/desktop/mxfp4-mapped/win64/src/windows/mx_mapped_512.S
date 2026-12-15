// System V and Windows x86-64. Input is unmodified GGML MXFP4x8.
// Each accumulator lane 2*r+t is one raw four-product group for row r.
// Keep even and odd blocks separate through the last FMA.
.intel_syntax noprefix

#ifdef _WIN32
// Windows passes four registers and one stack argument. Keep the inner
// loops identical on both ABIs. Preserve RSI, RDI and the low 128 bits
// of XMM6-XMM15, with the corresponding x64 unwind data.
.macro mx_enter name
.p2align 5
.globl \name
.seh_proc \name
\name:
    push rdi
    .seh_pushreg rdi
    push rsi
    .seh_pushreg rsi
    sub rsp,168
    .seh_stackalloc 168
    .irp i,6,7,8,9,10,11,12,13,14,15
        vmovaps [rsp+16*(\i-6)],xmm\i
        .seh_savexmm xmm\i,16*(\i-6)
    .endr
    .seh_endprologue
    mov edi,ecx
    mov rsi,rdx
    mov rdx,r8
    mov rcx,r9
    mov r8d,[rsp+224]
.endm

.macro mx_leave
    .irp i,6,7,8,9,10,11,12,13,14,15
        vmovaps xmm\i,[rsp+16*(\i-6)]
    .endr
    vzeroupper
    add rsp,168
    pop rsi
    pop rdi
    ret
.seh_endproc
.endm
#endif
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lsingle_duplicate: .long 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7
.Lsingle_values:    .byte 12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0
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

// void llmcpu_mx_mapped_single(int pairs, float *out, const void *w, const void *panel, int tiles)
#ifdef _WIN32
// A one-tile tail runs inside the dual-stream unwind frame.
.macro mx_tail
#else
.globl llmcpu_mx_mapped_single
.type llmcpu_mx_mapped_single,@function
.p2align 5
llmcpu_mx_mapped_single:
#endif
    mov r9,rcx
    mov eax,2
    vpbroadcastd ymm25,eax
    mov eax,1
    vpbroadcastd ymm26,eax
    mov eax,0x00200000
    vpbroadcastd ymm27,eax
    vmovdqa64 zmm28,[rip+.Lsingle_duplicate]
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm29,eax
    vbroadcasti32x4 zmm30,[rip+.Lsingle_values]
.p2align 5
.Lsingle_tile:
    mov r10d,edi
    mov rcx,r9
    .irp i,0,1,2,3,4,5,6,7
        vxorps zmm\i,zmm\i,zmm\i
    .endr
.p2align 5
.Lsingle_pair:
    mapped_scale 0,0
    mapped_group 8,0,0,2
    mapped_group 72,8,1,3
    mapped_scale 136,1
    mapped_group 144,32,4,6
    mapped_group 208,40,5,7
    add rdx,272
    add rcx,192
    dec r10d
    jnz .Lsingle_pair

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
    jnz .Lsingle_tile
#ifdef _WIN32
.endm
#else
    vzeroupper
    ret
.size llmcpu_mx_mapped_single,.-llmcpu_mx_mapped_single
#endif

// Same layouts as the singleton kernel. Two forward streams
// from the first and second halves share each activation broadcast.
// For an odd number of x8 tiles the original single kernel gets the tail.
.intel_syntax noprefix
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Ldual_dup: .long 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7
.Ldual_lut: .byte 12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0
.text

.macro scale reg,offset,parity,d
    vpmovzxbd ymm17,QWORD PTR [\reg+\offset]
    vpcmpud k1,ymm17,ymm25,1
    vpsubd ymm\d,ymm17,ymm26
    vpslld ymm\d,ymm\d,23
    vpsllvd ymm\d{k1},ymm27,ymm17
    vmulps ymm\d,ymm\d,DWORD PTR [rcx+128+4*\parity]{1to8}
    vpermps zmm\d,zmm28,zmm\d
.endm

.macro consume reg,wo,d,u,v,lo,hi
    vmovdqu64 zmm18,[\reg+\wo]
    vpandd zmm31,zmm18,zmm29
    vpsrld zmm18,zmm18,4
    vpandd zmm18,zmm18,zmm29
    vpshufb zmm31,zmm30,zmm31
    vpshufb zmm18,zmm30,zmm18
    vpdpbusd zmm\u,zmm31,zmm21
    vpdpbusd zmm\v,zmm18,zmm22
    vcvtdq2ps zmm\u,zmm\u
    vcvtdq2ps zmm\v,zmm\v
    vfmadd231ps zmm\lo,zmm\d,zmm\u
    vfmadd231ps zmm\hi,zmm\d,zmm\v
.endm

.macro group wo,ao,a,b,c,d
    vpbroadcastq zmm21,[rcx+\ao]
    vpbroadcastq zmm22,[rcx+16+\ao]
    vpbroadcastq zmm23,[rcx+64+\ao]
    vpbroadcastq zmm24,[rcx+80+\ao]
    vmovdqa64 zmm16,zmm23
    vmovdqa64 zmm17,zmm24
    consume rdx,\wo,19,16,17,\a,\b
    consume r11,\wo,20,23,24,\c,\d
.endm

.macro store dst,a,b,c,d,e,f,g,h
    vaddps zmm\a,zmm\a,zmm\e
    vaddps zmm\b,zmm\b,zmm\f
    vaddps zmm\c,zmm\c,zmm\g
    vaddps zmm\d,zmm\d,zmm\h
    vaddps zmm\a,zmm\a,zmm\c
    vaddps zmm\b,zmm\b,zmm\d
    vaddps zmm\a,zmm\a,zmm\b
    vextractf64x4 ymm\b,zmm\a,1
    vhaddps ymm\a,ymm\a,ymm\b
    vpermq ymm\a,ymm\a,0xd8
    vmovups [\dst],ymm\a
.endm

#ifdef _WIN32
mx_enter llmcpu_mx_mapped_dual
    cmp r8d,2
    jb .Lwin_single
#else
.globl llmcpu_mx_mapped_dual
.type llmcpu_mx_mapped_dual,@function
.p2align 5
llmcpu_mx_mapped_dual:
    cmp r8d,2
    jb llmcpu_mx_mapped_single
#endif
    mov r9,rcx
    mov eax,2
    vpbroadcastd ymm25,eax
    mov eax,1
    vpbroadcastd ymm26,eax
    mov eax,0x00200000
    vpbroadcastd ymm27,eax
    vmovdqa64 zmm28,[rip+.Ldual_dup]
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm29,eax
    vbroadcasti32x4 zmm30,[rip+.Ldual_lut]

    // floor(tiles/2) complete tiles per stream. Use wide offset math.
    mov eax,r8d
    shr eax,1
    mov r11d,edi
    imul r11,rax
    imul r11,r11,272
    add r11,rdx
    shl rax,5
    add rax,rsi
.p2align 5
.Ldual_pairTiles:
    mov r10d,edi
    mov rcx,r9
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vxorps zmm\i,zmm\i,zmm\i
    .endr
.p2align 5
.Ldual_pair:
    scale rdx,0,0,19
    scale r11,0,0,20
    group 8,0,0,2,8,10
    group 72,8,1,3,9,11
    scale rdx,136,1,19
    scale r11,136,1,20
    group 144,32,4,6,12,14
    group 208,40,5,7,13,15
    add rdx,272
    add r11,272
    add rcx,192
    dec r10d
    jnz .Ldual_pair

    store rsi,0,1,2,3,4,5,6,7
    store rax,8,9,10,11,12,13,14,15
    add rsi,32
    add rax,32
    sub r8d,2
    cmp r8d,2
    jae .Ldual_pairTiles
    test r8d,r8d
#ifdef _WIN32
    jz .Lwin_dual_done
    mov rcx,r9
    mov rsi,rax
    mov rdx,r11
.Lwin_single:
    mx_tail
.Lwin_dual_done:
    mx_leave
#else
    jnz .Ldual_tail
    vzeroupper
    ret
.Ldual_tail:
    mov rcx,r9
    mov rsi,rax
    mov rdx,r11
    jmp llmcpu_mx_mapped_single
.size llmcpu_mx_mapped_dual,.-llmcpu_mx_mapped_dual
#endif


// Several vectors sent to the same expert. Scales and integer dots are
// independent per query, while all columns share each exponent and code.
// The prepared panels for successive columns are adjacent in memory.
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Ltwo: .long 2,2,2,2,2,2,2,2
.Lone: .long 1,1,1,1,1,1,1,1
.Ltiny: .long 0x00200000,0x00200000,0x00200000,0x00200000
        .long 0x00200000,0x00200000,0x00200000,0x00200000
.text

.macro mx_exp n,off,parity
    vpmovzxbd ymm25,QWORD PTR [rdx+\off]
    .if \n == 2
        vpcmpud k1,ymm25,ymm16,1
        vpsubd ymm26,ymm25,ymm17
        vpslld ymm26,ymm26,23
        vpsllvd ymm26{k1},ymm18,ymm25
        vpermps zmm24,zmm19,zmm26
        vmulps zmm20,zmm24,DWORD PTR [rcx+128+4*\parity]{1to16}
        vmulps zmm21,zmm24,DWORD PTR [rcx+r11+128+4*\parity]{1to16}
    .else
        // 24 live accumulators. Free the scratch registers for payloads.
        vpcmpud k1,ymm25,YMMWORD PTR [rip+.Ltwo],1
        vpsubd ymm26,ymm25,YMMWORD PTR [rip+.Lone]
        vpslld ymm26,ymm26,23
        vmovdqa32 ymm27,[rip+.Ltiny]
        vpsllvd ymm26{k1},ymm27,ymm25
        vmovdqa64 zmm25,[rip+.Ldual_dup]
        vpermps zmm24,zmm25,zmm26
    .endif
.endm

.macro mx_one n,idx,ao,parity,lo,hi
    .if \n == 3
        .if \idx == 0
            vmulps zmm29,zmm24,DWORD PTR [rcx+128+4*\parity]{1to16}
        .else
            vmulps zmm29,zmm24,DWORD PTR [rcx+r11*\idx+128+4*\parity]{1to16}
        .endif
    .endif
    .if \idx == 0
        vpbroadcastq zmm27,[rcx+\ao]
        vpbroadcastq zmm28,[rcx+64+\ao]
    .else
        vpbroadcastq zmm27,[rcx+r11*\idx+\ao]
        vpbroadcastq zmm28,[rcx+r11*\idx+64+\ao]
    .endif
    vpdpbusd zmm28,zmm25,zmm27
    vcvtdq2ps zmm28,zmm28
    .if \n == 3
        vfmadd231ps zmm\lo,zmm29,zmm28
    .elseif \idx == 0
        vfmadd231ps zmm\lo,zmm20,zmm28
    .else
        vfmadd231ps zmm\lo,zmm21,zmm28
    .endif
    .if \idx == 0
        vpbroadcastq zmm27,[rcx+16+\ao]
        vpbroadcastq zmm28,[rcx+80+\ao]
    .else
        vpbroadcastq zmm27,[rcx+r11*\idx+16+\ao]
        vpbroadcastq zmm28,[rcx+r11*\idx+80+\ao]
    .endif
    vpdpbusd zmm28,zmm26,zmm27
    vcvtdq2ps zmm28,zmm28
    .if \n == 3
        vfmadd231ps zmm\hi,zmm29,zmm28
    .elseif \idx == 0
        vfmadd231ps zmm\hi,zmm20,zmm28
    .else
        vfmadd231ps zmm\hi,zmm21,zmm28
    .endif
.endm

.macro mx_codes n,wo,ao,parity,a,b,c,d,e,f
    vmovdqu64 zmm26,[rdx+\wo]
    vpandd zmm25,zmm26,zmm30
    vpsrld zmm26,zmm26,4
    vpandd zmm26,zmm26,zmm30
    vpshufb zmm25,zmm31,zmm25
    vpshufb zmm26,zmm31,zmm26
    mx_one \n,0,\ao,\parity,\a,\b
    mx_one \n,1,\ao,\parity,\c,\d
    .if \n == 3
        mx_one \n,2,\ao,\parity,\e,\f
    .endif
.endm

// (int pairs,float *const *dst,const void *w,const void *panel,int tiles)
.macro mx_multiple n,name
#ifdef _WIN32
    mx_enter \name
#else
.globl \name
.type \name,@function
.p2align 5
\name:
#endif
    mov rax,rcx
    mov r11d,edi
    imul r11,r11,192
    xor r9d,r9d
    mov r10d,0x0f0f0f0f
    vpbroadcastd zmm30,r10d
    vbroadcasti32x4 zmm31,[rip+.Ldual_lut]
    .if \n == 2
        vmovdqa32 ymm16,[rip+.Ltwo]
        vmovdqa32 ymm17,[rip+.Lone]
        vmovdqa32 ymm18,[rip+.Ltiny]
        vmovdqa64 zmm19,[rip+.Ldual_dup]
    .endif
.p2align 5
.Lmulti_tile\@:
    mov r10d,edi
    mov rcx,rax
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vxorps zmm\i,zmm\i,zmm\i
    .endr
    .if \n == 3
        .irp i,16,17,18,19,20,21,22,23
            vxorps zmm\i,zmm\i,zmm\i
        .endr
    .endif
.p2align 5
.Lmulti_pair\@:
    mx_exp \n,0,0
    mx_codes \n,8,0,0,0,2,8,10,16,18
    mx_codes \n,72,8,0,1,3,9,11,17,19
    mx_exp \n,136,1
    mx_codes \n,144,32,1,4,6,12,14,20,22
    mx_codes \n,208,40,1,5,7,13,15,21,23
    add rdx,272
    add rcx,192
    dec r10d
    jnz .Lmulti_pair\@
    mov r10,[rsi]
    add r10,r9
    store r10,0,1,2,3,4,5,6,7
    mov r10,[rsi+8]
    add r10,r9
    store r10,8,9,10,11,12,13,14,15
    .if \n == 3
        mov r10,[rsi+16]
        add r10,r9
        // VHADDPS has no EVEX form. Finish in the low register bank.
        vaddps zmm0,zmm16,zmm20
        vaddps zmm1,zmm17,zmm21
        vaddps zmm2,zmm18,zmm22
        vaddps zmm3,zmm19,zmm23
        vaddps zmm0,zmm0,zmm2
        vaddps zmm1,zmm1,zmm3
        vaddps zmm0,zmm0,zmm1
        vextractf64x4 ymm1,zmm0,1
        vhaddps ymm0,ymm0,ymm1
        vpermq ymm0,ymm0,0xd8
        vmovups [r10],ymm0
    .endif
    add r9,32
    dec r8d
    jnz .Lmulti_tile\@
#ifdef _WIN32
    mx_leave
#else
    vzeroupper
    ret
.size \name,.-\name
#endif
.endm

mx_multiple 2,llmcpu_mx_mapped_2
mx_multiple 3,llmcpu_mx_mapped_3
#ifndef _WIN32
.section .note.GNU-stack,"",@progbits
#endif
