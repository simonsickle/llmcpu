// SysV proof. Same w and x layouts as mapped8.S. Two forward streams
// from the first and second halves share each activation broadcast.
// For an odd number of x8 tiles the original single kernel gets the tail.
.intel_syntax noprefix
.section .rodata
.p2align 6
.Ldup: .long 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7
.Llut: .byte 12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0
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

.globl oss47_mapped8
.type oss47_mapped8,@function
.p2align 5
oss47_mapped8:
    cmp r8d,2
    jb oss47_single
    mov r9,rcx
    mov eax,2
    vpbroadcastd ymm25,eax
    mov eax,1
    vpbroadcastd ymm26,eax
    mov eax,0x00200000
    vpbroadcastd ymm27,eax
    vmovdqa64 zmm28,[rip+.Ldup]
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm29,eax
    vbroadcasti32x4 zmm30,[rip+.Llut]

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
.LpairTiles:
    mov r10d,edi
    mov rcx,r9
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        vxorps zmm\i,zmm\i,zmm\i
    .endr
.p2align 5
.Lpair:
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
    jnz .Lpair

    store rsi,0,1,2,3,4,5,6,7
    store rax,8,9,10,11,12,13,14,15
    add rsi,32
    add rax,32
    sub r8d,2
    cmp r8d,2
    jae .LpairTiles
    test r8d,r8d
    jnz .Ltail
    vzeroupper
    ret
.Ltail:
    mov rcx,r9
    mov rsi,rax
    mov rdx,r11
    jmp oss47_single
.size oss47_mapped8,.-oss47_mapped8
.section .note.GNU-stack,"",@progbits
