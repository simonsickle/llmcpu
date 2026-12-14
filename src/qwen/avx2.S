// System V AMD64, AVX2 + FMA3 + F16C. No AVX-512 register or opcode.
// One tile produces 64 outputs. X holds expanded BF16 odd/even pairs.
// For finite normal operands a BF16 product fits exactly in an FP32
// mantissa. Reproduce the high-then-low FMA sequence of VDPBF16PS.
.intel_syntax noprefix
.text

.macro accumulate a,off
    vpand ymm12,ymm11,ymm15
    vpslld ymm11,ymm11,16
    vfmadd231ps ymm\a,ymm12,[rdx+\off]
    vfmadd231ps ymm\a,ymm11,[rdx+\off+32]
.endm

.macro raw16 a,off,x
    vmovdqu ymm11,[rsi+\off]
    accumulate \a,\x
.endm

// A 32-byte code vector covers columns 0..15 and 32..47 of both rows
// or columns 16..31 and 48..63. Upper and lower nibbles share one load.
.macro decode half,a,b,c,d,x
    vmovdqu ymm8,[rsi+\half]
    vpand ymm9,ymm8,ymm14
    vpshufb ymm9,ymm13,ymm9
    vmovdqu ymm10,[rsi+64+\half]
    vpunpcklbw ymm11,ymm10,ymm9
    accumulate \a,\x
    vpunpckhbw ymm11,ymm10,ymm9
    accumulate \b,\x+128
    vpsrlw ymm8,ymm8,4
    vpand ymm9,ymm8,ymm14
    vpshufb ymm9,ymm13,ymm9
    vmovdqu ymm10,[rsi+128+\half]
    vpunpcklbw ymm11,ymm10,ymm9
    accumulate \c,\x
    vpunpckhbw ymm11,ymm10,ymm9
    accumulate \d,\x+128
.endm

.macro hsum16 a,b
    vaddps ymm\a,ymm\a,ymm\b
    vextractf128 xmm8,ymm\a,1
    vaddps xmm\a,xmm\a,xmm8
    vpermilps xmm8,xmm\a,0x4e
    vaddps xmm\a,xmm\a,xmm8
    vpermilps xmm8,xmm\a,0x55
    vaddss xmm\a,xmm\a,xmm8
.endm

.macro bf2 name, dict, prompt
.p2align 5
.globl \name
.type \name,@function
\name:
    mov eax,0xffff0000
    vmovd xmm15,eax
    vpbroadcastd ymm15,xmm15
    .if \dict
        mov eax,0x0f0f0f0f
        vmovd xmm14,eax
        vpbroadcastd ymm14,xmm14
        vbroadcasti128 ymm13,[r9]
    .endif
    mov r10,rcx
    shr r10,5
    mov r11,rdx
    mov eax,32
.Lrow\@:
    mov rdx,r11
    mov rcx,r10
    .irp i,0,1,2,3,4,5,6,7
        vxorps ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lchunk\@:
    .if \dict
        cmp byte ptr [r8],0
        jne .Llit\@
        .if \prompt
            decode 0,0,0,4,4,0
            decode 32,1,1,5,5,64
        .else
            decode 0,0,2,4,6,0
            decode 32,1,3,5,7,64
        .endif
        add rsi,192
        jmp .Lnext\@
    .endif
.Llit\@:
    raw16 0,0,0
    raw16 1,32,64
    raw16 4,128,0
    raw16 5,160,64
    .if \prompt
        raw16 0,64,128
        raw16 1,96,192
        raw16 4,192,128
        raw16 5,224,192
    .else
        raw16 2,64,128
        raw16 3,96,192
        raw16 6,192,128
        raw16 7,224,192
    .endif
    add rsi,256
.Lnext\@:
    .if \dict
        inc r8
    .endif
    add rdx,256
    dec rcx
    jne .Lchunk\@
    hsum16 0,1
    hsum16 4,5
    .if !\prompt
        hsum16 2,3
        hsum16 6,7
        vaddss xmm0,xmm0,xmm2
        vaddss xmm4,xmm4,xmm6
    .endif
    vmovss [rdi],xmm0
    vmovss [rdi+4],xmm4
    add rdi,8
    dec eax
    jne .Lrow\@
    vzeroupper
    ret
.size \name,.-\name
.endm
bf2 bf2_raw,0,0
bf2 bf2_dict,1,0
bf2 bf2_prompt_raw,0,1
bf2 bf2_prompt_dict,1,1
.section .note.GNU-stack,"",@progbits

// Q4 proposal dot for CPUs with 256-bit vector registers. The largest
// pair in the AVX2 path is 2*15*128, safely inside the signed 16-bit range.
// AVX-VNNI uses the VEX encoding. WSL may mask that extension.
.text
.macro qdot reg,src,act,kind
    .if \kind == 1
        {vex} vpdpbusd ymm\reg,ymm\src,ymm\act
    .elseif \kind == 2
        {evex} vpdpbusd ymm\reg,ymm\src,ymm\act
    .else
        vpmaddubsw ymm\src,ymm\src,ymm\act
        vpmaddwd ymm\src,ymm\src,ymm13
        vpaddd ymm\reg,ymm\reg,ymm\src
    .endif
.endm
.macro draft256 name,kind
.p2align 5
.globl \name
.type \name,@function
\name:
    push rbx
    mov rbx,rsi
    mov r11,rdx
    .if \kind == 1
        vmovss [rsp-36],xmm0
    .else
        vbroadcastss ymm15,xmm0
    .endif
    mov eax,0x0f0f0f0f
    vmovd xmm8,eax
    vpbroadcastd ymm8,xmm8
    mov eax,0x00010001
    vmovd xmm13,eax
    vpbroadcastd ymm13,xmm13
    xor r10d,r10d
    xor r9d,r9d
.Lstripe\@:
    mov rdx,r11
    mov rsi,rbx
    xor eax,eax
    .irp i,0,1,2,3
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    .if \kind == 1
        // One of the four FP32 partial sums lives in the SysV red zone
        // so both halves of each Q4 byte can share a single weight load.
        vmovups [rsp-32],ymm3
    .endif
.p2align 5
.Lgroup\@:
    vpbroadcastd ymm4,[rcx+4*rax]
    vmovdqa ymm5,ymm4
    vmovdqa ymm6,ymm4
    vmovdqa ymm7,ymm4
    .if \kind == 1
        // Accumulate high nibbles at 16x in four independent VNNI
        // chains. An arithmetic shift after the last stripe is exact:
        // the largest magnitude is 16*240*128, always divisible by 16.
        .irp i,11,12,13,14
            vpxor ymm\i,ymm\i,ymm\i
        .endr
        .irp q,0,1,2,3
            vpbroadcastd ymm9,[rdx+8*\q]
            vpbroadcastd ymm15,[rdx+8*\q+4]
            .irp i,4,5,6,7
                vmovdqu ymm10,[rsi+r10+128+256*\q+32*(\i-4)]
                vpand ymm3,ymm10,ymm8
                vpandn ymm10,ymm8,ymm10
                qdot \i,3,9,\kind
                .if \i == 4
                    qdot 11,10,15,\kind
                .elseif \i == 5
                    qdot 12,10,15,\kind
                .elseif \i == 6
                    qdot 13,10,15,\kind
                .else
                    qdot 14,10,15,\kind
                .endif
            .endr
        .endr
        .irp i,11,12,13,14
            vpsrad ymm\i,ymm\i,4
        .endr
        vpaddd ymm4,ymm4,ymm11
        vpaddd ymm5,ymm5,ymm12
        vpaddd ymm6,ymm6,ymm13
        vpaddd ymm7,ymm7,ymm14
    .else
        .irp q,0,1,2,3
            // The same eight activations feed all 32 rows in this stripe.
            // Keep both broadcasts live across the four dot-product chains.
            vpbroadcastd ymm9,[rdx+8*\q]
            vpbroadcastd ymm14,[rdx+8*\q+4]
            .irp i,4,5,6,7
                vmovdqu ymm10,[rsi+r10+128+256*\q+32*(\i-4)]
                vpand ymm11,ymm10,ymm8
                vpsrld ymm12,ymm10,4
                vpand ymm12,ymm12,ymm8
                qdot \i,11,9,\kind
                qdot \i,12,14,\kind
            .endr
        .endr
    .endif
    .irp i,4,5,6,7
        vcvtdq2ps ymm\i,ymm\i
    .endr
    vcvtph2ps ymm10,[rsi+r9]
    vcvtph2ps ymm11,[rsi+r9+16]
    vcvtph2ps ymm12,[rsi+r9+32]
    vcvtph2ps ymm14,[rsi+r9+48]
    vfmadd231ps ymm0,ymm4,ymm10
    vfmadd231ps ymm1,ymm5,ymm11
    vfmadd231ps ymm2,ymm6,ymm12
    .if \kind == 1
        vfmadd213ps ymm7,ymm14,[rsp-32]
        vmovups [rsp-32],ymm7
    .else
        vfmadd231ps ymm3,ymm7,ymm14
    .endif
    add rsi,1152
    add rdx,32
    inc rax
    cmp rax,r8
    jne .Lgroup\@
    .if \kind == 1
        vmovups ymm3,[rsp-32]
        vbroadcastss ymm15,[rsp-36]
    .endif
    .irp i,0,1,2,3
        vmulps ymm\i,ymm\i,ymm15
        vmovups [rdi+r10+32*\i],ymm\i
    .endr
    add r10,128
    add r9,64
    cmp r10,256
    jne .Lstripe\@
    pop rbx
    vzeroupper
    ret
.size \name,.-\name
.endm
draft256 dot_q4_avx2,0
draft256 dot_q4_avxvnni,1
#ifdef TEST_EVEX
draft256 dot_q4_vl,2
#endif
.section .note.GNU-stack,"",@progbits
