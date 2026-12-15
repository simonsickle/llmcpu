// Q8_K activation quantization. Keep all 256 source values in registers.
// Return the number of remaining blocks, including the first exception.
.text
.macro q8k_peak op,a,b
    \op zmm\a,zmm\a,zmm\b
    vextracti64x4 ymm4,zmm\a,1
    \op ymm\a,ymm\a,ymm4
    vextracti128 xmm4,ymm\a,1
    \op xmm\a,xmm\a,xmm4
    vpshufd xmm4,xmm\a,0x4e
    \op xmm\a,xmm\a,xmm4
    vpshufd xmm4,xmm\a,0xb1
    \op xmm\a,xmm\a,xmm4
.endm
.macro q8k_encode a,b,c,d,off
    vpackssdw zmm\a,zmm\a,zmm\b
    vpackssdw zmm\c,zmm\c,zmm\d
    vpacksswb zmm\a,zmm\a,zmm\c
    vpermd zmm\c,zmm5,zmm\a
    vpxord zmm\b,zmm\b,zmm\b
    vpdpbusd zmm\b,zmm2,zmm\a
    vmovdqu64 [rdx+4+\off],zmm\c
.endm
kernel llmcpu_quant8k_512,0,0
    vmovdqa64 zmm5,[rip+.Lq8k_order]
.p2align 5
.Lq8k_block:
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        vmovdqu64 zmm\i,[r8+64*(\i-16)]
    .endr
    vpmaxsd zmm0,zmm16,zmm18
    vpmaxud zmm1,zmm16,zmm18
    vpmaxsd zmm2,zmm17,zmm19
    vpmaxud zmm3,zmm17,zmm19
    .irp i,20,22,24,26,28,30
        vpmaxsd zmm0,zmm0,zmm\i
        vpmaxud zmm1,zmm1,zmm\i
    .endr
    .irp i,21,23,25,27,29,31
        vpmaxsd zmm2,zmm2,zmm\i
        vpmaxud zmm3,zmm3,zmm\i
    .endr
    q8k_peak vpmaxsd,0,2
    q8k_peak vpmaxud,1,3
    vmovd eax,xmm0
    vmovd r9d,xmm1
    mov r10d,eax
    mov r11d,r9d
    and r10d,0x7fffffff
    and r11d,0x7fffffff
    cmp r10d,r11d
    cmovb eax,r9d
    cmovb r10d,r11d
    // Ordinary finite peaks in [2^-120, +infinity).
    lea r11d,[r10-0x03800000]
    cmp r11d,0x7c000000
    jae .Lq8k_small
    xor r9d,eax
    cmp r9d,0x80000000
    je .Lq8k_tie
.Lq8k_convert:
    vmovd xmm1,eax
    vmovss xmm0,[rip+.Lq8k_neg127]
    vdivss xmm0,xmm0,xmm1
    vmovss xmm1,[rip+.Lq8k_one]
    vdivss xmm1,xmm1,xmm0
    vbroadcastss zmm0,xmm0
    vmovss [rdx],xmm1
    mov eax,0x01010101
    vpbroadcastd zmm2,eax
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        vmulps zmm\i,zmm\i,zmm0
        vcvtps2dq zmm\i,zmm\i
    .endr
    q8k_encode 16,17,18,19,0
    q8k_encode 20,21,22,23,64
    q8k_encode 24,25,26,27,128
    q8k_encode 28,29,30,31,192
    // The unpermuted packs have 4-byte groups for each 16-code sum
    // in successive 128-bit lanes. Sum them before narrowing to words.
    vshufi32x4 zmm16,zmm17,zmm21,0x44
    vshufi32x4 zmm18,zmm17,zmm21,0xee
    vshufi32x4 zmm20,zmm25,zmm29,0x44
    vshufi32x4 zmm22,zmm25,zmm29,0xee
    vpaddd zmm16,zmm16,zmm18
    vpaddd zmm20,zmm20,zmm22
    vshufi32x4 zmm18,zmm16,zmm20,0x88
    vshufi32x4 zmm22,zmm16,zmm20,0xdd
    vpaddd zmm18,zmm18,zmm22
    vpmovdw [rdx+260],zmm18
.Lq8k_next:
    add r8,1024
    add rdx,292
    dec ecx
    jne .Lq8k_block
    jmp .Lq8k_return

.Lq8k_tie:
    // Resolve the sign from the first matching element.
    vpbroadcastd zmm4,r10d
    mov r11d,0x7fffffff
    vpbroadcastd zmm3,r11d
    xor r10d,r10d
.Lq8k_scan:
    vpandd zmm2,zmm3,[r8+r10]
    vpcmpeqd k1,zmm2,zmm4
    kmovw r9d,k1
    test r9d,r9d
    jne .Lq8k_found
    add r10d,64
    cmp r10d,1024
    jne .Lq8k_scan
    jmp .Lq8k_return
.Lq8k_found:
    bsf r9d,r9d
    lea r10,[r10+r9*4]
    mov eax,[r8+r10]
    jmp .Lq8k_convert

.Lq8k_small:
    test r10d,r10d
    jne .Lq8k_return
    // An all-zero block does not overwrite the old bsums.
    vpxord zmm0,zmm0,zmm0
    vmovss [rdx],xmm0
    .irp off,4,68,132,196
        vmovdqu64 [rdx+\off],zmm0
    .endr
    jmp .Lq8k_next
.Lq8k_return:
    mov eax,ecx
end_kernel llmcpu_quant8k_512,0
.purgem q8k_peak
.purgem q8k_encode
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 6
.Lq8k_order: .long 0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15
.Lq8k_neg127: .float -127.0
.Lq8k_one: .float 1.0
