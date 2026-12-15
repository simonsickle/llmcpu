// I/O prediction only. Width is positive and divisible by 64.
// Return sum(quantized input), or INT32_MIN for zero, subnormal or nonfinite input.
.text
kernel llmcpu_read_quant512,0,0
    xor eax,eax
    mov r10d,0x7fffffff
    vpbroadcastd zmm4,r10d
    vpxord zmm0,zmm0,zmm0
.Lread_peak:
    vpandd zmm1,zmm4,[r8+rax*4]
    vpmaxud zmm0,zmm0,zmm1
    add eax,16
    cmp eax,ecx
    jb .Lread_peak
    vextracti64x4 ymm1,zmm0,1
    vpmaxud ymm0,ymm0,ymm1
    vextracti128 xmm1,ymm0,1
    vpmaxud xmm0,xmm0,xmm1
    vpshufd xmm1,xmm0,0x4e
    vpmaxud xmm0,xmm0,xmm1
    vpshufd xmm1,xmm0,0xb1
    vpmaxud xmm0,xmm0,xmm1
    vmovd r10d,xmm0
    mov eax,0x80000000
    cmp r10d,0x00800000
    jb .Lread_done
    cmp r10d,0x7f800000
    jae .Lread_done
    vbroadcastss zmm0,xmm0
    mov r10d,0x42fe0000
    vpbroadcastd zmm3,r10d
    mov r10d,0x3f000000
    vpbroadcastd zmm5,r10d
    vpxord zmm16,zmm16,zmm16
    xor eax,eax
.Lread_quant:
    vmovups zmm1,[r8+rax*4]
    vpandnd zmm2,zmm4,zmm1
    vpord zmm2,zmm2,zmm5
    vdivps zmm1,zmm1,zmm0
    vmulps zmm1,zmm1,zmm3
    vaddps zmm1,zmm1,zmm2
    vcvttps2dq zmm1,zmm1
    vpaddd zmm16,zmm16,zmm1
    vpmovdb [rdx+rax],zmm1
    add eax,16
    cmp eax,ecx
    jb .Lread_quant
    vextracti64x4 ymm1,zmm16,1
    vpaddd ymm0,ymm1,ymm16
    vextracti128 xmm1,ymm0,1
    vpaddd xmm0,xmm0,xmm1
    vphaddd xmm0,xmm0,xmm0
    vphaddd xmm0,xmm0,xmm0
    vmovd eax,xmm0
.Lread_done:
end_kernel llmcpu_read_quant512,0

// Consecutive dwords contain four unsigned gate codes per expert.
// Four independent accumulators hide VNNI latency.
kernel llmcpu_read_dots512,1,0
.Lread_group:
    xor eax,eax
    .irp i,0,1,2,3
        vpxord zmm\i,zmm\i,zmm\i
    .endr
.p2align 5
.Lread_block:
    .irp i,0,1,2,3
        vmovdqu64 zmm4,[r8+64*\i]
        vpdpbusd zmm\i,zmm4,[r9+rax+4*\i]{1to16}
    .endr
    add r8,256
    add eax,16
    cmp eax,ecx
    jb .Lread_block
    vpaddd zmm0,zmm0,zmm1
    vpaddd zmm2,zmm2,zmm3
    vpaddd zmm0,zmm0,zmm2
    vmovdqu64 [rdx],zmm0
    add rdx,64
    dec r10d
    jne .Lread_group
end_kernel llmcpu_read_dots512,0
