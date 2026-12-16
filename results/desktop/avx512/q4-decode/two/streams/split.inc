// Include after dual.inc. Share its tables and preserve the exact
// product, header and reduction order. Each stream here owns rows/4
// consecutive weight rows. Their separation is constant for the strip.
.text
.macro dual_row acc,addr,i
    vshufi32x4 zmm20,zmm14,zmm14,\i*0x55
    vpermd zmm17,zmm31,[\addr+16]
    vpermd zmm19,zmm31,[\addr+80]
    vpshufb zmm21,zmm20,[rip+.Lq4r_s1]
    vpshufb zmm20,zmm20,[rip+.Lq4r_s0]
    vpandd zmm16,zmm17,zmm30
    vpandd zmm18,zmm19,zmm30
    vpsrld zmm17,zmm17,4
    vpsrld zmm19,zmm19,4
    vpandd zmm17,zmm17,zmm30
    vpandd zmm19,zmm19,zmm30
    // Four byte products never exceed 4*15*128 in magnitude, so the
    // signed narrowing below is exact for every Q8_K code.
    .irp reg,22,23,24,25,26,27,28,29
        vpxord zmm\reg,zmm\reg,zmm\reg
    .endr
    vpdpbusd zmm22,zmm16,zmm6
    vpdpbusd zmm23,zmm17,zmm7
    vpdpbusd zmm24,zmm18,zmm8
    vpdpbusd zmm25,zmm19,zmm9
    vpdpbusd zmm26,zmm16,zmm10
    vpdpbusd zmm27,zmm17,zmm11
    vpdpbusd zmm28,zmm18,zmm12
    vpdpbusd zmm29,zmm19,zmm13
    vpackssdw zmm22,zmm22,zmm23
    vpackssdw zmm24,zmm24,zmm25
    vpackssdw zmm26,zmm26,zmm27
    vpackssdw zmm28,zmm28,zmm29
    vpmaddwd zmm22,zmm22,zmm20
    vpmaddwd zmm26,zmm26,zmm20
    vpdpwssd zmm22,zmm24,zmm21
    vpdpwssd zmm26,zmm28,zmm21
    vshuff32x4 zmm17,zmm15,zmm15,\i*0x55
    vpunpcklqdq zmm16,zmm22,zmm26
    vpunpckhqdq zmm18,zmm22,zmm26
    vpaddd zmm16,zmm16,zmm18
    vcvtdq2ps zmm16,zmm16
    vfmadd231ps zmm\acc,zmm17,zmm16
.endm

// A hint is anchored at one 64-byte payload inside the future block.
// For the protected test, read its final byte using an ordinary load.
.macro split_hint op,addr,delta
#ifdef LLMCPU_DUAL_TOUCH
    cmp BYTE PTR [\addr+\delta+63],0
#else
    \op [\addr+\delta]
#endif
.endm

.macro split_kernel name,distance=0,op=prefetcht0
kernel \name,2,1
    kmovd k1,r10d
    kmovd k3,r10d
    mov ecx,ecx
    shr r10d,2
    imul r10,rcx
    imul r10,r10,144
    imul rcx,rcx,704
    add r9,rcx
    neg rcx
    kmovq k2,rcx
    mov eax,0x0f0f0f0f
    vpbroadcastd zmm30,eax
    vmovdqa64 zmm31,[rip+.Lq4r_weight]
    .if \distance
        // Ineligible widths and single groups enter the plain body.
        // All four variants have the same ABI, prologue and loop state.
        cmp rcx,-704*\distance
        jg .Lsplit_nohint
        kmovd eax,k1
        cmp eax,4
        je .Lsplit_nohint
    .else
.Lsplit_nohint:
    .endif
.Lsplit_group\@:
    .irp reg,0,1,2,3,4,5
        vxorps zmm\reg,zmm\reg,zmm\reg
    .endr
    lea rax,[r8+r10*2]
    kmovq rcx,k2
.p2align 5
.Lsplit_k\@:
    .if \distance
        // At least one more row in every stream, so lead <= blocks
        // never goes beyond that row, even for its last payload byte.
        .irp ptr,r8,r8+r10,rax,rax+r10
            split_hint \op,\ptr,144*\distance+16
            split_hint \op,\ptr,144*\distance+80
        .endr
    .endif
    // Decode all four headers together, one per 128-bit lane.
    vmovdqu xmm6,[r8]
    vinserti128 ymm6,ymm6,[r8+r10],1
    vmovdqu xmm7,[rax]
    vinserti128 ymm7,ymm7,[rax+r10],1
    vinserti64x4 zmm6,zmm6,ymm7,1
    vpshufd zmm14,zmm6,0xa5
    vpshufd zmm7,zmm6,0xff
    vpsrlvd zmm14,zmm14,[rip+.Lq4r_ab_shift]
    vpsrlvd zmm7,zmm7,[rip+.Lq4r_c_shift]
    vpandd zmm14,zmm14,[rip+.Lq4r_ab_mask]
    vpternlogd zmm14,zmm7,zmm30,0xf8
    vmovdqa64 zmm8,[rip+.Lq4r_first]
    vpermd zmm6,zmm8,zmm6
    vcvtph2ps ymm6,xmm6
    vmovdqa64 zmm8,[rip+.Ldual_d]
    vmovdqa64 zmm9,[rip+.Lq4f_dm]
    vpermd zmm8,zmm8,zmm6
    vpermd zmm9,zmm9,zmm6
    vbroadcastf32x4 zmm15,[r9+rcx+640]
    vmulps zmm15,zmm15,zmm8
    // One minimum chain per token, with four independent lanes per row.
    vpshufb zmm7,zmm14,[rip+.Lq4r_min]
    .irp t,0,1
        vbroadcasti32x4 zmm8,[r9+rcx+512+16*\t]
        vpmaddwd zmm8,zmm7,zmm8
        vmulps zmm10,zmm9,[r9+rcx+576+16*\t]{1to16}
        vcvtdq2ps zmm8,zmm8
        .if \t
            vfmadd231ps zmm5,zmm10,zmm8
        .else
            vfmadd231ps zmm4,zmm10,zmm8
        .endif
    .endr
    .irp reg,6,7,8,9,10,11,12,13
        vmovdqu64 zmm\reg,[r9+rcx+64*(\reg-6)]
    .endr
    dual_row 0,r8,0
    dual_row 1,r8+r10,1
    dual_row 2,rax,2
    dual_row 3,rax+r10,3
    add r8,144
    add rax,144
    add rcx,704
    jne .Lsplit_k\@

    // Reduce pairs four lanes apart, then two. Each 128-bit lane
    // now contains [A0,A1,B0,B1] for a single output row.
    vshuff32x4 zmm6,zmm0,zmm1,0x44
    vshuff32x4 zmm7,zmm0,zmm1,0xee
    vshuff32x4 zmm8,zmm2,zmm3,0x44
    vshuff32x4 zmm9,zmm2,zmm3,0xee
    vaddps zmm6,zmm7,zmm6
    vaddps zmm8,zmm9,zmm8
    vshuff32x4 zmm0,zmm6,zmm8,0x88
    vshuff32x4 zmm1,zmm6,zmm8,0xdd
    vaddps zmm0,zmm0,zmm1
    vshufps zmm2,zmm4,zmm5,0x44
    vshufps zmm3,zmm4,zmm5,0xee
    vaddps zmm2,zmm2,zmm3
    vshufps zmm4,zmm0,zmm2,0x88
    vshufps zmm5,zmm0,zmm2,0xdd
    vaddps zmm4,zmm4,zmm5
    vpshufd zmm5,zmm4,0x4e
    vaddps zmm4,zmm4,zmm5
    vmovdqa64 zmm5,[rip+.Ldual_ab]
    vpermd zmm4,zmm5,zmm4
    // The output pitch in bytes is (rows/4)*sizeof(float).
    kmovd ecx,k3
    lea rax,[rcx+rcx*2]
    vextractf128 xmm5,ymm4,1
    vmovss [rdx],xmm4
    vextractps [rdx+rcx],xmm4,1
    vextractps [rdx+rcx*2],xmm4,2
    vextractps [rdx+rax],xmm4,3
    vmovss [r11],xmm5
    vextractps [r11+rcx],xmm5,1
    vextractps [r11+rcx*2],xmm5,2
    vextractps [r11+rax],xmm5,3
    add rdx,4
    add r11,4
    // r8 already points at the next first-stream row.
    kmovd eax,k1
    sub eax,4
    kmovd k1,eax
    .if \distance
        // Finish the last group in the same plain loop. No branch
        // or address test is needed inside the hinted K loop.
        cmp eax,4
        je .Lsplit_nohint
        jmp .Lsplit_group\@
    .else
        jne .Lsplit_group\@
    .endif
end_kernel \name,1
.endm

split_kernel llmcpu_q4dual_split
split_kernel llmcpu_q4dual_t0_2,2,prefetcht0
split_kernel llmcpu_q4dual_t1_4,4,prefetcht1
split_kernel llmcpu_q4dual_t1_6,6,prefetcht1
.purgem split_kernel
.purgem split_hint
.purgem dual_row
