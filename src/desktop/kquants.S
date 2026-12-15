// GGML's interleaved Q4_Kx8 and row-major Q6_K, both with Q8_K inputs.
// AVX2, FMA, F16C. Mark every function containing an integer dot with
// vnni_entry so AVX-512VL-only hosts reach its EVEX copy in kquants_vl.S.
// C++ checks CPU and OS support before calling any VNNI routine.
// Arguments: blocks per row, output, weights, activations, Q4 tile count.
// Keep the Win64 register assignment internally on both ABIs.
.intel_syntax noprefix
.text
#ifndef LLMCPU_VL
// Reusable sense barrier for this x86-64 CPU backend. Three aligned
// 32-bit words are on distinct cache lines. Only arrival needs a locked
// instruction. All producers publish before lock xadd, the last arrival
// resets the count before releasing waiters, and x86 orders loads after
// the observed generation change. No waiter can miss an entire generation
// because the next one needs its arrival as well.
.p2align 5
.globl llmcpu_barrier
#ifdef _WIN32
.seh_proc llmcpu_barrier
llmcpu_barrier:
    .seh_endprologue
#else
.type llmcpu_barrier,@function
llmcpu_barrier:
    mov r9d,ecx
    mov r8,rdx
    mov rdx,rsi
    mov rcx,rdi
#endif
    mov ecx,[rcx]
    and ecx,r9d
    cmp ecx,1
    jbe .Lbarrier_done
    mov eax,[r8]
    mov r9d,1
    lock xadd DWORD PTR [rdx],r9d
    inc r9d
    cmp ecx,r9d
    je .Lbarrier_release
.Lbarrier_wait:
    cmp [r8],eax
    jne .Lbarrier_done
    pause
    jmp .Lbarrier_wait
.Lbarrier_release:
    inc eax
    mov DWORD PTR [rdx],0
    mov [r8],eax
.Lbarrier_done:
    ret
#ifdef _WIN32
.seh_endproc
#else
.size llmcpu_barrier,.-llmcpu_barrier
#endif
#endif

// tiles=-1 loads only the fifth argument as a full-width pointer.
.macro kernel name, tiles, save=1, vnni=0
.p2align 5
.globl \name
#ifndef _WIN32
.type \name,@function
#endif
\name:
#if !defined(LLMCPU_VL) && !defined(LLMCPU_TEST_AVX2_ONLY)
    .if \vnni
        cmp BYTE PTR [rip+llmcpu_use_vl],0
        jne \name\()_vl
    .endif
#endif
#ifdef _WIN32
.seh_proc \name
    .if \tiles == 3 || \tiles == -1
        mov r10,[rsp+40]
    .elseif \tiles
        mov r10d,[rsp+40]
    .endif
    .if \tiles >= 2
        mov r11,[rsp+48]
    .endif
    .if \save
        sub rsp,168
        .seh_stackalloc 168
        .irp i,6,7,8,9,10,11,12,13,14,15
            .if \save == 1 || \i >= 12
                vmovaps [rsp+16*(\i-6)],xmm\i
                .seh_savexmm xmm\i,16*(\i-6)
            .endif
        .endr
    .endif
    .seh_endprologue
#else
    .if \tiles == 3 || \tiles == -1
        mov r10,r8
    .elseif \tiles
        mov r10d,r8d
    .endif
    .if \tiles >= 2
        mov r11,r9
    .endif
    mov r9,rcx
    mov r8,rdx
    mov rdx,rsi
    mov ecx,edi
#endif
.endm

.macro entry name, tiles, save=1, vnni=0
#ifdef LLMCPU_VL
    kernel \name\()_vl,\tiles,\save
#else
    kernel \name,\tiles,\save,\vnni
#endif
.endm

// One predictable branch per VNNI function, before any argument
// shuffling or stack allocation. No CPUID or dispatch in the dot loops.
.macro vnni_entry name, tiles, save=1
    entry \name,\tiles,\save,1
.endm

.macro end_kernel name, save=1
#ifdef _WIN32
    .if \save
        .irp i,6,7,8,9,10,11,12,13,14,15
            .if \save == 1 || \i >= 12
                vmovaps xmm\i,[rsp+16*(\i-6)]
            .endif
        .endr
    .endif
    vzeroupper
    .if \save
        add rsp,168
    .endif
    ret
.seh_endproc
#else
    vzeroupper
    ret
.size \name,.-\name
#endif
.endm

.macro finish name, save=1
#ifdef LLMCPU_VL
    end_kernel \name\()_vl,\save
#else
    end_kernel \name,\save
#endif
.endm

#ifndef LLMCPU_VL
// Touch exactly one byte at each specified page stride. A real byte load
// can establish a file-backed page mapping. A speculative prefetch need not.
// (positive number of steps, first address, byte stride)
entry llmcpu_touch,0,0
.p2align 4
.Lpage:
    movzx eax,byte ptr [rdx]
    add rdx,r8
    dec ecx
    jne .Lpage
finish llmcpu_touch,0

// A k-th order lower bound from disjoint residue classes. For k<=8
// retain eight independent maxima, otherwise sixteen. The minimum of
// those maxima cannot exceed the k-th largest score. Include unordered
// values in the second pass so the caller can fall back on NaNs.
// (positive multiple of 32, scores, room for 128 indices, k in 1..16)
.macro residue_candidates name,legal=0
entry \name,0,0
    vmovups ymm0,[rdx]
    vmovups ymm1,[rdx+32]
    vmovups ymm2,[rdx+64]
    vmovups ymm3,[rdx+96]
    mov r10d,32
    cmp ecx,r10d
    je .Ltop_reduce_\@
.p2align 5
.Ltop_max_\@:
    .irp i,0,1,2,3
        vmaxps ymm\i,ymm\i,[rdx+r10*4+32*\i]
    .endr
    add r10d,32
    cmp r10d,ecx
    jb .Ltop_max_\@
.Ltop_reduce_\@:
.if \legal
    // For grammar sampling keep 32 disjoint maxima. A qualifying
    // legal score dominates every entry omitted by the second pass.
    vminps ymm0,ymm0,ymm2
    vminps ymm1,ymm1,ymm3
    vminps ymm0,ymm0,ymm1
.else
    vmaxps ymm0,ymm0,ymm2
    vmaxps ymm1,ymm1,ymm3
    cmp r9d,8
    ja .Ltop_wide_\@
    vmaxps ymm0,ymm0,ymm1
    jmp .Ltop_min_\@
.Ltop_wide_\@:
    vminps ymm0,ymm0,ymm1
.Ltop_min_\@:
.endif
    vextractf128 xmm1,ymm0,1
    vminps xmm0,xmm0,xmm1
    vshufps xmm1,xmm0,xmm0,0x4e
    vminps xmm0,xmm0,xmm1
    vshufps xmm1,xmm0,xmm0,0xb1
    vminss xmm0,xmm0,xmm1
.if \legal
    // Negative infinity marks an illegal row. If a residue is empty
    // include *every* finite score, without collecting masked entries.
    mov eax,0xff7fffff
    vmovd xmm1,eax
    vmaxss xmm0,xmm0,xmm1
    vmovss [r9],xmm0
.endif
    vbroadcastss ymm0,xmm0
    xor eax,eax
    xor r10d,r10d
.p2align 5
.Ltop_find_\@:
    .irp i,1,2,3,4
        vcmpps ymm\i,ymm0,[rdx+r10*4+32*(\i-1)],0x1a
    .endr
    vorps ymm5,ymm1,ymm2
    vorps ymm5,ymm5,ymm3
    vorps ymm5,ymm5,ymm4
    vtestps ymm5,ymm5
    jz .Ltop_next_\@
    .irp i,1,2,3,4
        vmovmskps r11d,ymm\i
        test r11d,r11d
        jz .Ltop_skip_\@\i
.Ltop_gather_\@\i:
        cmp eax,128+128*\legal
        jae .Ltop_overflow_\@
        bsf r9d,r11d
        btr r11d,r9d
        lea r9d,[r9+r10+8*(\i-1)]
        mov [r8+rax*4],r9d
        inc eax
        test r11d,r11d
        jnz .Ltop_gather_\@\i
.Ltop_skip_\@\i:
    .endr
.Ltop_next_\@:
    add r10d,32
    cmp r10d,ecx
    jb .Ltop_find_\@
    jmp .Ltop_return_\@
.Ltop_overflow_\@:
    mov eax,-1
.Ltop_return_\@:
finish \name,0
.endm
residue_candidates llmcpu_top_candidates
// (aligned count, scores, 256 IDs, pointer to the inclusive cutoff)
residue_candidates llmcpu_legal_candidates,1
.purgem residue_candidates

// DSpark's recurrent transition uses GGML's last maximum, including
// exact ties. Find the maximum, then scan backwards only to its last
// occurrence. Return -1 for NaNs so the caller can replay scalar MAX
// semantics in input order. Neither pass reads past a partial vector.
entry llmcpu_last_max,0,0
    mov eax,-1
    test ecx,ecx
    jle .Llast_end
    vbroadcastss ymm0,[rdx]
    mov r10d,ecx
    xor r8d,r8d
    and r10d,-32
    jz .Llast_tail
    vmovaps ymm1,ymm0
    vmovaps ymm2,ymm0
    vmovaps ymm3,ymm0
    vxorps ymm4,ymm4,ymm4
.p2align 5
.Llast_body:
    .irp i,0,1,2,3
        vmovups ymm5,[rdx+r8*4+32*\i]
        vmaxps ymm\i,ymm\i,ymm5
        vcmpunordps ymm5,ymm5,ymm5
        vorps ymm4,ymm4,ymm5
    .endr
    add r8d,32
    cmp r8d,r10d
    jb .Llast_body
    vtestps ymm4,ymm4
    jnz .Llast_end
    vmaxps ymm0,ymm0,ymm1
    vmaxps ymm2,ymm2,ymm3
    vmaxps ymm0,ymm0,ymm2
    vextractf128 xmm1,ymm0,1
    vmaxps xmm0,xmm0,xmm1
    vshufps xmm1,xmm0,xmm0,0x4e
    vmaxps xmm0,xmm0,xmm1
    vshufps xmm1,xmm0,xmm0,0xb1
    vmaxss xmm0,xmm0,xmm1
    cmp r8d,ecx
    je .Llast_vectors
.Llast_tail:
    vmovss xmm1,[rdx+r8*4]
    vucomiss xmm1,xmm0
    jp .Llast_end
    vmaxss xmm0,xmm0,xmm1
    inc r8d
    cmp r8d,ecx
    jb .Llast_tail
.Llast_partial:
    dec r8d
    vucomiss xmm0,[rdx+r8*4]
    je .Llast_scalar_win
    cmp r8d,r10d
    ja .Llast_partial
.Llast_vectors:
    vbroadcastss ymm0,xmm0
.p2align 4
.Llast_reverse:
    test r8d,r8d
    jz .Llast_end
    sub r8d,8
    vcmpeqps ymm1,ymm0,[rdx+r8*4]
    vmovmskps r9d,ymm1
    test r9d,r9d
    jz .Llast_reverse
    bsr eax,r9d
    add eax,r8d
    jmp .Llast_end
.Llast_scalar_win:
    mov eax,r8d
.Llast_end:
finish llmcpu_last_max,0

// Temperature-zero decoding. The caller falls back to the ordinary chain
// for ties, NaNs and non-finite winners. First reduce independent maxima, then
// find *all* scores >= that maximum. Unordered comparisons catch NaNs.
// (number of vocabulary entries, FP32 logits) -> unique index or -1
entry llmcpu_unique_max,0,0
    mov eax,-1
    test ecx,ecx
    jle .Lmax_end
    vbroadcastss ymm0,[rdx]
    mov r10d,ecx
    xor r8d,r8d
    and r10d,-32
    jz .Lmax_check_tail
    vmovaps ymm1,ymm0
    vmovaps ymm2,ymm0
    vmovaps ymm3,ymm0
.p2align 5
.Lmax_scan:
    .irp i,0,1,2,3
        vmaxps ymm\i,ymm\i,[rdx+r8*4+32*\i]
    .endr
    add r8d,32
    cmp r8d,r10d
    jb .Lmax_scan
    vmaxps ymm0,ymm0,ymm1
    vmaxps ymm2,ymm2,ymm3
    vmaxps ymm0,ymm0,ymm2
    vextractf128 xmm1,ymm0,1
    vmaxps xmm0,xmm0,xmm1
    vshufps xmm1,xmm0,xmm0,0x4e
    vmaxps xmm0,xmm0,xmm1
    vshufps xmm1,xmm0,xmm0,0xb1
    vmaxss xmm0,xmm0,xmm1
.Lmax_check_tail:
    cmp r8d,ecx
    je .Lmax_index
.Lmax_tail:
    vmaxss xmm0,xmm0,[rdx+r8*4]
    inc r8d
    cmp r8d,ecx
    jb .Lmax_tail
.Lmax_index:
    vmovd r9d,xmm0
    and r9d,0x7fffffff
    cmp r9d,0x7f800000
    jae .Lmax_end
    vbroadcastss ymm0,xmm0
    xor r8d,r8d
    test r10d,r10d
    jz .Lmax_index_tail
.p2align 5
.Lmax_find:
    .irp i,1,2,3,4
        vcmpps ymm\i,ymm0,[rdx+r8*4+32*(\i-1)],0x1a
    .endr
    vorps ymm5,ymm1,ymm2
    vorps ymm4,ymm4,ymm3
    vorps ymm5,ymm5,ymm4
    vtestps ymm5,ymm5
    jne .Lmax_found
.Lmax_next:
    add r8d,32
    cmp r8d,r10d
    jb .Lmax_find
.Lmax_index_tail:
    cmp r8d,ecx
    jae .Lmax_end
    vucomiss xmm0,[rdx+r8*4]
    ja .Lmax_skip
    test eax,eax
    jns .Lmax_tied
    mov eax,r8d
.Lmax_skip:
    inc r8d
    jmp .Lmax_index_tail
.Lmax_found:
    test eax,eax
    jns .Lmax_tied
    // At most one group of 32 can have a unique winner. Re-read its
    // masks to avoid extracting any scalar indices in the common loop.
    xor r9d,r9d
    .irp i,0,1,2,3
        vcmpps ymm1,ymm0,[rdx+r8*4+32*\i],0x1a
        vmovmskps r11d,ymm1
        shl r11d,8*\i
        or r9d,r11d
    .endr
    lea r11d,[r9-1]
    test r11d,r9d
    jnz .Lmax_tied
    bsf eax,r9d
    add eax,r8d
    jmp .Lmax_next
.Lmax_tied:
    mov eax,-1
.Lmax_end:
finish llmcpu_unique_max,0

// Return the difference between the two largest logits, including
// ties. Only a scheduling hint for the next draft. Every lane maintains
// an ordered pair, so merging two lanes needs the larger runner-up and
// the smaller winner. Masked -inf entries contribute no finite evidence.
// (count, scores) -> gap, or -1 for an unavailable/invalid statistic.
.macro gap_lane best,second,off
    vmovups ymm8,[rdx+4*r8+\off]
    vcmpps ymm9,ymm8,ymm8,3
    vorps ymm15,ymm15,ymm9
    vminps ymm10,ymm\best,ymm8
    vmaxps ymm\best,ymm\best,ymm8
    vmaxps ymm\second,ymm\second,ymm10
.endm
.macro gap_merge a,b,c,d
    vminps ymm8,ymm\a,ymm\c
    vmaxps ymm\a,ymm\a,ymm\c
    vmaxps ymm\b,ymm\b,ymm\d
    vmaxps ymm\b,ymm\b,ymm8
.endm
entry llmcpu_score_gap,0
    cmp ecx,2
    jl .Lgap_none
    mov eax,0xff800000
    vmovd xmm0,eax
    vbroadcastss ymm0,xmm0
    vmovaps ymm1,ymm0
    xor r8d,r8d
    mov r9d,ecx
    and r9d,-32
    jz .Lgap_tail
    vmovaps ymm2,ymm0
    vmovaps ymm3,ymm0
    vmovaps ymm4,ymm0
    vmovaps ymm5,ymm0
    vmovaps ymm6,ymm0
    vmovaps ymm7,ymm0
    vxorps ymm15,ymm15,ymm15
.p2align 5
.Lgap_scan:
    gap_lane 0,1,0
    gap_lane 2,3,32
    gap_lane 4,5,64
    gap_lane 6,7,96
    add r8d,32
    cmp r8d,r9d
    jb .Lgap_scan
    vtestps ymm15,ymm15
    jnz .Lgap_none
    gap_merge 0,1,2,3
    gap_merge 4,5,6,7
    gap_merge 0,1,4,5
    vperm2f128 ymm2,ymm0,ymm0,1
    vperm2f128 ymm3,ymm1,ymm1,1
    gap_merge 0,1,2,3
    .irp mask,0x4e,0xb1
        vpshufd ymm2,ymm0,\mask
        vpshufd ymm3,ymm1,\mask
        gap_merge 0,1,2,3
    .endr
    cmp r8d,ecx
    je .Lgap_result
.Lgap_tail:
    vmovss xmm2,[rdx+4*r8]
    vucomiss xmm2,xmm2
    jp .Lgap_none
    vminss xmm3,xmm0,xmm2
    vmaxss xmm0,xmm0,xmm2
    vmaxss xmm1,xmm1,xmm3
    inc r8d
    cmp r8d,ecx
    jb .Lgap_tail
.Lgap_result:
    // Avoid subtracting infinities for empty or singleton shortlists.
    vmovd eax,xmm0
    and eax,0x7fffffff
    cmp eax,0x7f800000
    jae .Lgap_none
    vmovd eax,xmm1
    and eax,0x7fffffff
    cmp eax,0x7f800000
    jae .Lgap_none
    vsubss xmm0,xmm0,xmm1
    vmovd eax,xmm0
    and eax,0x7fffffff
    cmp eax,0x7f800000
    jb .Lgap_done
.Lgap_none:
    mov eax,0xbf800000
    vmovd xmm0,eax
.Lgap_done:
finish llmcpu_score_gap
.purgem gap_lane
.purgem gap_merge

// Compact eight decisions into consecutive relative row numbers. Four
// nonnegative radii per row, ordered as two independent norms, residual
// and projection. Transpose only after a packed multiply by the norms.
// (groups, output IDs, estimates, row radii, threshold + norms, offsets)
// Every group owns room for eight IDs even if the last group is empty.
entry llmcpu_screen_list,3
    vbroadcastss ymm14,[r10]
    vbroadcastf128 ymm13,[r10+4]
    vmovdqa ymm15,[rip+.Lscreen_weave]
    vmovdqa ymm12,[rip+.Lscreen_first]
    vmovdqa ymm11,[rip+.Lscreen_stride]
    vmovaps ymm10,[rip+.Lscreen_reject]
    xor eax,eax
.p2align 5
.Lscreen_list:
    vmulps ymm0,ymm13,[r9]
    vmulps ymm1,ymm13,[r9+32]
    vmulps ymm2,ymm13,[r9+64]
    vmulps ymm3,ymm13,[r9+96]
    vshufps ymm4,ymm0,ymm1,0x44
    vshufps ymm5,ymm0,ymm1,0xee
    vshufps ymm6,ymm2,ymm3,0x44
    vshufps ymm7,ymm2,ymm3,0xee
    vshufps ymm0,ymm4,ymm6,0x88
    vshufps ymm1,ymm4,ymm6,0xdd
    vshufps ymm2,ymm5,ymm7,0x88
    vshufps ymm3,ymm5,ymm7,0xdd
    // Match std::min(a,b) even for equal operands and unordered lanes.
    vminps ymm0,ymm1,ymm0
    vaddps ymm2,ymm2,ymm3
    vminps ymm0,ymm2,ymm0
    vpermd ymm0,ymm15,ymm0
    vaddps ymm0,ymm0,[r8]
    vcmpps ymm1,ymm0,ymm14,5
    vcmpps ymm2,ymm0,ymm10,0
    vorps ymm1,ymm1,ymm2
    vmovmskps r10d,ymm1
    vpmovzxbd ymm2,QWORD PTR [r11+r10*8]
    popcnt r10d,r10d
    vpaddd ymm2,ymm2,ymm12
    vpaddd ymm12,ymm12,ymm11
    vmovdqu [rdx+rax*4],ymm2
    add eax,r10d
    add r8,32
    add r9,128
    dec ecx
    jnz .Lscreen_list
finish llmcpu_screen_list

// Proposal discovery only. Transpose a flat vocabulary logically into
// 1024 columns, and hold one coarse winner per column in just 4 KiB.
// Map IEEE-754 bits to signed-order integers, reserving the low 10 bits
// for the page number. The proposal head recomputes real logits later.
// (pages of 1024 scores, column winners, original logits)
entry llmcpu_recent_pages,0,0
    vmovdqa ymm4,[rip+.Lrecent_score]
    vpxor ymm5,ymm5,ymm5
.p2align 4
.Lrecent_page:
    xor eax,eax
.p2align 5
.Lrecent_columns:
    .irp i,0,32
        vmovdqu ymm0,[r8+rax+\i]
        vpsrad ymm1,ymm0,31
        vpsrld ymm1,ymm1,1
        vpxor ymm0,ymm0,ymm1
        vpand ymm0,ymm0,ymm4
        vpor ymm0,ymm0,ymm5
        vpmaxsd ymm0,ymm0,[rdx+rax+\i]
        vmovdqu [rdx+rax+\i],ymm0
    .endr
    add eax,64
    cmp eax,4096
    jb .Lrecent_columns
    add r8,4096
    vpaddd ymm5,ymm5,[rip+.Lrecent_step]
    dec ecx
    jne .Lrecent_page
finish llmcpu_recent_pages,0
.p2align 5
.Lrecent_score: .fill 8,4,0xfffffc00
.Lrecent_step:  .fill 8,4,1
#endif

// Unbiasing equal FP32 values gives -0 under round-down, while
// converting the integer zero gives +0. Narrow vectors lack embedded
// rounding. Decline this preparation using the same nonzero return as
// for -128. The first word of the disposable panel is scratch here.
.macro check_unbias target
    vstmxcsr [rdx]
    mov eax,[rdx]
    and eax,0x6000
    cmp eax,0x2000
    je \target
.endm

// Q4_0x8 stores two signed nibbles per byte. Flip both sign bits to
// obtain unsigned codes in [0,15]. All eight outputs then share the
// same correction -8 * sum(x). An activation of -128 requires the
// original signed-byte behavior. Report it before writing any logits.
// (positive block count, 40-byte records, original Q8_0 activation)
vnni_entry llmcpu_prepare_q40,0,0
    check_unbias .Lq40_end
    vpxor ymm5,ymm5,ymm5
    mov eax,0x08080808
    vmovd xmm4,eax
    vpbroadcastd ymm4,xmm4
.p2align 5
.Lq40_input:
    vmovdqu ymm0,[r8+2]
    vpcmpeqb ymm1,ymm0,[rip+.Lflip]
    vpor ymm5,ymm5,ymm1
    vmovdqu [rdx],ymm0
    vpxor ymm1,ymm1,ymm1
    {vex} vpdpbusd ymm1,ymm4,ymm0
    vextracti128 xmm2,ymm1,1
    vpaddd xmm1,xmm1,xmm2
    vpshufd xmm2,xmm1,0x4e
    vpaddd xmm1,xmm1,xmm2
    vpshufd xmm2,xmm1,0xb1
    vpaddd xmm1,xmm1,xmm2
    vmovdqa xmm3,[rip+.Lmantissa_base]
    vpsubd xmm1,xmm3,xmm1
    vmovd [rdx+36],xmm1
    vpbroadcastw xmm2,[r8]
    vcvtph2ps xmm2,xmm2
    vmovss [rdx+32],xmm2
    add rdx,40
    add r8,34
    dec ecx
    jne .Lq40_input
    vpmovmskb eax,ymm5
.Lq40_end:
finish llmcpu_prepare_q40,0

// (positive block count, scores, Q4_0x8 weights, prepared input, tiles)
vnni_entry llmcpu_q40,1
    mov r11,r9
    mov eax,0x88888888
    vmovd xmm12,eax
    vpbroadcastd ymm12,xmm12
    vmovdqa ymm13,[rip+.Lnibbles]
    vpcmpeqw ymm14,ymm14,ymm14
    vpsrlw ymm14,ymm14,15
    vmovaps ymm15,[rip+.Lmantissa_base]
.Lq40_tile:
    mov r9,r11
    mov eax,ecx
    vxorps ymm0,ymm0,ymm0
.p2align 5
.Lq40_step:
    vpxor ymm1,ymm1,ymm1
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
    vpxor ymm4,ymm4,ymm4
    .irp j,0,1
        vpxor ymm5,ymm12,[r8+16+64*\j]
        vpxor ymm6,ymm12,[r8+48+64*\j]
        vpbroadcastq ymm7,[r9+8*\j]
        vpbroadcastq ymm8,[r9+16+8*\j]
        vpand ymm9,ymm13,ymm5
        vpand ymm10,ymm13,ymm6
        {vex} vpdpbusd ymm1,ymm9,ymm7
        {vex} vpdpbusd ymm2,ymm10,ymm7
        vpandn ymm5,ymm13,ymm5
        vpandn ymm6,ymm13,ymm6
        {vex} vpdpbusd ymm3,ymm5,ymm8
        {vex} vpdpbusd ymm4,ymm6,ymm8
    .endr
    vcvtph2ps ymm5,[r8]
    vpermq ymm5,ymm5,0xd8
    vbroadcastss ymm6,[r9+32]
    vmulps ymm5,ymm5,ymm6
    vpbroadcastd ymm7,[r9+36]
    // The high products are multiples of 16. Each half-row totals
    // at most 16*15*128 = 30720, so the signed pack is lossless.
    vpsrad ymm3,ymm3,4
    vpsrad ymm4,ymm4,4
    vpaddd ymm1,ymm1,ymm3
    vpaddd ymm2,ymm2,ymm4
    vpackssdw ymm1,ymm1,ymm2
    {vex} vpdpwssd ymm7,ymm1,ymm14
    vsubps ymm7,ymm7,ymm15
    vfmadd231ps ymm0,ymm7,ymm5
    add r8,144
    add r9,40
    dec eax
    jne .Lq40_step
    vpermq ymm0,ymm0,0xd8
    vmovups [rdx],ymm0
    add rdx,32
    dec r10d
    jne .Lq40_tile
finish llmcpu_q40

// A Q4_Kx8 tile keeps eight consecutive bytes of a row together. Broadcast
// one qword for rows 0..3 and 4..7. Low and high nibbles use different
// activations. Four independent dot chains reuse every weight load.
.macro stripe off
    vpbroadcastq ymm8,[r9+4+\off]
    vpbroadcastq ymm9,[r9+36+\off]
    vmovdqu ymm10,[r8+128+8*\off]
    vmovdqu ymm11,[r8+160+8*\off]
    vpand ymm14,ymm10,ymm12
    vpand ymm15,ymm11,ymm12
    {vex} vpdpbusd ymm4,ymm14,ymm8
    {vex} vpdpbusd ymm5,ymm15,ymm8
    vpandn ymm10,ymm12,ymm10
    vpandn ymm11,ymm12,ymm11
    {vex} vpdpbusd ymm6,ymm10,ymm9
    {vex} vpdpbusd ymm7,ymm11,ymm9
.endm

.macro scale_fields off
    // Two 12-byte scale records straddle the lane boundary. Load four
    // bytes early so each record stays inside one 128-bit lane. The
    // first load overlaps the FP16 deltas, the last the quantized bytes.
    vmovdqu ymm8,[r8+28+\off]
    vpshufb ymm9,ymm8,[rip+.Lscale_fields]
    vpshufb ymm8,ymm8,[rip+.Lscale_pairs]
    // Duplicate the packed fields and extract the two high bits for
    // neurons 4..7. A shift of 32 clears unused nibble lanes.
    vpsrlvd ymm9,ymm9,[rip+.Lscale_shift]
    vpsrlvd ymm8,ymm8,[rip+.Lnibble_shift]
    vpand ymm9,ymm9,[rip+.Lscale_mask]
    vpand ymm8,ymm8,[rip+.Lnibbles]
    vpor ymm8,ymm8,ymm9
.endm

.macro scales off
    scale_fields \off
    // Each half is now eight scales followed by eight minima. Assemble
    // adjacent minima in parallel with scale duplication. Both shuffles
    // use vpackssdw's neuron order 0,1,4,5,2,3,6,7.
    vpermq ymm10,ymm8,0xdd
    vpshufb ymm8,ymm8,[rip+.Lscale_repeat]
    vpshufb ymm10,ymm10,[rip+.Lminimum_words]
    vextracti128 xmm9,ymm8,1
    vpmovzxbw ymm8,xmm8
    vpmovzxbw ymm9,xmm9
.endm

// Reversible alternate Q4_Kx8 layout for GEMV. Four 6-bit fields
// (s0,m0,m1,s1) occupy exactly three bytes per neuron, in the lane
// order of vpackssdw. Read four bytes early to keep both 12-byte
// halves within one shuffle lane. The last load ends in this tile.
// Multiplying by 2^(16-shift) gives alternating >>6, >>4 in one op.
.macro scales_records off
    vmovdqu ymm11,[r8+28+\off]
    vpshufb ymm8,ymm11,[rip+.Lrecord_s0]
    vpshufb ymm9,ymm11,[rip+.Lrecord_s1]
    vpshufb ymm10,ymm11,[rip+.Lrecord_min]
    vpmulhuw ymm10,ymm10,[rip+.Lrecord_shifts]
    vpand ymm8,ymm8,[rip+.Lrecord_six]
    vpsrlw ymm9,ymm9,2
    vpand ymm10,ymm10,[rip+.Lrecord_six]
.endm

// (positive block count, destination, source). Keep the 16 half
// scales and all 1024 weight bytes within their original block.
.macro record_pack name,split
entry \name,0
    .if \split
        vmovdqa ymm15,[rip+.Lnibbles]
    .endif
.Lrecord_pack\@:
    vmovdqu ymm0,[r8]
    vmovdqu [rdx],ymm0
    .irp i,0,1,2,3
        scales 24*\i
        vpand ymm8,ymm8,[rip+.Lrecord_low]
        vpslld ymm9,ymm9,18
        vpslld ymm11,ymm10,6
        vpsrld ymm10,ymm10,4
        vpand ymm11,ymm11,[rip+.Lrecord_c]
        vpand ymm10,ymm10,[rip+.Lrecord_d]
        vpor ymm8,ymm8,ymm9
        vpor ymm10,ymm10,ymm11
        vpor ymm8,ymm8,ymm10
        vpshufb ymm8,ymm8,[rip+.Lrecord_drop]
        vmovdqu [rdx+32+24*\i],xmm8
        vextracti128 xmm9,ymm8,1
        vmovq [rdx+44+24*\i],xmm9
        vpextrd [rdx+52+24*\i],xmm9,2
    .endr
    .irp i,0,256,512,768
        .if \split
            .irp j,0,1,2,3
                vmovdqu ymm\j,[r8+128+\i+64*\j]
                vmovdqu ymm1\j,[r8+160+\i+64*\j]
            .endr
            // Swap the upper nibble of p with the lower nibble of q.
            // This involution puts rows j and j+4 in the same byte,
            // both multiplying exactly the same input coordinate.
            .irp j,0,1,2,3
                vpsrlw ymm8,ymm\j,4
                vpxor ymm8,ymm8,ymm1\j
                vpand ymm8,ymm8,ymm15
                vpsllw ymm9,ymm8,4
                vpxor ymm\j,ymm\j,ymm9
                vpxor ymm1\j,ymm1\j,ymm8
                vmovdqu [rdx+128+\i+64*\j],ymm\j
                vmovdqu [rdx+160+\i+64*\j],ymm1\j
            .endr
        .else
            .irp j,0,1,2,3,4,5,6,7
                vmovdqu ymm\j,[r8+128+\i+32*\j]
            .endr
            .irp j,0,1,2,3,4,5,6,7
                vmovdqu [rdx+128+\i+32*\j],ymm\j
            .endr
        .endif
    .endr
    add r8,1152
    add rdx,1152
    dec ecx
    jne .Lrecord_pack\@
finish \name
.endm
record_pack llmcpu_record_pack,0
record_pack llmcpu_split_pack,1

.macro split_stripe off
    vpbroadcastq ymm8,[r9+4+\off]
    vpbroadcastq ymm9,[r9+36+\off]
    vmovdqu ymm10,[r8+128+8*\off]
    vmovdqu ymm11,[r8+160+8*\off]
    vpand ymm14,ymm10,ymm12
    vpand ymm15,ymm11,ymm12
    {vex} vpdpbusd ymm5,ymm10,ymm8
    {vex} vpdpbusd ymm7,ymm11,ymm9
    {vex} vpdpbusd ymm4,ymm14,ymm8
    {vex} vpdpbusd ymm6,ymm15,ymm9
.endm

.macro subblock pair,records=0,split=0
    vpxor ymm4,ymm4,ymm4
    vpxor ymm5,ymm5,ymm5
    vpxor ymm6,ymm6,ymm6
    vpxor ymm7,ymm7,ymm7
    // Weight chunks advance by 256 bytes per pair, activations by 64.
    .irp j,0,8,16,24
        .if \split
            split_stripe \j
        .else
            stripe \j
        .endif
    .endr

    .if \split
        // P = L + 16*H. Accumulate P*x and L*x directly, using
        // one mask instead of two per vector. Subtraction recovers
        // 16*H*x exactly. |P*x| <= 16*255*128 per int32 lane.
        vpsubd ymm5,ymm5,ymm4
        vpsubd ymm7,ymm7,ymm6
        vpsrad ymm5,ymm5,4
    .else
        vpsrad ymm6,ymm6,4
    .endif
    vpsrad ymm7,ymm7,4
    // Each lane accumulated 16 products. 16*15*128 = 30720, so exact
    // narrowing is safe. Keep the resulting lane order through the FMAs.
    vpackssdw ymm4,ymm4,ymm5
    vpackssdw ymm6,ymm6,ymm7
    .if \records
        scales_records (24-256)*\pair
    .else
        scales (24-256)*\pair
    .endif
    vpshufd ymm11,ymm13,0x55*\pair
    {vex} vpdpwssd ymm3,ymm10,ymm11
    {vex} vpdpwssd ymm2,ymm4,ymm8
    {vex} vpdpwssd ymm2,ymm6,ymm9
    add r8,256
    add r9,64
.endm

.macro q4_gemv name,records,split=0
vnni_entry \name,1
    mov r11,r9
    mov eax,0x0f0f0f0f
    vmovd xmm12,eax
    vpbroadcastd ymm12,xmm12
.Ltile\@:
    mov r9,r11
    mov eax,ecx
    vxorps ymm0,ymm0,ymm0
    vxorps ymm1,ymm1,ymm1
.p2align 5
.Lblock4\@:
    vmovdqu xmm13,[r9+260]
    vphaddw xmm13,xmm13,[r9+276]
    vinserti128 ymm13,ymm13,xmm13,1
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
    .irp i,0,1,2,3
        subblock \i,\records,\split
    .endr
    // Match the original separate FMA chains, including the final subtraction.
    vbroadcastss ymm8,[r9-256]
    vcvtph2ps ymm9,[r8-1024]
    vpermq ymm9,ymm9,0xd8
    vcvtph2ps ymm10,[r8-1008]
    vpermq ymm10,ymm10,0xd8
    vmulps ymm9,ymm9,ymm8
    vmulps ymm10,ymm10,ymm8
    vcvtdq2ps ymm2,ymm2
    vcvtdq2ps ymm3,ymm3
    vfmadd231ps ymm0,ymm2,ymm9
    vfmadd231ps ymm1,ymm3,ymm10
    add r8,128
    add r9,36
    dec eax
    jne .Lblock4\@
    vsubps ymm0,ymm0,ymm1
    vpermq ymm0,ymm0,0xd8
    vmovups [rdx],ymm0
    add rdx,32
    dec r10d
    jne .Ltile\@
finish \name
.endm
q4_gemv llmcpu_q4k,0
q4_gemv llmcpu_q4k_records,1
q4_gemv llmcpu_q4k_split,1,1

// For paired tokens visiting the same expert, share activation broadcasts
// across all eight output rows. Mask the high nibbles in place.
.macro twin weight, a0, a1, b0, b1
    vpand ymm12,ymm14,[r8+128+\weight]
    vpand ymm13,ymm14,[r8+160+\weight]
    vpbroadcastq ymm15,[\a0]
    {vex} vpdpbusd ymm4,ymm12,ymm15
    {vex} vpdpbusd ymm5,ymm13,ymm15
    vpbroadcastq ymm15,[\a1]
    {vex} vpdpbusd ymm8,ymm12,ymm15
    {vex} vpdpbusd ymm9,ymm13,ymm15
    vpandn ymm12,ymm14,[r8+128+\weight]
    vpandn ymm13,ymm14,[r8+160+\weight]
    vpbroadcastq ymm15,[\b0]
    {vex} vpdpbusd ymm6,ymm12,ymm15
    {vex} vpdpbusd ymm7,ymm13,ymm15
    vpbroadcastq ymm15,[\b1]
    {vex} vpdpbusd ymm10,ymm12,ymm15
    {vex} vpdpbusd ymm11,ymm13,ymm15
.endm

.macro narrow_twin
    .irp i,6,7,10,11
        vpsrad ymm\i,ymm\i,4
    .endr
    vpackssdw ymm4,ymm4,ymm5
    vpackssdw ymm5,ymm6,ymm7
    vpackssdw ymm6,ymm8,ymm9
    vpackssdw ymm7,ymm10,ymm11
.endm

// Dense prefill. Decode the two sets of weight nibbles independently,
// broadcasting each to four input vectors before moving on. This shares
// the header decode over four tokens. The scratch holds FP32 partial sums
// in the original operation order, independently for each 8-row result.
.macro quad_part idx,high,step,p0,p1,p2,p3,a,b,c,d,e,f,g,h,count=4
    .irp reg,\a,\b,\c,\d,\e,\f
        vpxor ymm\reg,ymm\reg,ymm\reg
    .endr
    .if \count == 4
        vpxor ymm\g,ymm\g,ymm\g
        vpxor ymm\h,ymm\h,ymm\h
    .endif
    .irp j,0,1,2,3
        .if \high
            vpandn ymm12,ymm14,[r8+128+256*\idx+64*\j]
            vpandn ymm13,ymm14,[r8+160+256*\idx+64*\j]
        .else
            vpand ymm12,ymm14,[r8+128+256*\idx+64*\j]
            vpand ymm13,ymm14,[r8+160+256*\idx+64*\j]
        .endif
        vpbroadcastq ymm15,[\p0+\step*(8*\idx+4*\high+\j)]
        {vex} vpdpbusd ymm\a,ymm12,ymm15
        {vex} vpdpbusd ymm\b,ymm13,ymm15
        vpbroadcastq ymm15,[\p1+\step*(8*\idx+4*\high+\j)]
        {vex} vpdpbusd ymm\c,ymm12,ymm15
        {vex} vpdpbusd ymm\d,ymm13,ymm15
        vpbroadcastq ymm15,[\p2+\step*(8*\idx+4*\high+\j)]
        {vex} vpdpbusd ymm\e,ymm12,ymm15
        {vex} vpdpbusd ymm\f,ymm13,ymm15
        .if \count == 4
            vpbroadcastq ymm15,[\p3+\step*(8*\idx+4*\high+\j)]
            {vex} vpdpbusd ymm\g,ymm12,ymm15
            {vex} vpdpbusd ymm\h,ymm13,ymm15
        .endif
    .endr
    .if \high
        .irp reg,\a,\b,\c,\d,\e,\f
            vpsrad ymm\reg,ymm\reg,4
        .endr
        .if \count == 4
            vpsrad ymm\g,ymm\g,4
            vpsrad ymm\h,ymm\h,4
        .endif
    .endif
    vpackssdw ymm\a,ymm\a,ymm\b
    vpackssdw ymm\b,ymm\c,ymm\d
    vpackssdw ymm\c,ymm\e,ymm\f
    .if \count == 4
        vpackssdw ymm\d,ymm\g,ymm\h
    .endif
.endm

.macro quad_block idx,step,p0,p1,p2,p3,prepared,count=4,fold=0,part=quad_part
    \part \idx,0,\step,\p0,\p1,\p2,\p3,0,1,2,3,4,5,6,7,\count
    \part \idx,1,\step,\p0,\p1,\p2,\p3,4,5,6,7,8,9,10,11,\count
    .if \prepared
        vmovdqa ymm8,[rax+64+96*\idx]
        vmovdqa ymm9,[rax+96+96*\idx]
        .if !\fold
            vmovdqa ymm10,[rax+128+96*\idx]
        .endif
    .else
        scales 24*\idx
    .endif
.endm

// Unpack only the header of an eight-neuron tile. Preserve both the
// integer scales and both floating-point chains, in the same lane order.
// Reuse this scratch across groups of four tokens sharing the tile.
entry llmcpu_q4k_headers,0
.p2align 5
.Lheader:
    vcvtph2ps ymm8,[r8]
    vcvtph2ps ymm9,[r8+16]
    vpermq ymm8,ymm8,0xd8
    vpermq ymm9,ymm9,0xd8
    vmovaps [rdx],ymm8
    vmovaps [rdx+32],ymm9
    .irp i,0,1,2,3
        scales 24*\i
        vmovdqa [rdx+64+96*\i],ymm8
        vmovdqa [rdx+96+96*\i],ymm9
        vmovdqa [rdx+128+96*\i],ymm10
    .endr
    add r8,1152
    add rdx,448
    dec ecx
    jne .Lheader
finish llmcpu_q4k_headers

.macro quad_deltas prepared
    .if \prepared
        vmovaps ymm8,[rax]
        vmovaps ymm9,[rax+32]
    .else
        vcvtph2ps ymm8,[r8]
        vpermq ymm8,ymm8,0xd8
        vcvtph2ps ymm9,[r8+16]
        vpermq ymm9,ymm9,0xd8
    .endif
.endm

// The minimum correction covers two 32-code groups. Even at the
// extremes, 2*32*128*63 = 516096. Add it directly to the FP32 base
// encoding. The main scaled product has a larger range and still uses
// integer-to-float conversion. Both chains retain their own FP32 FMAs.
.macro quad_product lo,hi
    vpmaddwd ymm\lo,ymm\lo,ymm8
    {vex} vpdpwssd ymm\lo,ymm\hi,ymm9
    vpshufd ymm12,ymm11,0x55*\lo
    vmovdqa ymm\hi,ymm13
    {vex} vpdpwssd ymm\hi,ymm12,ymm10
.endm
.macro quad_fp lo,hi,delta,partial
    vbroadcastss ymm10,[\delta]
    vmulps ymm11,ymm8,ymm10
    vmulps ymm12,ymm9,ymm10
    vcvtdq2ps ymm\lo,ymm\lo
    vcvtdq2ps ymm\hi,ymm\hi
    vfmadd213ps ymm\lo,ymm11,[\partial+32*\lo]
    vfmadd213ps ymm\hi,ymm12,[\partial+32*\hi]
    vmovups [\partial+32*\lo],ymm\lo
    vmovups [\partial+32*\hi],ymm\hi
.endm

.macro dense_quad name,prepared
vnni_entry \name,2
    .if \prepared
        mov rax,[r11+256]
    .endif
    vxorps ymm0,ymm0,ymm0
    .irp j,0,1,2,3,4,5,6,7
        vmovups [r11+32*\j],ymm0
    .endr
    vmovdqa ymm14,[rip+.Lnibbles]
.p2align 5
.Lquad_block\@:
    // Four 64-value subgroups in one K block share both scale products.
    // Compute them once. Keep the two FP32 accumulations in their original
    // order, including the rounding after every subgroup.
    quad_deltas \prepared
    .irp t,0,1,2,3
        vbroadcastss ymm10,[r9+4*\t]
        vmulps ymm11,ymm8,ymm10
        vmulps ymm12,ymm9,ymm10
        vmovaps [r11+288+32*\t],ymm11
        vmovaps [r11+416+32*\t],ymm12
    .endr
    .irp i,0,1,2,3
        quad_block \i,32,r9+16,r9+24,r9+32,r9+40,\prepared
        vmovdqu xmm11,[r9+1040+32*\i]
        vphaddw xmm11,xmm11,[r9+1056+32*\i]
        vinserti128 ymm11,ymm11,xmm11,1
        vmovdqa ymm13,[rip+.Lmantissa_base]
        quad_product 0,4
        quad_product 1,5
        quad_product 2,6
        quad_product 3,7
        .irp t,0,1,2,3,4,5,6,7
            .if \t < 4
                vcvtdq2ps ymm\t,ymm\t
            .else
                vsubps ymm\t,ymm\t,ymm13
            .endif
        .endr
        .irp t,0,1,2,3,4,5,6,7
            vmovaps ymm8,[r11+288+32*\t]
            vfmadd213ps ymm\t,ymm8,[r11+32*\t]
            vmovaps [r11+32*\t],ymm\t
        .endr
    .endr
    add r8,1152
    add r9,1168
    .if \prepared
        add rax,448
    .endif
    dec ecx
    jne .Lquad_block\@
    vsubps ymm0,ymm0,ymm4
    vpermq ymm0,ymm0,0xd8
    vsubps ymm1,ymm1,ymm5
    vpermq ymm1,ymm1,0xd8
    vsubps ymm2,ymm2,ymm6
    vpermq ymm2,ymm2,0xd8
    vsubps ymm3,ymm3,ymm7
    vpermq ymm3,ymm3,0xd8
    vmovups [rdx],ymm0
    vmovups [rdx+4*r10],ymm1
    lea rdx,[rdx+8*r10]
    vmovups [rdx],ymm2
    vmovups [rdx+4*r10],ymm3
finish \name
.endm
dense_quad llmcpu_q4k_quad,0
dense_quad llmcpu_q4k_quad_prepared,1

#if !defined(LLMCPU_VL) && !defined(LLMCPU_TEST_AVX2_ONLY)
#include "q4_avx2.inc"
#endif
#include "fold4_256.inc"
#include "q4raw_256.inc"

// In the routed kernel each token has its own input and output pointer.
// Unlike dense GEMM, the expert path scales only after all 256 terms.
// Accumulate in integers in the worker's private scratch until then.
.macro quad_routed_product idx,lo,hi,input,fold,avx2
    vpmaddwd ymm\lo,ymm\lo,ymm8
    .if \avx2
        vpmaddwd ymm\hi,ymm\hi,ymm9
        vpaddd ymm\lo,ymm\lo,ymm\hi
    .else
        {vex} vpdpwssd ymm\lo,ymm\hi,ymm9
    .endif
    .if !\fold
        vmovq xmm12,[\input+260+8*\idx]
        vphaddw xmm12,xmm12,xmm12
        vpbroadcastd ymm12,xmm12
        vpmaddwd ymm\hi,ymm12,ymm10
    .endif
    .if \idx
        vpaddd ymm\lo,ymm\lo,[rdx+64+32*\lo]
        .if !\fold
            vpaddd ymm\hi,ymm\hi,[rdx+64+32*\hi]
        .endif
    .endif
    .if \idx < 3
        vmovdqu [rdx+64+32*\lo],ymm\lo
        .if !\fold
            vmovdqu [rdx+64+32*\hi],ymm\hi
        .endif
    .endif
.endm

// Reduce all sixteen signed sums of one Q8_K vector in one operation.
// Each pair of adjacent 16-value sums belongs to one 32-value min.
// The four broadcasts then use the min coefficients already arranged
// in output-row order. Keep all 8 corrections in a single register.
.macro routed_min reg,input
    vmovdqu xmm12,[\input+260]
    vphaddw xmm12,xmm12,[\input+276]
    vinserti128 ymm12,ymm12,xmm12,1
    vpshufd ymm13,ymm12,0x00
    vpmaddwd ymm\reg,ymm13,ymm8
    vpshufd ymm13,ymm12,0x55
    {vex} vpdpwssd ymm\reg,ymm13,ymm9
    vpshufd ymm13,ymm12,0xaa
    {vex} vpdpwssd ymm\reg,ymm13,ymm10
    vpshufd ymm13,ymm12,0xff
    {vex} vpdpwssd ymm\reg,ymm13,ymm11
.endm

// (blocks per row, llmcpu_four scratch, weights) -> 2, 3 or 4 independent groups of 8 values
.macro routed_quad name,prepared,count=4,fold=0,avx2=0
.if \avx2
kernel \name,0
.else
vnni_entry \name,0
.endif
    .if \prepared
        mov rax,[rdx+576]
    .else
        mov eax,ecx
    .endif
    mov r9,[rdx]
    mov rcx,[rdx+8]
    .if \count >= 3
        mov r10,[rdx+16]
    .endif
    .if \count == 4
        mov r11,[rdx+24]
    .endif
    vxorps ymm0,ymm0,ymm0
    .irp j,0,1,2,3,4,5,6,7
        vmovups [rdx+320+32*\j],ymm0
    .endr
    .if !\avx2
        vmovdqa ymm14,[rip+.Lnibbles]
    .endif
.p2align 5
.Lroute4_block\@:
    .irp i,0,1,2,3
        .if \avx2
            quad_block \i,8,r9+4,rcx+4,r10+4,r11+4,\prepared,\count,0,avx2_q4_part
        .else
            quad_block \i,8,r9+4,rcx+4,r10+4,r11+4,\prepared,\count,\fold
        .endif
        .if \fold && !\prepared
            vmovdqa [rdx+192+32*\i],ymm10
        .endif
        quad_routed_product \i,0,4,r9,\fold,\avx2
        quad_routed_product \i,1,5,rcx,\fold,\avx2
        .if \count >= 3
            quad_routed_product \i,2,6,r10,\fold,\avx2
        .endif
        .if \count == 4
            quad_routed_product \i,3,7,r11,\fold,\avx2
        .endif
    .endr
    .if \fold
        .irp i,8,9,10,11
            .if \prepared
                vmovdqa ymm\i,[rax+128+96*(\i-8)]
            .else
                vmovdqa ymm\i,[rdx+192+32*(\i-8)]
            .endif
        .endr
        routed_min 4,r9
        routed_min 5,rcx
        routed_min 6,r10
        .if \count == 4
            routed_min 7,r11
        .endif
    .endif
    quad_deltas \prepared
    quad_fp 0,4,r9,rdx+320
    quad_fp 1,5,rcx,rdx+320
    .if \count >= 3
        quad_fp 2,6,r10,rdx+320
    .endif
    .if \count == 4
        quad_fp 3,7,r11,rdx+320
    .endif
    add r8,1152
    add r9,292
    add rcx,292
    .if \count >= 3
        add r10,292
    .endif
    .if \count == 4
        add r11,292
    .endif
    .if \prepared
        add rax,448
        cmp rax,[rdx+584]
    .else
        dec eax
    .endif
    jne .Lroute4_block\@
    vsubps ymm0,ymm0,ymm4
    vpermq ymm0,ymm0,0xd8
    vsubps ymm1,ymm1,ymm5
    vpermq ymm1,ymm1,0xd8
    .if \count >= 3
        vsubps ymm2,ymm2,ymm6
        vpermq ymm2,ymm2,0xd8
    .endif
    .if \count == 4
        vsubps ymm3,ymm3,ymm7
        vpermq ymm3,ymm3,0xd8
        mov rax,[rdx+56]
        vmovups [rax],ymm3
    .endif
    .irp i,0,1,2
        .if \i < \count
            mov rax,[rdx+32+8*\i]
            vmovups [rax],ymm\i
        .endif
    .endr
finish \name
.endm
#if !defined(LLMCPU_VL) && !defined(LLMCPU_TEST_AVX2_ONLY)
routed_quad llmcpu_q4k_route2_avx2,0,2,0,1
routed_quad llmcpu_q4k_route3_avx2,0,3,0,1
routed_quad llmcpu_q4k_route4_avx2,0,4,0,1
routed_quad llmcpu_q4k_route4_avx2_prepared,1,4,0,1
.purgem avx2_q4_part
.purgem avx2_q4_dot
#endif
routed_quad llmcpu_q4k_route3,0,3
routed_quad llmcpu_q4k_route4,0
routed_quad llmcpu_q4k_route4_prepared,1
routed_quad llmcpu_q4k_min4,0,4,1
routed_quad llmcpu_q4k_min4_prepared,1,4,1

// Two tokens selected the same expert, with independent Q8_K input
// vectors. As in GEMV, accumulate integer products across the entire 256
// element block before scaling. L1 scratch at dst+16 holds the four FP32
// chains while all sixteen vector registers are working on the next block.
.macro sum_pair reg, input, pair
    vmovdqu xmm11,[\input+260-64*\pair]
    vphaddw xmm11,xmm11,[\input+276-64*\pair]
    vpshufd xmm11,xmm11,0x55*\pair
    vinserti128 ymm11,ymm11,xmm11,1
    {vex} vpdpwssd ymm\reg,ymm10,ymm11
.endm

.macro routed_group pair
    .irp i,4,5,6,7,8,9,10,11
        vpxor ymm\i,ymm\i,ymm\i
    .endr
    vmovdqa ymm14,[rip+.Lnibbles]
    .irp j,0,8,16,24
        twin 8*\j,r9+4+\j,r11+4+\j,r9+36+\j,r11+36+\j
    .endr
    narrow_twin
    scales (24-256)*\pair
    {vex} vpdpwssd ymm0,ymm4,ymm8
    {vex} vpdpwssd ymm2,ymm6,ymm8
    {vex} vpdpwssd ymm0,ymm5,ymm9
    {vex} vpdpwssd ymm2,ymm7,ymm9
    sum_pair 1,r9,\pair
    sum_pair 3,r11,\pair
    add r8,256
    add r9,64
    add r11,64
.endm

vnni_entry llmcpu_q4k_routed,2
.Lrouted_tile:
    vxorps ymm0,ymm0,ymm0
    mov eax,ecx
    .irp i,0,1,2,3
        vmovups [rdx+16+32*\i],ymm0
    .endr
.p2align 5
.Lrouted_block:
    .irp i,0,1,2,3
        vpxor ymm\i,ymm\i,ymm\i
    .endr
    .irp i,0,1,2,3
        routed_group \i
    .endr
    vbroadcastss ymm4,[r9-256]
    vbroadcastss ymm5,[r11-256]
    vcvtph2ps ymm6,[r8-1024]
    vpermq ymm6,ymm6,0xd8
    vcvtph2ps ymm7,[r8-1008]
    vpermq ymm7,ymm7,0xd8
    vmulps ymm8,ymm4,ymm6
    vmulps ymm9,ymm4,ymm7
    vmulps ymm10,ymm5,ymm6
    vmulps ymm11,ymm5,ymm7
    vcvtdq2ps ymm0,ymm0
    vcvtdq2ps ymm1,ymm1
    vcvtdq2ps ymm2,ymm2
    vcvtdq2ps ymm3,ymm3
    vfmadd213ps ymm0,ymm8,[rdx+16]
    vfmadd213ps ymm1,ymm9,[rdx+48]
    vfmadd213ps ymm2,ymm10,[rdx+80]
    vfmadd213ps ymm3,ymm11,[rdx+112]
    .irp i,0,1,2,3
        vmovups [rdx+16+32*\i],ymm\i
    .endr
    add r8,128
    add r9,36
    add r11,36
    dec eax
    jne .Lrouted_block
    vsubps ymm0,ymm0,ymm1
    vpermq ymm0,ymm0,0xd8
    vsubps ymm2,ymm2,ymm3
    vpermq ymm2,ymm2,0xd8
    mov rax,[rdx]
    vmovups [rax],ymm0
    add QWORD PTR [rdx],32
    mov rax,[rdx+8]
    vmovups [rax],ymm2
    add QWORD PTR [rdx+8],32
    imul eax,ecx,292
    sub r9,rax
    sub r11,rax
    dec r10d
    jne .Lrouted_tile
finish llmcpu_q4k_routed

// Transpose an 8 x 8 tile of dwords from ymm0..7 to ymm8..15.
.macro transpose_dword_rows
    vpunpckldq ymm8,ymm0,ymm1
    vpunpckhdq ymm9,ymm0,ymm1
    vpunpckldq ymm10,ymm2,ymm3
    vpunpckhdq ymm11,ymm2,ymm3
    vpunpckldq ymm12,ymm4,ymm5
    vpunpckhdq ymm13,ymm4,ymm5
    vpunpckldq ymm14,ymm6,ymm7
    vpunpckhdq ymm15,ymm6,ymm7
    vpunpcklqdq ymm0,ymm8,ymm10
    vpunpckhqdq ymm1,ymm8,ymm10
    vpunpcklqdq ymm2,ymm9,ymm11
    vpunpckhqdq ymm3,ymm9,ymm11
    vpunpcklqdq ymm4,ymm12,ymm14
    vpunpckhqdq ymm5,ymm12,ymm14
    vpunpcklqdq ymm6,ymm13,ymm15
    vpunpckhqdq ymm7,ymm13,ymm15
    vperm2i128 ymm8,ymm0,ymm4,0x20
    vperm2i128 ymm9,ymm1,ymm5,0x20
    vperm2i128 ymm10,ymm2,ymm6,0x20
    vperm2i128 ymm11,ymm3,ymm7,0x20
    vperm2i128 ymm12,ymm0,ymm4,0x31
    vperm2i128 ymm13,ymm1,ymm5,0x31
    vperm2i128 ymm14,ymm2,ymm6,0x31
    vperm2i128 ymm15,ymm3,ymm7,0x31
.endm

// Q6_K uses two high bits per low nibble, 16 signed group scales and one
// half-precision multiplier. Fold the -32 zero point into the Q8_K sums.
// vpmaddubsw is exact: |2*63*(-128)| < 32768. vpdpwssd then multiplies by
// the two scales and accumulates four products in the original lane order.
.macro accumulate6 reg,off,idx,paired
    vpshufb ymm11,ymm3,[rip+.Lscale6+32*\idx]
    .if \paired
        vpmaddubsw ymm4,ymm\reg,[r11+4+128*\off+32*\idx]
        {vex} vpdpwssd ymm12,ymm4,ymm11
    .endif
    vpmaddubsw ymm\reg,ymm\reg,[r9+4+128*\off+32*\idx]
    {vex} vpdpwssd ymm1,ymm\reg,ymm11
.endm
.macro half6 off, lane, paired=0
    vperm2i128 ymm3,ymm2,ymm2,\lane
    vmovdqu ymm4,[r8+64*\off]
    vmovdqu ymm5,[r8+64*\off+32]
    vmovdqu ymm6,[r8+128+32*\off]
    vpsllw ymm7,ymm6,4
    vpsllw ymm8,ymm6,2
    vpsrlw ymm10,ymm6,2
    vpand ymm7,ymm7,ymm15
    vpand ymm8,ymm8,ymm15
    vpand ymm9,ymm6,ymm15
    vpand ymm10,ymm10,ymm15
    vpand ymm11,ymm4,ymm14
    vpor ymm7,ymm7,ymm11
    vpand ymm11,ymm5,ymm14
    vpor ymm8,ymm8,ymm11
    vpsrlw ymm4,ymm4,4
    vpsrlw ymm5,ymm5,4
    vpand ymm4,ymm4,ymm14
    vpand ymm5,ymm5,ymm14
    vpor ymm9,ymm9,ymm4
    vpor ymm10,ymm10,ymm5
    accumulate6 7,\off,0,\paired
    accumulate6 8,\off,1,\paired
    accumulate6 9,\off,2,\paired
    accumulate6 10,\off,3,\paired
.endm

.macro reduce8
    vextractf128 xmm1,ymm0,1
    vaddps xmm0,xmm1,xmm0
    vmovhlps xmm1,xmm0,xmm0
    vaddps xmm0,xmm0,xmm1
    vmovshdup xmm1,xmm0
    vaddss xmm0,xmm0,xmm1
    vmovss [rdx],xmm0
.endm

vnni_entry llmcpu_q6k,0
    vxorps ymm0,ymm0,ymm0
    mov eax,0x0f0f0f0f
    vmovd xmm14,eax
    vpbroadcastd ymm14,xmm14
    mov eax,0x30303030
    vmovd xmm15,eax
    vpbroadcastd ymm15,xmm15
.p2align 5
.Lblock6:
    vpmovsxbw ymm2,[r8+192]
    vpmaddwd ymm1,ymm2,[r9+260]
    vpslld ymm1,ymm1,5
    vpxor ymm13,ymm13,ymm13
    vpsubd ymm1,ymm13,ymm1
    half6 0,0x00
    half6 1,0x11
    movzx eax,word ptr [r8+208]
    vmovd xmm4,eax
    vcvtph2ps xmm4,xmm4
    vmulss xmm4,xmm4,[r9]
    vbroadcastss ymm4,xmm4
    vcvtdq2ps ymm1,ymm1
    vfmadd231ps ymm0,ymm1,ymm4
    add r8,210
    add r9,292
    dec ecx
    jne .Lblock6
    reduce8
finish llmcpu_q6k

// Two Q8_K vectors can share all Q6_K unpacking and scale shuffles.
// Keep both integer sums, zero-point corrections, and FP32 results
// independent. The two destination pointers need not be adjacent.
// (blocks, out0, weights, input0, out1, input1)
vnni_entry llmcpu_q6k_pair,3
    vxorps ymm0,ymm0,ymm0
    vxorps ymm13,ymm13,ymm13
    vmovdqa ymm14,[rip+.Lnibbles]
    mov eax,0x30303030
    vmovd xmm15,eax
    vpbroadcastd ymm15,xmm15
.p2align 5
.Lblock6_pair:
    vpmovsxbw ymm2,[r8+192]
    vpmaddwd ymm1,ymm2,[r9+260]
    vpmaddwd ymm12,ymm2,[r11+260]
    vpxor ymm4,ymm4,ymm4
    vpslld ymm1,ymm1,5
    vpslld ymm12,ymm12,5
    vpsubd ymm1,ymm4,ymm1
    vpsubd ymm12,ymm4,ymm12
    half6 0,0x00,1
    half6 1,0x11,1
    vpbroadcastw xmm4,[r8+208]
    vcvtph2ps ymm4,xmm4
    vbroadcastss ymm5,[r9]
    vbroadcastss ymm6,[r11]
    vmulps ymm5,ymm4,ymm5
    vmulps ymm6,ymm4,ymm6
    vcvtdq2ps ymm1,ymm1
    vcvtdq2ps ymm12,ymm12
    vfmadd231ps ymm0,ymm1,ymm5
    vfmadd231ps ymm13,ymm12,ymm6
    add r8,210
    add r9,292
    add r11,292
    dec ecx
    jne .Lblock6_pair
    reduce8
    vmovaps ymm0,ymm13
    mov rdx,r10
    reduce8
finish llmcpu_q6k_pair

// Q6_K prompt kernel for ggml's tiled sum order. For each 16-value
// group, fold the signed byte scale into the centered six-bit value.
// If a and b fit signed bytes, ((a << 8)*(b << 8)) has a zero low
// word. Signed vpmulhw therefore gives a*b exactly, even at b=-128.
// Store eight rows as adjacent pairs of int16s, then interleave them
// with two more groups of eight. The group delta stays FP32.
//
// (source row stride, target group, first Q6_K block, scratch[4096])
entry llmcpu_fold6_eight,0
    mov ecx,ecx
    mov eax,8
    lea r10,[rdx+12288]
    vpxor ymm0,ymm0,ymm0
    vmovdqa ymm1,[rip+.Lfive]
    vpaddb ymm1,ymm1,ymm1
    vmovdqa ymm14,[rip+.Lnibbles]
    vmovdqa ymm15,[rip+.Lsix_high]
.p2align 5
.Lfold6_row:
    vpbroadcastw xmm4,[r8+208]
    vcvtph2ps xmm4,xmm4
    // Tiled GGML converts half +0 to -0 under round-down.
    vsubps xmm4,xmm4,xmm0
    vmovss [r10],xmm4
    vbroadcasti128 ymm2,[r8+192]
    .irp half,0,1
        .if \half
            vpunpckhbw ymm3,ymm0,ymm2
        .else
            vpunpcklbw ymm3,ymm0,ymm2
        .endif
        vmovdqu ymm5,[r8+128+32*\half]
        .irp idx,0,2,1,3
            .if \idx < 2
                vmovdqu ymm4,[r8+64*\half+32*\idx]
                vpand ymm6,ymm4,ymm14
                vpsllw ymm7,ymm5,4-2*\idx
            .else
                vpsrlw ymm6,ymm4,4
                vpand ymm6,ymm6,ymm14
                .if \idx == 2
                    vmovdqa ymm7,ymm5
                .else
                    vpsrlw ymm7,ymm5,2
                .endif
            .endif
            vpand ymm7,ymm7,ymm15
            vpor ymm6,ymm6,ymm7
            vpsubb ymm6,ymm6,ymm1
            vpshufb ymm7,ymm3,[rip+.Lscale6+32*\idx]
            vpunpcklbw ymm8,ymm0,ymm6
            vpunpckhbw ymm9,ymm0,ymm6
            vpmulhw ymm8,ymm8,ymm7
            vpmulhw ymm9,ymm9,ymm7
            vmovdqa [r9+256*\half+64*\idx],ymm8
            vmovdqa [r9+256*\half+64*\idx+32],ymm9
        .endr
    .endr
    add r8,rcx
    add r10,4
    add r9,512
    dec eax
    jne .Lfold6_row
    sub r9,4096
    mov eax,16
.p2align 5
.Lfold6_transpose:
    .irp i,0,1,2,3,4,5,6,7
        vmovdqa ymm\i,[r9+512*\i]
    .endr
    transpose_dword_rows
    .irp i,8,9,10,11,12,13,14,15
        vmovdqa [rdx+96*(\i-8)],ymm\i
    .endr
    add rdx,768
    add r9,32
    dec eax
    jne .Lfold6_transpose
finish llmcpu_fold6_eight

// Preserve the lane-local order of the weight unpacks: 0..7,16..23,
// 8..15,24..31. Sign-extend to 16 bits, without an activation bias.
// (1..4 inputs, output record, input row pointers, K block offset)
entry llmcpu_fold6_inputs,0,0
    lea r10,[rdx+2048]
    vpxor ymm0,ymm0,ymm0
.Lfold6_x:
    mov rax,[r8]
    add rax,r9
    vmovss xmm1,[rax]
    vmovss [r10],xmm1
    .irp j,0,1,2,3,4,5,6,7
        vmovdqu ymm1,[rax+4+32*\j]
        vpcmpgtb ymm2,ymm0,ymm1
        vpunpcklbw ymm3,ymm1,ymm2
        vpunpckhbw ymm4,ymm1,ymm2
        vmovdqa [rdx+64*\j],ymm3
        vmovdqa [rdx+64*\j+32],ymm4
    .endr
    add r10,4
    add r8,8
    add rdx,512
    dec ecx
    jne .Lfold6_x
finish llmcpu_fold6_inputs,0

// (four-vector groups, output, folded rows, expanded inputs, output pitch in bytes)
// Every integer sum is bounded by 256*4096*128, within signed 32 bits.
// Apply the two FP32 scales only after the complete 256-term sum,
// preserving the multiplication and accumulation order of the tiled path.
.macro fold6_update reg,delta,off,fused
    vcvtdq2ps ymm\reg,ymm\reg
    vmulps ymm\reg,ymm\reg,ymm\delta
    .if \fused
        vfmadd213ps ymm\reg,ymm15,[rdx+\off]
    .else
        vmulps ymm\reg,ymm\reg,ymm15
        vaddps ymm\reg,ymm\reg,[rdx+\off]
    .endif
    vmovups [rdx+\off],ymm\reg
.endm
.macro fold6_out token,a,b,c,fused
    vbroadcastss ymm15,[r9+1536+4*\token]
    fold6_update \a,12,0,\fused
    fold6_update \b,13,32,\fused
    fold6_update \c,14,64,\fused
    add rdx,r10
.endm
.macro fold6_dot token,a,b,c,off,vnni
    vpbroadcastd ymm15,[r9+512*\token+\off]
    .if \vnni
        {vex} vpdpwssd ymm\a,ymm12,ymm15
        {vex} vpdpwssd ymm\b,ymm13,ymm15
        {vex} vpdpwssd ymm\c,ymm14,ymm15
    .else
        // AVX2 needs a temporary. Keep two weight vectors live
        // and read the third as an operand, with no spills.
        vpmaddwd ymm14,ymm12,ymm15
        vpaddd ymm\a,ymm\a,ymm14
        vpmaddwd ymm14,ymm13,ymm15
        vpaddd ymm\b,ymm\b,ymm14
        vpmaddwd ymm14,ymm15,[r8+24*\off+64]
        vpaddd ymm\c,ymm\c,ymm14
    .endif
.endm
.macro fold6_kernel name,fused,vnni
    .if \vnni
        vnni_entry \name,1
    .else
        kernel \name,1
    .endif
    mov eax,ecx
.Lfold6_groups\@:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
        vpxor ymm\i,ymm\i,ymm\i
    .endr
    mov ecx,32
.p2align 5
.Lfold6_products\@:
    .irp j,0,1,2,3
        vmovdqa ymm12,[r8+96*\j]
        vmovdqa ymm13,[r8+96*\j+32]
        .if \vnni
            vmovdqa ymm14,[r8+96*\j+64]
        .endif
        fold6_dot 0,0,1,2,4*\j,\vnni
        fold6_dot 1,3,4,5,4*\j,\vnni
        fold6_dot 2,6,7,8,4*\j,\vnni
        fold6_dot 3,9,10,11,4*\j,\vnni
    .endr
    add r8,384
    add r9,16
    dec ecx
    jne .Lfold6_products\@
    vmovaps ymm12,[r8]
    vmovaps ymm13,[r8+32]
    vmovaps ymm14,[r8+64]
    fold6_out 0,0,1,2,\fused
    fold6_out 1,3,4,5,\fused
    fold6_out 2,6,7,8,\fused
    fold6_out 3,9,10,11,\fused
    sub r8,12288
    add r9,1568
    dec eax
    jne .Lfold6_groups\@
    .if \vnni
        finish \name
    .else
        end_kernel \name
    .endif
.endm
fold6_kernel llmcpu_fold6_tile,0,1
fold6_kernel llmcpu_fold6_fma,1,1
#ifndef LLMCPU_VL
fold6_kernel llmcpu_fold6_tile_avx2,0,0
fold6_kernel llmcpu_fold6_fma_avx2,1,0
#endif

// Inkling's expert down projections use Q5_0 and Q8_0. Both have one
// binary16 scale per 32 elements. Use ggml's preinitialized conversion table.
.macro dot32 bits, stride, idx
    movzx eax,word ptr [r8+\stride*\idx]
    movzx r10d,word ptr [r9+34*\idx]
    vmovss xmm4,[r11+rax*4]
    vmulss xmm4,xmm4,[r11+r10*4]
    vbroadcastss ymm5,xmm4
    .if \bits == 5
        // A clear high bit represents a negative signed five-bit weight.
        vpbroadcastd ymm2,[r8+\stride*\idx+2]
        vpshufb ymm2,ymm2,ymm12
        vpand ymm2,ymm2,ymm13
        vpcmpeqb ymm2,ymm2,ymm15
        vpandn ymm3,ymm14,ymm2
        vbroadcasti128 ymm1,[r8+\stride*\idx+6]
        vpsrlw ymm2,ymm1,4
        vpblendd ymm1,ymm1,ymm2,0xf0
        vpand ymm1,ymm1,ymm14
        vpor ymm1,ymm1,ymm3
    .else
        vmovdqu ymm1,[r8+\stride*\idx+2]
    .endif
    vmovdqu ymm2,[r9+34*\idx+2]
    vpsignb ymm2,ymm2,ymm1
    vpabsb ymm1,ymm1
    vpxor ymm3,ymm3,ymm3
    {vex} vpdpbusd ymm3,ymm1,ymm2
    vcvtdq2ps ymm3,ymm3
    vfmadd231ps ymm0,ymm3,ymm5
.endm

.macro row32 name,bits,stride,save
vnni_entry \name,0,\save
    vxorps ymm0,ymm0,ymm0
    lea r11,[rip+ggml_table_f32_f16]
    .if \bits == 5
        vmovdqa ymm12,[rip+.Lbit_index]
        vmovdqa ymm13,[rip+.Lbit_mask]
        mov eax,0x0f0f0f0f
        vmovd xmm14,eax
        vpbroadcastd ymm14,xmm14
        vpxor ymm15,ymm15,ymm15
    .endif
    cmp ecx,4
    jl .Ltail\@
.p2align 5
.Lfour\@:
    .irp i,0,1,2,3
        dot32 \bits,\stride,\i
    .endr
    add r8,4*\stride
    add r9,136
    sub ecx,4
    cmp ecx,4
    jge .Lfour\@
    test ecx,ecx
    jz .Ldone\@
.Ltail\@:
    dot32 \bits,\stride,0
    add r8,\stride
    add r9,34
    dec ecx
    jne .Ltail\@
.Ldone\@:
    reduce8
finish \name,\save
.endm
row32 llmcpu_q5,5,22,2
row32 llmcpu_q8,8,34,0

// AVX-VNNI multiplies unsigned bytes by signed bytes. Write w = u - z
// where z is 128 for Q8_0 and 16 for Q5_0. Prepare the four-product
// corrections -z*sum(x) once per input, instead of flipping the signs of
// x for every output row. Each buffer block holds x, correction and scale.
// Report any -128 activation to the caller: the original signed-byte
// negation wraps on that input, so the old path must handle it verbatim.
.macro prepare32 name,mantissa
vnni_entry \name,0,0
    .if \mantissa
        check_unbias .Lprepare_end\@
    .endif
    vmovd xmm4,r9d
    vpbroadcastb ymm4,xmm4
    vpxor ymm3,ymm3,ymm3
.p2align 5
.Lprepare\@:
    vmovdqu ymm0,[r8+2]
    vpcmpeqb ymm5,ymm0,[rip+.Lflip]
    vpor ymm3,ymm3,ymm5
    vpxor ymm1,ymm1,ymm1
    {vex} vpdpbusd ymm1,ymm4,ymm0
    .if \mantissa
        vpbroadcastd ymm2,[rip+.Lmantissa_base]
    .else
        vpxor ymm2,ymm2,ymm2
    .endif
    vpsubd ymm1,ymm2,ymm1
    vpbroadcastw xmm2,[r8]
    vcvtph2ps ymm2,xmm2
    vmovdqa [rdx],ymm0
    vmovdqa [rdx+32],ymm1
    vmovaps [rdx+64],ymm2
    add r8,34
    add rdx,96
    dec ecx
    jne .Lprepare\@
    vpmovmskb eax,ymm3
.Lprepare_end\@:
finish \name,0
.endm
prepare32 llmcpu_prepare32,0
prepare32 llmcpu_prepare32_mantissa,1

// Prepare noncontiguous token vectors. Group their records by K
// block, so all dot products walk a single sequential input stream.
// (blocks, workspace, llmcpu_row vectors[count], unsigned weight offset)
.macro prepare_tokens name,count,mantissa=0
vnni_entry \name,0,0
    .if \mantissa
        check_unbias .Ltokens_end\@
    .endif
    vmovd xmm4,r9d
    vpbroadcastb ymm4,xmm4
    vpxor ymm3,ymm3,ymm3
    mov r11,r8
    mov r10,rdx
    mov r9d,\count
.Lprepare_row\@:
    mov eax,ecx
    mov r8,[r11]
    mov rdx,r10
.p2align 5
.Lprepare_block\@:
    vmovdqu ymm0,[r8+2]
    vpcmpeqb ymm5,ymm0,[rip+.Lflip]
    vpor ymm3,ymm3,ymm5
    vpxor ymm1,ymm1,ymm1
    {vex} vpdpbusd ymm1,ymm4,ymm0
    .if \mantissa
        vpbroadcastd ymm2,[rip+.Lmantissa_base]
    .else
        vpxor ymm2,ymm2,ymm2
    .endif
    vpsubd ymm1,ymm2,ymm1
    vpbroadcastw xmm2,[r8]
    vcvtph2ps ymm2,xmm2
    vmovdqa [rdx],ymm0
    vmovdqa [rdx+32],ymm1
    vmovaps [rdx+64],ymm2
    add r8,34
    add rdx,96*\count
    dec eax
    jne .Lprepare_block\@
    add r11,16
    add r10,96
    dec r9d
    jne .Lprepare_row\@
    vpmovmskb eax,ymm3
.Ltokens_end\@:
finish \name,0
.endm
prepare_tokens llmcpu_prepare2_mantissa,2,1
prepare_tokens llmcpu_prepare4_mantissa,4,1
prepare_tokens llmcpu_prepare8_mantissa,8,1
prepare_tokens llmcpu_prepare3,3

.macro stream_four bits,step
    .irp i,0,1,2,3
        movzx eax,word ptr [r8+\step*\i]
        vbroadcastss ymm4,[r11+rax*4]
        .if \bits == 5
            vpbroadcastd ymm2,[r8+\step*\i+2]
            vpshufb ymm2,ymm2,ymm8
            vpand ymm2,ymm2,ymm9
            vpcmpeqb ymm2,ymm2,ymm12
            vpandn ymm2,ymm2,ymm11
            vbroadcasti128 ymm1,[r8+\step*\i+6]
            vpsrlw ymm3,ymm1,4
            vpblendd ymm1,ymm1,ymm3,0xf0
            vpand ymm1,ymm1,ymm10
            vpor ymm1,ymm1,ymm2
        .else
            vpxor ymm1,ymm8,[r8+\step*\i+2]
        .endif
        vmovdqa ymm3,[r9+96*\i+32]
        {vex} vpdpbusd ymm3,ymm1,[r9+96*\i]
        vmulps ymm4,ymm4,[r9+96*\i+64]
        vsubps ymm3,ymm3,ymm7
        vfmadd231ps ymm0,ymm3,ymm4
    .endr
    add r8,4*\step
    add r9,384
.endm

// Contiguous raw weights, one activation, many rows. Each lane
// keeps its own four-byte integer dot. Add the zero-point correction
// in the integer domain, then recover the exact signed result through
// the FP32 mantissa. The eight lane sums and reduction stay in order.
// (blocks, output, weights, prepared activation, rows). K % 128 == 0.
.macro stream_rows name,bits,step,ahead=0
vnni_entry \name,1
    vmovd xmm6,ecx
    lea r11,[rip+ggml_table_f32_f16]
    vmovaps ymm7,[rip+.Lmantissa_base]
.if \bits == 5
    vmovdqa ymm8,[rip+.Lbit_index]
    vmovdqa ymm9,[rip+.Lbit_mask]
    vmovdqa ymm10,[rip+.Lnibbles]
    vmovdqa ymm11,[rip+.Lfive]
    vpxor ymm12,ymm12,ymm12
.else
    vmovdqa ymm8,[rip+.Lflip]
.endif
.Lstream_next\@:
    vxorps ymm0,ymm0,ymm0
.p2align 5
.Lstream_body\@:
    .if \ahead
        // The caller reserves the last 1,664 bytes of the strip.
        prefetcht0 [r8+1536]
        prefetcht0 [r8+1600]
    .endif
    stream_four \bits,\step
    sub ecx,4
    jne .Lstream_body\@
    reduce8
    add rdx,4
    vmovd ecx,xmm6
    imul eax,ecx,96
    sub r9,rax
    dec r10d
    jne .Lstream_next\@
finish \name
.endm
stream_rows llmcpu_stream8,8,34
stream_rows llmcpu_stream5,5,22
stream_rows llmcpu_stream8_ahead,8,34,1
stream_rows llmcpu_stream5_ahead,5,22,1

// Sorted subsets of a Q8_0 vocabulary. The output and weight bases are
// relative to this producer's first row. A clipped two-row lead makes
// even the final prefetch target one of the rows we actually compute.
// K/32 (a multiple of four), scores, weights, prepared x, count, IDs.
vnni_entry llmcpu_pick8,2
    vmovd xmm5,ecx
    imul eax,ecx,34
    vmovd xmm6,eax
    vmovaps ymm7,[rip+.Lmantissa_base]
    vmovdqa ymm8,[rip+.Lflip]
    vmovq xmm9,r8
    vmovq xmm10,rdx
    vmovq xmm11,r9
    vmovq xmm12,r11
    lea r11,[rip+ggml_table_f32_f16]
.Lpick_next:
    vmovd ecx,xmm6
    vmovq rdx,xmm12
    vmovq r8,xmm9
    vmovq r9,xmm11
    lea rax,[rdx+8]
    cmp r10d,2
    cmovbe rax,rdx
    mov eax,[rax]
    mov edx,[rdx]
    imul rax,rcx
    imul rdx,rcx
    add rax,r8
    add r8,rdx
    mov rdx,rax
    vmovd ecx,xmm5
    vxorps ymm0,ymm0,ymm0
.p2align 5
.Lpick_body:
    prefetcht0 [rdx]
    prefetcht0 [rdx+64]
    add rdx,136
    stream_four 8,34
    sub ecx,4
    jne .Lpick_body
    vmovq rax,xmm12
    mov ecx,[rax]
    add rax,4
    vmovq xmm12,rax
    vmovq rdx,xmm10
    lea rdx,[rdx+rcx*4]
    reduce8
    dec r10d
    jne .Lpick_next
finish llmcpu_pick8

// Four consecutive Q5_0/Q8_0 weight rows with one or two independent
// activations. Reuse both activation scales and signed byte vectors across
// all four rows. No interleaving or persistent expansion of the weights.
.macro dot_row bits,addr,i,j,paired,centered
    .if \bits == 5
        vpbroadcastd ymm13,[\addr+2]
        vpshufb ymm13,ymm13,[rip+.Lbit_index]
        vpand ymm13,ymm13,[rip+.Lbit_mask]
        vpxor ymm14,ymm14,ymm14
        vpcmpeqb ymm13,ymm13,ymm14
        .if \centered
            vpandn ymm13,ymm13,[rip+.Lfive]
        .else
            vpand ymm13,ymm13,[rip+.Lhigh4]
        .endif
        vbroadcasti128 ymm12,[\addr+6]
        vpsrlw ymm14,ymm12,4
        vpblendd ymm12,ymm12,ymm14,0xf0
        vpand ymm12,ymm12,[rip+.Lnibbles]
        vpor ymm12,ymm12,ymm13
    .else
        vmovdqu ymm12,[\addr+2]
        .if \centered
            vpxor ymm12,ymm12,[rip+.Lflip]
        .endif
    .endif
    .if \centered
        vmovdqa ymm15,ymm10
        {vex} vpdpbusd ymm15,ymm12,ymm8
        .if \paired
            vmovdqa ymm14,ymm11
            {vex} vpdpbusd ymm14,ymm12,ymm9
        .endif
    .else
        vpabsb ymm13,ymm12
        vpsignb ymm14,ymm8,ymm12
        vpxor ymm15,ymm15,ymm15
        {vex} vpdpbusd ymm15,ymm13,ymm14
        vpsignb ymm12,ymm9,ymm12
        vpxor ymm14,ymm14,ymm14
        {vex} vpdpbusd ymm14,ymm13,ymm12
    .endif
    vpbroadcastw xmm12,[\addr]
    vcvtph2ps ymm12,xmm12
    vcvtdq2ps ymm15,ymm15
    .if \centered
        vmulps ymm13,ymm12,[r9+64]
    .else
        vmulps ymm13,ymm12,ymm10
    .endif
    vfmadd231ps ymm\i,ymm15,ymm13
    .if \paired
        vcvtdq2ps ymm14,ymm14
        .if \centered
            vmulps ymm12,ymm12,[r11+64]
        .else
            vmulps ymm12,ymm12,ymm11
        .endif
        vfmadd231ps ymm\j,ymm14,ymm12
    .endif
.endm

// Reduce four vectors with the same (4+4), (2+2), (1+1) tree as reduce8.
.macro reduce_rows a,b,c,d,off
    .irp i,\a,\b,\c,\d
        vextractf128 xmm12,ymm\i,1
        vaddps xmm\i,xmm12,xmm\i
    .endr
    vshufps xmm12,xmm\a,xmm\b,0x44
    vshufps xmm13,xmm\a,xmm\b,0xee
    vshufps xmm14,xmm\c,xmm\d,0x44
    vshufps xmm15,xmm\c,xmm\d,0xee
    vaddps xmm12,xmm12,xmm13
    vaddps xmm14,xmm14,xmm15
    vhaddps xmm12,xmm12,xmm14
    vmovups [rdx+\off],xmm12
.endm

// Four or eight prompt columns share a single decoded Q4_0 or Q5_0 row.
// The eight FP32 lanes are the original SGEMM groups of four products.
.macro q40n_pair a,b,offset,lane,vnni
    .if \vnni
        // X+128 and signed W, starting each dot from -128*sum(W).
        vmovdqa ymm14,[r9+\offset]
        vmovdqa ymm12,ymm9
        {vex} vpdpbusd ymm12,ymm14,ymm8
        vmovdqa ymm14,[r9+\offset+32]
        vmovdqa ymm13,ymm9
        {vex} vpdpbusd ymm13,ymm14,ymm8
    .else
        // Unsigned codes and signed X. A pair has magnitude <=7936,
        // so VPMADDUBSW cannot saturate. Add -zero_point*sum(X) per quartet.
        vpmaddubsw ymm12,ymm8,[r9+\offset]
        vpmaddubsw ymm13,ymm8,[r9+\offset+32]
        vpmaddwd ymm12,ymm12,ymm15
        vpmaddwd ymm13,ymm13,ymm15
        vpaddd ymm12,ymm12,[r9+\offset+128]
        vpaddd ymm13,ymm13,[r9+\offset+160]
    .endif
    vpermilps ymm14,ymm11,85*\lane
    vcvtdq2ps ymm12,ymm12
    vcvtdq2ps ymm13,ymm13
    vfmadd231ps ymm\a,ymm14,ymm12
    vpermilps ymm14,ymm11,85*(\lane+1)
    vfmadd231ps ymm\b,ymm14,ymm13
.endm

// Positive block count, scores [rows][4 or 8], W, X panel, rows,
// byte pitch of W. Each activation record ends with duplicated scales.
.macro q40n_kernel name,groups,vnni,record,five=0
    .if \vnni
        vnni_entry \name,2
    .else
        kernel \name,2
    .endif
    // Preserve the block count above the remaining row count.
    mov eax,ecx
    shl rax,32
    or r10,rax
    imul eax,ecx,18+4*\five
    sub r11,rax
.Lq40n_row\@:
    .irp i,0,1,2,3,4,5,6,7
        .if \i < 4*\groups
            vxorps ymm\i,ymm\i,ymm\i
        .endif
    .endr
    .if \vnni
        vmovdqa ymm15,[rip+.Lflip]
    .else
        vpcmpeqw ymm15,ymm15,ymm15
        vpsrlw ymm15,ymm15,15
    .endif
.p2align 5
.Lq40n_dot\@:
    // One exact 16-byte payload read, including the final block.
    vbroadcasti128 ymm8,[r8+2+4*\five]
    vpbroadcastw xmm10,[r8]
    .if \five
#ifdef LLMCPU_VL
        kmovd k1,[r8+2]
        vpmovm2b ymm9,k1
#else
        vpbroadcastd ymm9,[r8+2]
        vpshufb ymm9,ymm9,[rip+.Lbit_index]
        vmovdqa ymm11,[rip+.Lbit_mask]
        vpand ymm9,ymm9,ymm11
        vpcmpeqb ymm9,ymm9,ymm11
#endif
    .endif
    vpsrlvd ymm8,ymm8,[rip+.Lq40n_shift]
    vcvtph2ps ymm10,xmm10
    .if \five
        // AVX2 wants unsigned 0..31. VNNI needs signed -16..15,
        // i.e. (low & 15) | (~expanded_bit & 0xf0).
#ifdef LLMCPU_VL
        vpternlogd ymm8,ymm9,[rip+.Lnibbles],0xb1
#else
        .if \vnni
            vpandn ymm9,ymm9,[rip+.Lhigh4]
        .else
            vpand ymm9,ymm9,[rip+.Lfive]
        .endif
        vpand ymm8,ymm8,[rip+.Lnibbles]
        vpor ymm8,ymm8,ymm9
#endif
    .else
        vpand ymm8,ymm8,[rip+.Lnibbles]
        .if \vnni
            vpsubb ymm8,ymm8,[rip+.Lq40n_eight]
        .endif
    .endif
    .if \vnni
        vpmaddubsw ymm9,ymm15,ymm8
        vpmaddwd ymm9,ymm9,[rip+.Lq40n_minus]
    .endif
    vmulps ymm11,ymm10,[r9+\record-32]
    q40n_pair 0,1,0,0,\vnni
    q40n_pair 2,3,64,2,\vnni
    .if \groups == 2
        vmulps ymm11,ymm10,[r9+2*\record-32]
        q40n_pair 4,5,\record,0,\vnni
        q40n_pair 6,7,\record+64,2,\vnni
    .endif
    add r8,18+4*\five
    add r9,\record*\groups
    dec ecx
    jne .Lq40n_dot\@
    reduce_rows 0,1,2,3,0
    .if \groups == 2
        reduce_rows 4,5,6,7,16
    .endif
    dec r10
    test r10d,r10d
    jz .Lq40n_out\@
    mov rcx,r10
    shr rcx,32
    imul eax,ecx,\record*\groups
    sub r9,rax
    add r8,r11
    add rdx,16*\groups
    jmp .Lq40n_row\@
.Lq40n_out\@:
    .if \vnni
        finish \name
    .else
        end_kernel \name
    .endif
.endm
#ifndef LLMCPU_VL
q40n_kernel llmcpu_q40n4_avx2,1,0,288
q40n_kernel llmcpu_q40n8_avx2,2,0,288
q40n_kernel llmcpu_q50n4_avx2,1,0,288,1
q40n_kernel llmcpu_q50n8_avx2,2,0,288,1
#endif
#ifndef LLMCPU_TEST_AVX2_ONLY
q40n_kernel llmcpu_q40n4_vnni,1,1,160
q40n_kernel llmcpu_q40n8_vnni,2,1,160
q40n_kernel llmcpu_q50n4_vnni,1,1,160,1
q40n_kernel llmcpu_q50n8_vnni,2,1,160,1
#endif
.purgem q40n_pair
.purgem q40n_kernel

// Ordinary Q4_0 or Q5_0, two rows per YMM. Keep the four low-nibble
// products and four high-nibble products in separate FP32 chains.
// (positive blocks, four outputs, weights, prepared Q8_0, byte stride)
.macro q40p_row lo,hi,addr,vnni,five
    vmovdqu xmm9,[\addr+2+4*\five]
    vinserti128 ymm9,ymm9,[\addr+r10+2+4*\five],1
    vpand ymm10,ymm9,ymm13
    vpsrld ymm9,ymm9,4
    vpand ymm9,ymm9,ymm13
    .if \five
        // The two 128-bit lanes hold the headers for one row pair.
        // Keep both scales and expand the signed high-bit planes.
        vmovdqu xmm11,[\addr]
        vinserti128 ymm11,ymm11,[\addr+r10],1
        vpermq ymm15,ymm11,0x88
        vpshufb xmm15,xmm15,[rip+.Lq50scales]
        vcvtph2ps ymm15,xmm15
        vmulps ymm15,ymm15,ymm8
        vpshufb ymm12,ymm11,[rip+.Lq50lo]
        vpshufb ymm11,ymm11,[rip+.Lq50hi]
        vpand ymm12,ymm12,[rip+.Lbit_mask]
        vpand ymm11,ymm11,[rip+.Lbit_mask]
        vpcmpeqb ymm12,ymm12,[rip+.Lbit_mask]
        vpcmpeqb ymm11,ymm11,[rip+.Lbit_mask]
        vpand ymm12,ymm12,[rip+.Lfive]
        vpand ymm11,ymm11,[rip+.Lfive]
        vpor ymm10,ymm10,ymm12
        vpor ymm9,ymm9,ymm11
    .endif
    .if \vnni
        vmovdqa ymm11,ymm6
        {vex} vpdpbusd ymm11,ymm10,ymm4
        vmovdqa ymm10,ymm7
        {vex} vpdpbusd ymm10,ymm9,ymm5
    .else
        vpmaddubsw ymm11,ymm10,ymm4
        vpmaddubsw ymm10,ymm9,ymm5
        vpmaddwd ymm11,ymm11,ymm14
        vpmaddwd ymm10,ymm10,ymm14
        vpaddd ymm11,ymm11,ymm6
        vpaddd ymm10,ymm10,ymm7
    .endif
    .if \five
        vmovaps ymm12,ymm15
    .else
        vpbroadcastw xmm12,[\addr]
        vpinsrw xmm12,xmm12,WORD PTR [\addr+r10],1
        vcvtph2ps xmm12,xmm12
        vpermps ymm12,ymm15,ymm12
        vmulps ymm12,ymm12,ymm8
    .endif
    vcvtdq2ps ymm11,ymm11
    vcvtdq2ps ymm10,ymm10
    vfmadd231ps ymm\lo,ymm12,ymm11
    vfmadd231ps ymm\hi,ymm12,ymm10
.endm
.macro q40p_kernel name,vnni,five=0
    .if \vnni
        vnni_entry \name,-1
    .else
        kernel \name,-1
    .endif
    lea r11,[r8+2*r10]
    mov eax,ecx
    shl rax,6
    add rax,r9
    .irp i,0,1,2,3
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    vmovdqa ymm13,[rip+.Lq4d_nib]
    .if !\five
        vmovdqa ymm15,[rip+.Lq40pair]
    .endif
    .if !\vnni
        vpcmpeqw ymm14,ymm14,ymm14
        vpsrlw ymm14,ymm14,15
    .endif
.p2align 5
.Lq40p_block\@:
    vbroadcasti128 ymm4,[r9]
    vbroadcasti128 ymm5,[r9+16]
    vbroadcasti128 ymm6,[r9+32]
    vbroadcasti128 ymm7,[r9+48]
    vbroadcastss ymm8,[rax]
    q40p_row 0,1,r8,\vnni,\five
    q40p_row 2,3,r11,\vnni,\five
    add r8,18+4*\five
    add r11,18+4*\five
    add r9,64
    add rax,4
    dec ecx
    jne .Lq40p_block\@
    // Combine lanes at distance four, then two, then neighbors.
    // The horizontal add leaves rows in order 0,2,1,3.
    vaddps ymm0,ymm1,ymm0
    vaddps ymm2,ymm3,ymm2
    vshufps ymm4,ymm0,ymm2,0x44
    vshufps ymm5,ymm0,ymm2,0xee
    vaddps ymm4,ymm4,ymm5
    vextractf128 xmm5,ymm4,1
    vhaddps xmm4,xmm4,xmm5
    vpermilps xmm4,xmm4,0xd8
    vmovups [rdx],xmm4
    .if \vnni
        finish \name
    .else
        end_kernel \name
    .endif
.endm
#ifndef LLMCPU_VL
q40p_kernel llmcpu_q40raw_avx2,0
q40p_kernel llmcpu_q50raw_avx2,0,1
#endif
#ifndef LLMCPU_TEST_AVX2_ONLY
q40p_kernel llmcpu_q40raw_vnni,1
q40p_kernel llmcpu_q50raw_vnni,1,1
#endif
.purgem q40p_row
.purgem q40p_kernel
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 5
.Lq40n_shift: .long 0,0,0,0,4,4,4,4
.Lq40n_eight: .fill 32,1,8
.Lq40n_minus: .fill 16,2,-1
.Lq40pair: .long 0,0,0,0,1,1,1,1
.Lq50lo:
    .rept 2
        .fill 8,1,2
        .fill 8,1,3
    .endr
.Lq50hi:
    .rept 2
        .fill 8,1,4
        .fill 8,1,5
    .endr
.Lq50scales: .byte 0,1,0,1,0,1,0,1,8,9,8,9,8,9,8,9
.text

// Four independent contiguous streams. AVX2 uses GGML's signed-byte
// negation. AVX-VNNI shares each X and its -128*sum4(X) correction,
// after rejecting any activation of -128 before the first score.
.macro q8one_row addr,i,vnni
    movzx eax,word ptr [\addr]
    vbroadcastss ymm6,[r11+rax*4]
    .if \vnni
        vpxor ymm8,ymm9,[\addr+2]
        vmovdqa ymm7,ymm15
        vmulps ymm6,ymm6,ymm5
        {vex} vpdpbusd ymm7,ymm8,ymm4
    .else
        vmovdqu ymm7,[\addr+2]
        vmulps ymm6,ymm6,ymm5
        vpabsb ymm8,ymm7
        vpsignb ymm7,ymm4,ymm7
        vpmaddubsw ymm7,ymm8,ymm7
        vpmaddwd ymm7,ymm7,ymm9
    .endif
    vcvtdq2ps ymm7,ymm7
    vfmadd231ps ymm\i,ymm6,ymm7
.endm
// (blocks per row, output, weights, input, positive multiple of four rows)
.macro q8one name,vnni
.if \vnni
    vnni_entry \name,1
    imul eax,ecx,96
    add rax,r9
    vmovdqa ymm9,[rip+.Lflip]
.else
    kernel \name,1
.endif
    imul ecx,ecx,34
    vmovq xmm10,r9
    vmovq xmm11,rdx
    lea r11,[rip+ggml_table_f32_f16]
    .if !\vnni
        vpcmpeqd ymm9,ymm9,ymm9
        vpsrlw ymm9,ymm9,15
    .endif
    // Quarter the worker's range. Each stream advances through every
    // block in memory order. The output stride in bytes equals rows.
    vmovd xmm13,r10d
    .if !\vnni
        lea rax,[r9+rcx]
    .endif
    vmovq xmm14,rax
    mov eax,r10d
    shr eax,2
    imul rcx,rax
.Lq8one_next\@:
    vmovd xmm12,r10d
    vmovq r9,xmm10
    vmovq r10,xmm14
    lea rdx,[r8+2*rcx]
    .irp i,0,1,2,3
        vxorps ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lq8one_k\@:
    .if \vnni
        vmovdqa ymm4,[r9]
        vmovdqa ymm15,[r9+32]
        vmovaps ymm5,[r9+64]
    .else
        movzx eax,word ptr [r9]
        vbroadcastss ymm5,[r11+rax*4]
        vmovdqu ymm4,[r9+2]
    .endif
    q8one_row r8,0,\vnni
    q8one_row r8+rcx,1,\vnni
    q8one_row rdx,2,\vnni
    q8one_row rdx+rcx,3,\vnni
    add r8,34
    add rdx,34
    .if \vnni
        add r9,96
    .else
        add r9,34
    .endif
    cmp r9,r10
    jb .Lq8one_k\@
    vmovq rdx,xmm11
    vmovd r10d,xmm12
    // Keep the reference +4, +2, +1 tree before scattering four scores.
    vmovd eax,xmm13
    .irp i,0,1,2,3
        vextractf128 xmm12,ymm\i,1
        vaddps xmm\i,xmm12,xmm\i
    .endr
    vshufps xmm12,xmm0,xmm1,0x44
    vshufps xmm6,xmm0,xmm1,0xee
    vshufps xmm7,xmm2,xmm3,0x44
    vshufps xmm8,xmm2,xmm3,0xee
    vaddps xmm12,xmm12,xmm6
    vaddps xmm7,xmm7,xmm8
    vhaddps xmm12,xmm12,xmm7
    vmovss [rdx],xmm12
    vextractps [rdx+rax],xmm12,1
    vextractps [rdx+2*rax],xmm12,2
    lea rax,[rax+2*rax]
    vextractps [rdx+rax],xmm12,3
    add rdx,4
    vmovq xmm11,rdx
    sub r10d,4
    jne .Lq8one_next\@
.if \vnni
    finish \name
.else
    end_kernel \name
.endif
.endm
#ifndef LLMCPU_VL
q8one llmcpu_q8one_avx2,0
#endif
q8one llmcpu_q8one_vnni,1
.purgem q8one
.purgem q8one_row

// A nibble is an index, not a quantized approximation. The table for the
// first half and the table for the second half are contiguous. One
// vpshufb restores both halves of either a Q5_0 or Q8_0 block with 128
// already added. The fifth-bit plane of Q5_0 needs no separate loads.
.macro palette_dot partial,addr,joint
    .if \joint
        // One local index identifies both the shuffle bytes and the
        // original FP16 scale already widened to an exact float.
        movzx eax,WORD PTR [\addr+16]
        vmovdqu ymm9,[r11+4*rax]
        shr eax,3
        vbroadcastss ymm12,[rdx+4*rax]
    .else
        movzx eax,WORD PTR [\addr+18]
        vpbroadcastw xmm12,[\addr+16]
        vmovdqu ymm9,[r11+4*rax]
        vcvtph2ps ymm12,xmm12
    .endif
    vbroadcasti128 ymm8,[\addr]
    vpsrlw ymm10,ymm8,4
    vpblendd ymm8,ymm8,ymm10,0xf0
    vpand ymm8,ymm8,ymm15
    vpshufb ymm9,ymm9,ymm8
    vmovdqa ymm11,ymm5
    {vex} vpdpbusd ymm11,ymm9,ymm4
    vmulps ymm12,ymm12,ymm6
    vcvtdq2ps ymm11,ymm11
    vfmadd231ps ymm\partial,ymm12,ymm11
.endm

// (blocks, output, packed weights, prepared activation, stride, table pairs)
.macro palette_kernel name,joint
vnni_entry \name,2
    .if \joint
        vmovq xmm13,rdx
        mov rdx,[r11+8]
        mov r11,[r11]
    .endif
    .irp j,0,1,2,3
        vxorps ymm\j,ymm\j,ymm\j
    .endr
    vmovdqa ymm15,[rip+.Lnibbles]
.p2align 5
.Lpalette_four\@:
    vmovdqa ymm4,[r9]
    vmovdqa ymm5,[r9+32]
    vmovaps ymm6,[r9+64]
    palette_dot 0,r8,\joint
    palette_dot 1,r8+r10,\joint
    palette_dot 2,r8+2*r10,\joint
    add r8,r10
    palette_dot 3,r8+2*r10,\joint
    sub r8,r10
    add r8,20-2*\joint
    add r9,96
    dec ecx
    jne .Lpalette_four\@
    .if \joint
        vmovq rdx,xmm13
    .endif
    reduce_rows 0,1,2,3,0
finish \name
.endm
palette_kernel llmcpu_palette_four,0
palette_kernel llmcpu_joint_four,1

// An eligible expert can receive several tokens from a single prompt.
// Look up a block once and spend it on all its routed activations.
// The two- and three-token outputs are laid out in groups of four rows.
// Four and eight tokens return groups of four tokens instead.
.macro joint_apply reg,pos,three
    .if \three
        vbroadcastss ymm13,[rdx+4*rax]
        vmulps ymm13,ymm13,[r9+64+96*\pos]
        vmovdqa ymm14,[r9+32+96*\pos]
        {vex} vpdpbusd ymm14,ymm12,[r9+96*\pos]
        vcvtdq2ps ymm14,ymm14
        vfmadd231ps ymm\reg,ymm14,ymm13
    .else
        vmovdqa ymm10,[r9+32+96*\pos]
        {vex} vpdpbusd ymm10,ymm9,[r9+96*\pos]
        vmulps ymm11,ymm12,[r9+64+96*\pos]
        // Subtract the bias included by prepare_tokens. The three-token
        // path uses all its registers and keeps the ordinary conversion.
        vsubps ymm10,ymm10,ymm13
        vfmadd231ps ymm\reg,ymm10,ymm11
    .endif
.endm

.macro joint_load addr,nt,a,b,c=0,d=0
    movzx eax,WORD PTR [\addr+16]
    .if \nt == 3
        // Twelve output vectors and one saved pointer leave three
        // temporaries. Reuse the scale address for each product.
        vmovdqu ymm12,[r11+4*rax]
        shr eax,3
        vbroadcasti128 ymm13,[\addr]
        vpsrlw ymm14,ymm13,4
        vpblendd ymm13,ymm13,ymm14,0xf0
        vpand ymm13,ymm13,[rip+.Lnibbles]
        vpshufb ymm12,ymm12,ymm13
        joint_apply \a,0,1
        joint_apply \b,1,1
        joint_apply \c,2,1
    .else
        vmovdqu ymm9,[r11+4*rax]
        shr eax,3
        vbroadcastss ymm12,[rdx+4*rax]
        vbroadcasti128 ymm8,[\addr]
        vpsrlw ymm10,ymm8,4
        vpblendd ymm8,ymm8,ymm10,0xf0
        vpand ymm8,ymm8,ymm14
        vpshufb ymm9,ymm9,ymm8
        joint_apply \a,0,0
        joint_apply \b,1,0
        .if \nt >= 4
            joint_apply \c,2,0
            joint_apply \d,3,0
            .if \nt == 8
                .irp i,4,5,6,7
                    joint_apply \i,\i,0
                .endr
            .endif
        .endif
    .endif
.endm

// (blocks, output, records, activation panel, row stride, JointTable)
.macro joint_batch name,nt
vnni_entry \name,2
    vmovq xmm15,rdx
    mov rdx,[r11+8]
    mov r11,[r11]
    .irp i,0,1,2,3,4,5,6,7
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    .if \nt == 3
        .irp i,8,9,10,11
            vxorps ymm\i,ymm\i,ymm\i
        .endr
    .else
        vmovdqa ymm14,[rip+.Lnibbles]
        vbroadcastss ymm13,[rip+.Lmantissa_base]
    .endif
.p2align 5
.Ljoint_batch\@:
    .if \nt <= 3
        joint_load r8,\nt,0,4,8
        joint_load r8+r10,\nt,1,5,9
        joint_load r8+2*r10,\nt,2,6,10
        add r8,r10
        joint_load r8+2*r10,\nt,3,7,11
        sub r8,r10
    .else
        joint_load r8,\nt,0,1,2,3
        .if \nt == 4
            joint_load r8+r10,\nt,4,5,6,7
        .endif
    .endif
    add r8,18
    add r9,96*\nt
    dec ecx
    jne .Ljoint_batch\@
    vmovq rdx,xmm15
    reduce_rows 0,1,2,3,0
    reduce_rows 4,5,6,7,16
    .if \nt == 3
        reduce_rows 8,9,10,11,32
    .endif
finish \name
.endm
joint_batch llmcpu_joint_pair,2
joint_batch llmcpu_joint_triple,3
joint_batch llmcpu_joint_quad,4
joint_batch llmcpu_joint_eight,8

// Floating-point projections. For a single input, ggml uses four
// independent FMA chains and a different lane order from tinyBLAS.
.macro f32_pair_init
    .irp i,0,1,2,3,4,5,6,7
        vxorps ymm\i,ymm\i,ymm\i
    .endr
.endm
#ifndef LLMCPU_VL
.macro f32_pair_reduce
    vaddps ymm0,ymm0,ymm2
    vaddps ymm1,ymm1,ymm3
    vaddps ymm4,ymm4,ymm6
    vaddps ymm5,ymm5,ymm7
    vaddps ymm0,ymm0,ymm1
    vaddps ymm4,ymm4,ymm5
    vextractf128 xmm1,ymm0,1
    vextractf128 xmm5,ymm4,1
    vaddps xmm0,xmm0,xmm1
    vaddps xmm4,xmm4,xmm5
    vhaddps xmm0,xmm0,xmm4
    vhaddps xmm0,xmm0,xmm0
.endm
.macro f32_pair_sum
    f32_pair_reduce
    vmovq [rdx],xmm0
    add rdx,8
    lea r8,[r8+2*r10]
.endm
.macro f32_pair_dot a,b,x,offset
    vfmadd231ps ymm\a,ymm\x,[r8+\offset]
    vfmadd231ps ymm\b,ymm\x,[r8+r10+\offset]
.endm

// The complete input for a 64-wide projection fits in eight registers.
// (row pairs, destination, first weight, input, weight stride in bytes)
entry llmcpu_f32_short,1
    vmovups ymm8,[r9]
    vmovups ymm9,[r9+32]
    vmovups ymm10,[r9+64]
    vmovups ymm11,[r9+96]
    vmovups ymm12,[r9+128]
    vmovups ymm13,[r9+160]
    vmovups ymm14,[r9+192]
    vmovups ymm15,[r9+224]
.p2align 5
.Lshort_row:
    f32_pair_init
    f32_pair_dot 0,4,8,0
    f32_pair_dot 1,5,9,32
    f32_pair_dot 2,6,10,64
    f32_pair_dot 3,7,11,96
    f32_pair_dot 0,4,12,128
    f32_pair_dot 1,5,13,160
    f32_pair_dot 2,6,14,192
    f32_pair_dot 3,7,15,224
    f32_pair_sum
    dec ecx
    jne .Lshort_row
finish llmcpu_f32_short

// Inkling controller. Each prompt triple reuses a 4 x 64 strip of
// weights. One accumulator per result with the same AVX2 lane order
// as tinyBLAS, including the last one or two tokens of a prompt.
.macro ctrl_row i,j,k,r,s,num
    vmovups ymm15,[r8+256*\r+32*\s]
    vfmadd231ps ymm\i,ymm15,ymm12
    .if \num >= 2
        vfmadd231ps ymm\j,ymm15,ymm13
    .endif
    .if \num == 3
        vfmadd231ps ymm\k,ymm15,ymm14
    .endif
.endm
.macro ctrl_tile name,num
// (row quartets, output, weights, gate, output stride in bytes)
entry \name,1
.p2align 5
.Lctrl_rows\@:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
        .if \i < 4*\num
            vxorps ymm\i,ymm\i,ymm\i
        .endif
    .endr
    .irp s,0,1,2,3,4,5,6,7
        vmovups ymm12,[r9+32*\s]
        .if \num >= 2
            vmovups ymm13,[r9+256+32*\s]
        .endif
        .if \num == 3
            vmovups ymm14,[r9+512+32*\s]
        .endif
        ctrl_row 0,4,8,0,\s,\num
        ctrl_row 1,5,9,1,\s,\num
        ctrl_row 2,6,10,2,\s,\num
        ctrl_row 3,7,11,3,\s,\num
    .endr
    reduce_rows 0,1,2,3,0
    .if \num >= 2
        add rdx,r10
        reduce_rows 4,5,6,7,0
        .if \num == 3
            add rdx,r10
            reduce_rows 8,9,10,11,0
            sub rdx,r10
        .endif
        sub rdx,r10
    .endif
    add rdx,16
    add r8,1024
    dec ecx
    jne .Lctrl_rows\@
finish \name
.endm
ctrl_tile llmcpu_ctrl1,1
ctrl_tile llmcpu_ctrl2,2
ctrl_tile llmcpu_ctrl3,3

// At batch one the reduction changes. Form (chain0 + chain2) before
// starting (chain1 + chain3) so four rows still fit in 16 registers.
// The low words removed by llmcpu_pack_upper are all exactly zero.
.macro ctrl_chain op,s,a,b,c,d
    vmovups ymm12,[r9+32*\s]
    \op ymm\a,ymm15,[r8+32*(\s/2)]
    \op ymm\b,ymm15,[r8+128+32*(\s/2)]
    \op ymm\c,ymm15,[r8+256+32*(\s/2)]
    \op ymm\d,ymm15,[r8+384+32*(\s/2)]
    .irp i,\a,\b,\c,\d
        vfmadd213ps ymm\i,ymm12,ymm15
    .endr
    vmovups ymm12,[r9+128+32*\s]
    \op ymm13,ymm15,[r8+64+32*(\s/2)]
    \op ymm14,ymm15,[r8+192+32*(\s/2)]
    vfmadd231ps ymm\a,ymm13,ymm12
    vfmadd231ps ymm\b,ymm14,ymm12
    \op ymm13,ymm15,[r8+320+32*(\s/2)]
    \op ymm14,ymm15,[r8+448+32*(\s/2)]
    vfmadd231ps ymm\c,ymm13,ymm12
    vfmadd231ps ymm\d,ymm14,ymm12
.endm
.macro ctrl_add a,b,c,d,e,f,g,h
    vaddps ymm\a,ymm\a,ymm\e
    vaddps ymm\b,ymm\b,ymm\f
    vaddps ymm\c,ymm\c,ymm\g
    vaddps ymm\d,ymm\d,ymm\h
.endm
entry llmcpu_ctrl_upper,0
    vpxor ymm15,ymm15,ymm15
.p2align 5
.Lctrl_upper:
    ctrl_chain vpunpcklwd,0,0,1,2,3
    ctrl_chain vpunpcklwd,2,4,5,6,7
    ctrl_add 0,1,2,3,4,5,6,7
    ctrl_chain vpunpckhwd,1,4,5,6,7
    ctrl_chain vpunpckhwd,3,8,9,10,11
    ctrl_add 4,5,6,7,8,9,10,11
    ctrl_add 0,1,2,3,4,5,6,7
    .irp i,0,1,2,3
        vextractf128 xmm4,ymm\i,1
        vaddps xmm\i,xmm\i,xmm4
    .endr
    vhaddps xmm0,xmm0,xmm1
    vhaddps xmm2,xmm2,xmm3
    vhaddps xmm0,xmm0,xmm2
    vmovups [rdx],xmm0
    add rdx,16
    add r8,512
    dec ecx
    jne .Lctrl_upper
finish llmcpu_ctrl_upper

// AVX2 tanh candidates and a bit mask of lanes requiring the system
// library. Lookup collisions can only send additional lanes to tanhf.
// The C++ path certifies every candidate in the accepted input range
// against the running process' scalar function before enabling this.
.macro gate_pick out,offset
    vmovaps ymm\out,[rip+.Lgate_rational+64*\offset]
    vblendvps ymm\out,ymm\out,[rip+.Lgate_rational+64*\offset+32],ymm2
.endm

// Groups of eight, output, input, exception bits, masks (one byte per group).
entry llmcpu_gate8,-1
    vpcmpeqd ymm15,ymm15,ymm15
    vpsrld ymm15,ymm15,1
.p2align 5
.Lgate_group:
    vmovups ymm0,[r8]
    vandps ymm1,ymm0,ymm15
    // All codes outside the certified interval go through the scalar
    // function. Mask them before polynomial evaluation, including NaNs.
    vpsubd ymm13,ymm1,[rip+.Lgate_min]
    vpcmpgtd ymm13,ymm13,[rip+.Lgate_span]
    vpandn ymm1,ymm13,ymm1
    // At or below one, use a quadratic over a linear polynomial in x^2.
    // Both branches share the final division and subtraction.
    vcmpps ymm2,ymm1,[rip+.Lgate_point9],29
    vmulps ymm3,ymm1,ymm1
    gate_pick 4,2
    gate_pick 5,1
    vfmadd213ps ymm4,ymm3,ymm5
    gate_pick 6,0
    gate_pick 7,4
    gate_pick 8,3
    vfmadd213ps ymm4,ymm3,ymm6
    vfmadd213ps ymm7,ymm3,ymm8
    vmulps ymm3,ymm1,ymm3
    vmulps ymm4,ymm3,ymm4
    vcmpps ymm2,ymm1,[rip+.Lgate_one],30
    vblendvps ymm4,ymm4,[rip+.Lgate_two],ymm2

    // Reduce 2*abs(x) to n*log(2)/8+r and approximate expm1(r).
    // Eight principal parts and eight residuals fit in two registers.
    vmulps ymm5,ymm1,[rip+.Lgate_exp]
    vroundps ymm5,ymm5,8
    vaddps ymm6,ymm1,ymm1
    vfmadd231ps ymm6,ymm5,[rip+.Lgate_exp+32]
    vfmadd231ps ymm6,ymm5,[rip+.Lgate_exp+64]
    vcvttps2dq ymm8,ymm5
    vmovaps ymm9,[rip+.Lgate_exp+96]
    vfmadd213ps ymm9,ymm6,[rip+.Lgate_exp+128]
    vfmadd213ps ymm9,ymm6,[rip+.Lgate_exp+160]
    vfmadd213ps ymm9,ymm6,[rip+.Lgate_exp+192]
    vmulps ymm10,ymm6,ymm6
    vfmadd213ps ymm9,ymm10,ymm6
    vpermps ymm11,ymm8,[rip+.Lgate_high]
    vpermps ymm12,ymm8,[rip+.Lgate_low]
    vfmadd213ps ymm9,ymm11,ymm12
    vaddps ymm9,ymm9,ymm11
    vpsrld ymm8,ymm8,3
    vpslld ymm8,ymm8,23
    vpaddd ymm9,ymm9,ymm8
    vaddps ymm9,ymm9,[rip+.Lgate_one]
    vblendvps ymm7,ymm7,ymm9,ymm2
    vminps ymm5,ymm1,[rip+.Lgate_one]
    vdivps ymm4,ymm4,ymm7
    vsubps ymm4,ymm5,ymm4
    vxorps ymm0,ymm0,ymm1
    vxorps ymm4,ymm4,ymm0
    vmovups [rdx],ymm4

    // k = high 17 bits of abs_bits * 0x9e3779b1 (mod 2^32).
    vpmulld ymm5,ymm1,[rip+.Lgate_mul]
    vpsrld ymm5,ymm5,15
    vpsrld ymm6,ymm5,5
    vpcmpeqd ymm8,ymm8,ymm8
    vpxor ymm7,ymm7,ymm7
    vpgatherdd ymm7,[r9+ymm6*4],ymm8
    vpandn ymm5,ymm5,[rip+.Lgate_31]
    vpsllvd ymm7,ymm7,ymm5
    // Calibration must have found zero differences through 1.0.
    vpand ymm7,ymm7,ymm2
    vpor ymm7,ymm7,ymm13
    vmovmskps eax,ymm7
    mov [r10],al
    inc r10
    add r8,32
    add rdx,32
    dec ecx
    jne .Lgate_group
finish llmcpu_gate8

// (groups of eight, output, current, message, tanh(gain), tanh(forget)).
// The two multiplies, subtraction and addition each round separately.
entry llmcpu_ctrl_merge,3,0
    xor eax,eax
.p2align 5
.Lctrl_merge:
    vmovups ymm0,[r8+rax]
    vmovups ymm1,[r10+rax]
    vmulps ymm2,ymm0,[r11+rax]
    vmulps ymm1,ymm1,[r9+rax]
    vsubps ymm0,ymm0,ymm2
    vaddps ymm0,ymm0,ymm1
    vmovups [rdx+rax],ymm0
    add rax,32
    dec ecx
    jne .Lctrl_merge
finish llmcpu_ctrl_merge,0

// Inkling's query projection when the linked FP32 GEMM uses one
// accumulator per group of eight channels. Keep that exact K order.
// (width in floats, scalar result, normalized state, query)
entry llmcpu_depth_score,0,0
    vxorps ymm0,ymm0,ymm0
.p2align 5
.Ldepth_score:
    vmovups ymm1,[r8]
    vfmadd231ps ymm0,ymm1,[r9]
    add r8,32
    add r9,32
    sub ecx,8
    jne .Ldepth_score
    reduce8
finish llmcpu_depth_score,0

// Apply depth attention without transposing the normalized state stack.
// Each vector lane handles a different output channel. A zero pointer
// terminates the list of state rows. The mask selects precisely the terms
// contracted by the linked scalar remainder of ggml_vec_dot_f32.
// (channels divisible by 32, result, row pointers, softmax weights, mask)
entry llmcpu_depth_linear,1,0
    shl ecx,2
.p2align 5
.Ldepth_linear:
    sub ecx,128
    .irp j,0,1,2,3
        vxorps ymm\j,ymm\j,ymm\j
    .endr
    xor eax,eax
    mov r11,[r8]
.Ldepth_term:
    vbroadcastss ymm4,[r9+4*rax]
    bt r10d,eax
    jc .Ldepth_fused
    .irp j,0,1,2,3
        vmulps ymm5,ymm4,[r11+rcx+32*\j]
        vaddps ymm\j,ymm\j,ymm5
    .endr
    jmp .Ldepth_advance
.Ldepth_fused:
    .irp j,0,1,2,3
        vfmadd231ps ymm\j,ymm4,[r11+rcx+32*\j]
    .endr
.Ldepth_advance:
    inc eax
    mov r11,[r8+8*rax]
    test r11,r11
    jne .Ldepth_term
    .irp j,0,1,2,3
        vmovups [rdx+rcx+32*\j],ymm\j
    .endr
    test ecx,ecx
    jne .Ldepth_linear
finish llmcpu_depth_linear,0

// A four-query bank takes ggml's small GEMM path. Its masked load
// zero-pads the depth axis to eight values. Reduce those same lanes
// in a tree with eight independent channel results in each vector.
entry llmcpu_depth_tree,1
    shl ecx,2
.p2align 5
.Ldepth_tree:
    sub ecx,32
    f32_pair_init
    .irp j,0,1,2,3,4,5,6,7
        mov r11,[r8+8*\j]
        vbroadcastss ymm8,[r9+4*\j]
        vfmadd231ps ymm\j,ymm8,[r11+rcx]
        .if \j < 7
            cmp r10d,\j+1
            je .Ldepth_reduce
        .endif
    .endr
.Ldepth_reduce:
    vaddps ymm0,ymm4,ymm0
    vaddps ymm1,ymm5,ymm1
    vaddps ymm2,ymm6,ymm2
    vaddps ymm3,ymm7,ymm3
    vaddps ymm0,ymm0,ymm2
    vaddps ymm1,ymm1,ymm3
    vaddps ymm0,ymm0,ymm1
    vmovups [rdx+rcx],ymm0
    test ecx,ecx
    jne .Ldepth_tree
finish llmcpu_depth_tree

// Eight channels of a four-tap causal convolution. The first three
// vectors are a snapshot of history from the normal state store. Move
// forward in token order, rotating registers instead of materializing
// four transposed windows. The dynamic terms must stay separately
// rounded, even when the static kernel uses contracted multiply-adds.
// (tokens, output, window descriptor, 8 x 4 weights, channel row bytes)
.macro conv_term weight,value,fused
    .if \fused
        vfmadd231ps ymm8,ymm\value,ymm\weight
    .else
        vmulps ymm9,ymm\value,ymm\weight
        vaddps ymm8,ymm8,ymm9
    .endif
.endm
.macro inkling_conv name,fused
entry \name,1
    .irp j,0,1,2,3
        vmovups xmm\j,[r9+16*\j]
        vinsertf128 ymm\j,ymm\j,[r9+64+16*\j],1
    .endr
    vunpcklps ymm4,ymm0,ymm1
    vunpckhps ymm5,ymm0,ymm1
    vunpcklps ymm6,ymm2,ymm3
    vunpckhps ymm7,ymm2,ymm3
    vshufps ymm0,ymm4,ymm6,0x44
    vshufps ymm1,ymm4,ymm6,0xee
    vshufps ymm2,ymm5,ymm7,0x44
    vshufps ymm3,ymm5,ymm7,0xee
    mov rax,[r8]
    mov r9,[r8+8]
    mov r11,[r8+16]
    vbroadcastss ymm11,[r8+24]
    vmovups ymm4,[r8+32]
    vmovups ymm5,[r8+64]
    vmovups ymm6,[r8+96]
.p2align 5
.Lconv_token\@:
    vmovups ymm7,[rax]
    vxorps ymm8,ymm8,ymm8
    conv_term 0,4,\fused
    conv_term 1,5,\fused
    conv_term 2,6,\fused
    conv_term 3,7,\fused
    test r9,r9
    jz .Lconv_base\@
    .irp j,7,6,5,4
        vbroadcastss ymm9,[r9+4*(7-\j)]
        vmulps ymm9,ymm\j,ymm9
        vaddps ymm8,ymm8,ymm9
    .endr
    add r9,r11
.Lconv_base\@:
    vaddps ymm8,ymm7,ymm8
    vmulps ymm8,ymm8,ymm11
    vmovups [rdx],ymm8
    vmovaps ymm4,ymm5
    vmovaps ymm5,ymm6
    vmovaps ymm6,ymm7
    add rax,r10
    add rdx,r10
    dec ecx
    jne .Lconv_token\@
finish \name
.endm
inkling_conv llmcpu_conv4_separate,0
inkling_conv llmcpu_conv4_fused,1

// RMS norm squares are rounded to FP32 before accumulation in FP64.
// Sixteen nonnegative partials break the long scalar dependency. The
// caller verifies that their mean and the serial one round identically.
// (blocks of 32, x) -> double
entry llmcpu_rms_sum,0,0
    .irp i,0,1,2,3
        vxorpd ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lrms_sum:
    .irp off,0,64
        .irp i,0,1,2,3
            vmovups xmm4,[rdx+\off+16*\i]
            vmulps xmm4,xmm4,xmm4
            vcvtps2pd ymm4,xmm4
            vaddpd ymm\i,ymm\i,ymm4
        .endr
    .endr
    add rdx,128
    dec ecx
    jne .Lrms_sum
    vaddpd ymm0,ymm0,ymm2
    vaddpd ymm1,ymm1,ymm3
    vaddpd ymm0,ymm0,ymm1
    vextractf128 xmm1,ymm0,1
    vaddpd xmm0,xmm0,xmm1
    vhaddpd xmm0,xmm0,xmm0
finish llmcpu_rms_sum,0

// (blocks of 32, dst, input, optional channel weights, FP32 scale bits)
// Multiplying scale by weight first could change a rounded result.
.macro rms_scale_loop with_weight
.p2align 5
.Lrms_scale\@:
    .irp i,1,2,3,4
        vmulps ymm\i,ymm0,[r8+32*(\i-1)]
    .endr
    .if \with_weight
        .irp i,1,2,3,4
            vmulps ymm\i,ymm\i,[r9+32*(\i-1)]
        .endr
        add r9,128
    .endif
    .irp i,1,2,3,4
        vmovups [rdx+32*(\i-1)],ymm\i
    .endr
    add r8,128
    add rdx,128
    dec ecx
    jne .Lrms_scale\@
.endm
entry llmcpu_rms_scale,1,0
    vmovd xmm0,r10d
    vbroadcastss ymm0,xmm0
    test r9,r9
    jz .Lrms_plain
    rms_scale_loop 1
    jmp .Lrms_done
.Lrms_plain:
    rms_scale_loop 0
.Lrms_done:
finish llmcpu_rms_scale,0

// (width in bytes, destination, first weight, input, weight stride in bytes, pairs)
entry llmcpu_f32_wide,2
    mov ecx,ecx // zero-extend the Win64 width argument
.Lwide_row:
    f32_pair_init
    mov eax,ecx
.p2align 5
.Lwide_k:
    vmovups ymm8,[r9]
    vmovups ymm9,[r9+32]
    vmovups ymm10,[r9+64]
    vmovups ymm11,[r9+96]
    f32_pair_dot 0,4,8,0
    f32_pair_dot 1,5,9,32
    f32_pair_dot 2,6,10,64
    f32_pair_dot 3,7,11,96
    add r8,128
    add r9,128
    sub eax,128
    jne .Lwide_k
    sub r8,rcx
    sub r9,rcx
    f32_pair_sum
    dec r11d
    jne .Lwide_row
finish llmcpu_f32_wide

// Pack only FP32 matrices whose low 16 bits are zero in every word.
// vpackusdw puts each group of 16 into exactly the lane order needed
// to reverse the transformation with two unpack instructions. The
// caller discards this copy if the final OR reports any discarded bit.
// (groups of 16, destination, original words) -> int, 1 iff reversible
entry llmcpu_pack_upper,0,0
    vpxor ymm5,ymm5,ymm5
.p2align 5
.Lpack_upper:
    vmovdqu ymm0,[r8]
    vmovdqu ymm1,[r8+32]
    vpor ymm4,ymm0,ymm1
    vpsrld ymm0,ymm0,16
    vpsrld ymm1,ymm1,16
    vpor ymm5,ymm5,ymm4
    vpackusdw ymm0,ymm0,ymm1
    vmovdqu [rdx],ymm0
    add r8,64
    add rdx,32
    dec ecx
    jne .Lpack_upper
    vpslld ymm5,ymm5,16
    xor eax,eax
    vptest ymm5,ymm5
    sete al
finish llmcpu_pack_upper,0

// Reinsert the missing zero halfwords while loads from the next two
// rows are in flight. Each unpack restores the *original* FP32 words,
// including negative zero. The input and all four sums stay in FP32.
.macro upper_pair off,a,b,c,d
    vmovdqu ymm10,[r8+\off]
    vmovdqu ymm11,[r8+r10+\off]
    vmovups ymm8,[r9+2*\off]
    vmovups ymm9,[r9+2*\off+32]
    vpunpcklwd ymm12,ymm15,ymm10
    vpunpckhwd ymm13,ymm15,ymm10
    vfmadd231ps ymm\a,ymm8,ymm12
    vfmadd231ps ymm\b,ymm9,ymm13
    vpunpcklwd ymm12,ymm15,ymm11
    vpunpckhwd ymm13,ymm15,ymm11
    vfmadd231ps ymm\c,ymm8,ymm12
    vfmadd231ps ymm\d,ymm9,ymm13
.endm

// (packed width in bytes, output, packed rows, FP32 vector, byte stride, pairs)
entry llmcpu_upper_product,2
    mov ecx,ecx
    vpxor ymm15,ymm15,ymm15
.Lupper_pair:
    f32_pair_init
    mov eax,ecx
.p2align 5
.Lupper_k:
    upper_pair 0,0,1,4,5
    upper_pair 32,2,3,6,7
    add r8,64
    add r9,128
    sub eax,64
    jne .Lupper_k
    sub r8,rcx
    lea rax,[rcx+rcx]
    sub r9,rax
    f32_pair_sum
    dec r11d
    jne .Lupper_pair
finish llmcpu_upper_product
#endif

// Coarse scores for an optional low-rank *draft* projection. The basis
// reduces a hidden vector to rank bytes before this pass. Each signed
// row group is interleaved in 32-value stripes, then eight int32 offsets
// and eight float scales. The offsets cancel the +128 on our unsigned
// input. The remaining positive input scale is common to every score.
// (rank, destination, packed rows, projected input, groups of 8)
vnni_entry llmcpu_sketch8,1
.p2align 5
.Lsketch_group:
    .irp j,0,1,2,3,4,5,6,7
        vpxor ymm\j,ymm\j,ymm\j
    .endr
    xor eax,eax
.p2align 5
.Lsketch_k:
    vmovdqu ymm8,[r9+rax]
    .irp j,0,1,2,3,4,5,6,7
        {vex} vpdpbusd ymm\j,ymm8,[r8+32*\j]
    .endr
    add r8,256
    add eax,32
    cmp eax,ecx
    jb .Lsketch_k
    vphaddd ymm0,ymm0,ymm1
    vphaddd ymm2,ymm2,ymm3
    vphaddd ymm4,ymm4,ymm5
    vphaddd ymm6,ymm6,ymm7
    vphaddd ymm0,ymm0,ymm2
    vphaddd ymm4,ymm4,ymm6
    vperm2i128 ymm1,ymm0,ymm4,0x20
    vperm2i128 ymm2,ymm0,ymm4,0x31
    vpaddd ymm1,ymm1,ymm2
    vpaddd ymm1,ymm1,[r8]
    vcvtdq2ps ymm1,ymm1
    vmulps ymm1,ymm1,[r8+32]
    vmovups [rdx],ymm1
    add r8,64
    add rdx,32
    dec r10d
    jne .Lsketch_group
finish llmcpu_sketch8

// Split z into a sum of eight direction vectors and the remaining h.
// Each update is h <- h - (h . v) v. The bound uses the coefficients
// actually computed here, so even a nonorthogonal basis is valid. Keep
// the residual in FP64 to limit cancellation when h is nearly zero.
// (width divisible by 16, coefficients[8], directions[8][width], h)
entry llmcpu_bound_split,0,0
    shl ecx,2
    mov r10d,8
.Ldirection:
    xor eax,eax
    .irp i,0,1,2,3
        vxorpd ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lproject_dot:
    .irp i,0,1,2,3
        vcvtps2pd ymm4,[r8+rax+16*\i]
        vfmadd231pd ymm\i,ymm4,[r9+2*rax+32*\i]
    .endr
    add eax,64
    cmp eax,ecx
    jb .Lproject_dot
    vaddpd ymm0,ymm0,ymm2
    vaddpd ymm1,ymm1,ymm3
    vaddpd ymm0,ymm0,ymm1
    vextractf128 xmm1,ymm0,1
    vaddpd xmm0,xmm0,xmm1
    vhaddpd xmm0,xmm0,xmm0
    vmovsd [rdx],xmm0
    vbroadcastsd ymm5,xmm0
    xor eax,eax
.p2align 5
.Lproject_residual:
    .irp i,0,1,2,3
        vmovupd ymm\i,[r9+2*rax+32*\i]
        vcvtps2pd ymm4,[r8+rax+16*\i]
        vfnmadd231pd ymm\i,ymm5,ymm4
        vmovupd [r9+2*rax+32*\i],ymm\i
    .endr
    add eax,64
    cmp eax,ecx
    jb .Lproject_residual
    add rdx,8
    add r8,rcx
    dec r10d
    jne .Ldirection
finish llmcpu_bound_split,0

// Eight candidate logits. Each lane owns one vocabulary row. Pack two
// groups of four coefficients per byte stripe and reuse the activation
// broadcasts across rows. Accumulate the *unshifted* high nibbles as
// multiples of 16, so one exact arithmetic shift serves four VNNI dots.
// The final bias compensates for storing q+8 in both halves of the byte.
// (32-value blocks, destination, packed matrix, 64-byte input blocks, tiles)
vnni_entry llmcpu_screen8,1
    shl ecx,6
    vmovdqa ymm14,[rip+.Lnibbles]
.p2align 5
.Lscreen_tile:
    lea r11,[r8+2*rcx]
    vxorps ymm15,ymm15,ymm15
    xor eax,eax
.p2align 5
.Lscreen_k:
    vpbroadcastd ymm0,[r9+rax+32]
    vpxor ymm1,ymm1,ymm1
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
    .irp j,0,1,2,3
        vmovdqu ymm4,[r8+32*\j]
        vpbroadcastd ymm5,[r9+rax+4*\j]
        vpbroadcastd ymm6,[r9+rax+16+4*\j]
        vpand ymm7,ymm14,ymm4
        vpandn ymm8,ymm14,ymm4
        .if \j & 1
            {vex} vpdpbusd ymm2,ymm7,ymm5
            {vex} vpdpbusd ymm3,ymm8,ymm6
        .else
            {vex} vpdpbusd ymm0,ymm7,ymm5
            {vex} vpdpbusd ymm1,ymm8,ymm6
        .endif
    .endr
    vcvtph2ps ymm9,[r11]
    vbroadcastss ymm10,[r9+rax+36]
    vpaddd ymm1,ymm1,ymm3
    vpaddd ymm0,ymm0,ymm2
    vpsrad ymm1,ymm1,4
    vmulps ymm9,ymm9,ymm10
    vpaddd ymm0,ymm0,ymm1
    vcvtdq2ps ymm0,ymm0
    vfmadd231ps ymm15,ymm0,ymm9
    add r8,128
    add r11,16
    add eax,64
    cmp eax,ecx
    jb .Lscreen_k
    vmovups [rdx],ymm15
    mov r8,r11
    add rdx,32
    dec r10d
    jne .Lscreen_tile
finish llmcpu_screen8

// A rank-one component of the vocabulary matrix. Project the original
// quantized input onto the shared vector. Convert individual bytes and
// their scales to double before multiplying. The single rounded output
// is used only by the upper-bound screen, never by the final dot.
// (blocks, unmodified activation records, shared FP32 vector) -> float
entry llmcpu_axis_dot,0,0
    vxorpd ymm0,ymm0,ymm0
    vxorpd ymm1,ymm1,ymm1
    vxorpd ymm2,ymm2,ymm2
.p2align 5
.Laxis_dot:
    vcvtss2sd xmm2,xmm2,[rdx+36]
    vbroadcastsd ymm2,xmm2
    .irp j,0,1,2,3,4,5,6,7
        vpmovsxbd xmm3,dword ptr [rdx+4*\j]
        vcvtdq2pd ymm3,xmm3
        vcvtps2pd ymm4,[r8+16*\j]
        vmulpd ymm4,ymm3,ymm4
        .if (\j & 1)
            vfmadd231pd ymm1,ymm2,ymm4
        .else
            vfmadd231pd ymm0,ymm2,ymm4
        .endif
    .endr
    add rdx,64
    add r8,128
    dec ecx
    jne .Laxis_dot
    vaddpd ymm0,ymm0,ymm1
    vextractf128 xmm1,ymm0,1
    vaddpd xmm0,xmm0,xmm1
    vunpckhpd xmm1,xmm0,xmm0
    vaddsd xmm0,xmm0,xmm1
    vcvtsd2ss xmm0,xmm0,xmm0
finish llmcpu_axis_dot,0

// (tiles, estimates, FP16 coefficients, address of projection)
entry llmcpu_axis_add,0,0
    vbroadcastss ymm0,[r9]
.p2align 5
.Laxis_add:
    vcvtph2ps ymm1,[r8]
    vfmadd213ps ymm1,ymm0,[rdx]
    vmovups [rdx],ymm1
    add r8,16
    add rdx,32
    dec ecx
    jne .Laxis_add
finish llmcpu_axis_add,0

// Each two-bit code c represents S*(16*c-b)/16. The low four
// bits of the stored binary16 S encode b-16. No separate offset
// stream. An input block supplies -sum(x) and its scale divided by
// 16. Carry the four powers of four through the integer dot products.
// In the second form each octet shares a parity bit. A reversal of
// the entire column fixes the fourth bit to zero. The three low bits of
// S index eight exact integer corrections prepared from x. The remaining
// codes are two-bit fields in both forms, so the weight traffic is equal.
.macro affine_screen name, lattice
vnni_entry \name,1
    shl ecx,6
    vmovdqa ymm10,[rip+.Laffine_mask]
    vpsllw ymm11,ymm10,2
    vpsllw ymm12,ymm10,4
    vpsllw ymm13,ymm10,6
    .if !\lattice
        vmovdqa ymm14,[rip+.Laffine_offset]
    .endif
.p2align 5
.Laffine_tile\@:
    lea r11,[r8+rcx]
    vxorps ymm15,ymm15,ymm15
    xor eax,eax
.p2align 5
.Laffine_block\@:
    vpmovzxwd ymm6,XMMWORD PTR [r11]
    .if \lattice
        vpmovsxwd ymm7,[r9+rax+40]
        vpermd ymm6,ymm6,ymm7
    .else
        vpbroadcastd ymm7,[r9+rax+32]
        vpand ymm6,ymm6,ymm14
        vpaddd ymm6,ymm6,[rip+.Laffine_base]
        vpmulld ymm6,ymm6,ymm7
    .endif
    vpxor ymm0,ymm0,ymm0
    vpxor ymm1,ymm1,ymm1
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
    .irp j,0,1
        vmovdqu ymm4,[r8+32*\j]
        .irp t,0,1,2,3
            vpbroadcastd ymm5,[r9+rax+16*\j+4*\t]
            vpand ymm8,ymm4,ymm1\t
            {vex} vpdpbusd ymm\t,ymm8,ymm5
        .endr
    .endr
    vcvtph2ps ymm9,[r11]
    vbroadcastss ymm7,[r9+rax+36]
    vpslld ymm0,ymm0,2
    .if \lattice
        vpsrad ymm2,ymm2,2
        vpsrad ymm3,ymm3,4
    .else
        vpsrad ymm3,ymm3,2
    .endif
    vpaddd ymm0,ymm0,ymm1
    vpaddd ymm3,ymm3,ymm2
    .if !\lattice
        vpslld ymm0,ymm0,2
    .endif
    vpaddd ymm6,ymm6,ymm3
    vpaddd ymm0,ymm0,ymm6
    vmulps ymm9,ymm9,ymm7
    vcvtdq2ps ymm0,ymm0
    vfmadd231ps ymm15,ymm0,ymm9
    add r8,64
    add r11,16
    add eax,64
    cmp eax,ecx
    jb .Laffine_block\@
    vmovups [rdx],ymm15
    mov r8,r11
    add rdx,32
    dec r10d
    jne .Laffine_tile\@
finish \name
.endm
affine_screen llmcpu_screen2,0
affine_screen llmcpu_lattice2,1

// The three-byte representation of eight coefficients keeps two
// ordinary 3-bit fields in each byte. The spare two bits of each byte
// form two more fields. Preserve the 8x and 32x factors until after the
// integer dots so no per-weight scalar extraction or rounding is needed.
vnni_entry llmcpu_screen3,1
    mov eax,0x07070707
    vmovd xmm12,eax
    vpbroadcastd ymm12,xmm12
    vpsllw ymm13,ymm12,3
    vpor ymm14,ymm12,ymm13
    vpcmpeqd ymm11,ymm11,ymm11
    vpxor ymm14,ymm14,ymm11
    mov eax,0x20202020
    vmovd xmm11,eax
    vpbroadcastd ymm11,xmm11
    shl ecx,6
.p2align 5
.Ls3_tile:
    mov r11d,ecx
    shr r11d,1
    add r11,rcx
    add r11,r8
    vxorps ymm15,ymm15,ymm15
    xor eax,eax
.p2align 5
.Ls3_k:
    vpbroadcastd ymm0,[r9+rax+32]
    vpxor ymm1,ymm1,ymm1
    vpxor ymm2,ymm2,ymm2
    vmovdqu ymm4,[r8]
    vmovdqu ymm5,[r8+32]
    vmovdqu ymm6,[r8+64]
    .irp v,4,5,6
        vpand ymm7,ymm\v,ymm12
        vpand ymm8,ymm\v,ymm13
        vpbroadcastd ymm9,[r9+rax+8*(\v-4)]
        vpbroadcastd ymm10,[r9+rax+8*(\v-4)+4]
        {vex} vpdpbusd ymm0,ymm7,ymm9
        {vex} vpdpbusd ymm1,ymm8,ymm10
    .endr
    vpand ymm4,ymm4,ymm14
    vpand ymm5,ymm5,ymm14
    vpsrlw ymm7,ymm6,1
    vpsrlw ymm8,ymm6,2
    vpand ymm7,ymm7,ymm11
    vpand ymm8,ymm8,ymm11
    vpor ymm4,ymm4,ymm7
    vpor ymm5,ymm5,ymm8
    vpbroadcastd ymm9,[r9+rax+24]
    vpbroadcastd ymm10,[r9+rax+28]
    {vex} vpdpbusd ymm2,ymm4,ymm9
    {vex} vpdpbusd ymm2,ymm5,ymm10
    vcvtph2ps ymm7,[r11]
    vbroadcastss ymm8,[r9+rax+36]
    vpsrad ymm1,ymm1,3
    vpsrad ymm2,ymm2,5
    vpaddd ymm0,ymm0,ymm1
    vmulps ymm7,ymm7,ymm8
    vpaddd ymm0,ymm0,ymm2
    vcvtdq2ps ymm0,ymm0
    vfmadd231ps ymm15,ymm0,ymm7
    add r8,96
    add r11,16
    add eax,64
    cmp eax,ecx
    jb .Ls3_k
    vmovups [rdx],ymm15
    mov r8,r11
    add rdx,32
    dec r10d
    jne .Ls3_tile
finish llmcpu_screen3

// Score two proposals against the same three-bit vocabulary tile. Each
// field is unpacked once, then multiplied by two independent broadcasts.
// Preserve the single-column integer shifts, scale product and FMA order.
// (blocks, output, weights, two 256-block input arrays, tiles, column bytes)
vnni_entry llmcpu_screen3_pair,2
    vmovq xmm11,r11
    mov eax,0x07070707
    vmovd xmm12,eax
    vpbroadcastd ymm12,xmm12
    vpsllw ymm13,ymm12,3
    shl ecx,6
.p2align 5
.Ls3p_tile:
    mov r11d,ecx
    shr r11d,1
    add r11,rcx
    add r11,r8
    vxorps ymm14,ymm14,ymm14
    vxorps ymm15,ymm15,ymm15
    xor eax,eax
.p2align 5
.Ls3p_k:
    vpbroadcastd ymm0,[r9+rax+32]
    vpbroadcastd ymm3,[r9+rax+16384+32]
    vpxor ymm1,ymm1,ymm1
    vpxor ymm4,ymm4,ymm4
    vmovdqu ymm6,[r8]
    vmovdqu ymm7,[r8+32]
    vmovdqu ymm8,[r8+64]
    .irp v,6,7,8
        vpand ymm10,ymm\v,ymm12
        vpbroadcastd ymm9,[r9+rax+8*(\v-6)]
        {vex} vpdpbusd ymm0,ymm10,ymm9
        vpbroadcastd ymm9,[r9+rax+16384+8*(\v-6)]
        {vex} vpdpbusd ymm3,ymm10,ymm9
        vpand ymm10,ymm\v,ymm13
        vpbroadcastd ymm9,[r9+rax+8*(\v-6)+4]
        {vex} vpdpbusd ymm1,ymm10,ymm9
        vpbroadcastd ymm9,[r9+rax+16384+8*(\v-6)+4]
        {vex} vpdpbusd ymm4,ymm10,ymm9
    .endr
    vpxor ymm2,ymm2,ymm2
    vpxor ymm5,ymm5,ymm5
    vpand ymm6,ymm6,[rip+.Ls3p_top]
    vpand ymm7,ymm7,[rip+.Ls3p_top]
    vpsrlw ymm9,ymm8,1
    vpsrlw ymm10,ymm8,2
    vpand ymm9,ymm9,[rip+.Ls3p_bit]
    vpand ymm10,ymm10,[rip+.Ls3p_bit]
    vpor ymm6,ymm6,ymm9
    vpor ymm7,ymm7,ymm10
    .irp v,6,7
        vpbroadcastd ymm9,[r9+rax+24+4*(\v-6)]
        vpbroadcastd ymm10,[r9+rax+16384+24+4*(\v-6)]
        {vex} vpdpbusd ymm2,ymm\v,ymm9
        {vex} vpdpbusd ymm5,ymm\v,ymm10
    .endr
    vcvtph2ps ymm6,[r11]
    vbroadcastss ymm7,[r9+rax+36]
    vbroadcastss ymm8,[r9+rax+16384+36]
    vpsrad ymm1,ymm1,3
    vpsrad ymm4,ymm4,3
    vpsrad ymm2,ymm2,5
    vpsrad ymm5,ymm5,5
    vpaddd ymm0,ymm0,ymm1
    vpaddd ymm3,ymm3,ymm4
    vmulps ymm7,ymm7,ymm6
    vmulps ymm8,ymm8,ymm6
    vpaddd ymm0,ymm0,ymm2
    vpaddd ymm3,ymm3,ymm5
    vcvtdq2ps ymm0,ymm0
    vcvtdq2ps ymm3,ymm3
    vfmadd231ps ymm14,ymm0,ymm7
    vfmadd231ps ymm15,ymm3,ymm8
    add r8,96
    add r11,16
    add eax,64
    cmp eax,ecx
    jb .Ls3p_k
    vmovq rax,xmm11
    vmovups [rdx],ymm14
    vmovups [rdx+rax],ymm15
    mov r8,r11
    add rdx,32
    dec r10d
    jne .Ls3p_tile
finish llmcpu_screen3_pair
.p2align 5
.Ls3p_top:
    .fill 32,1,0xc0
.Ls3p_bit:
    .fill 32,1,0x20

// Unpack a three-bit tile once and score four independent columns.
// Eight consecutive stripes of each row occupy three packed stripes.
// Four independent integer accumulators hide the VNNI dependency.
// The largest biased dot fits comfortably in int32. No integer
// rounding occurs before the original scale product and ordered FMA.
.macro four_screen_dot stripe
    .irp a,0,1,2,3
        vpbroadcastd ymm13,[r9+rax+16384*\a+4*(\stripe)]
        {vex} vpdpbusd ymm\a,ymm11,ymm13
    .endr
.endm
.macro four_screen_acc a,b
    vbroadcastss ymm10,[r9+rax+16384*\a+36]
    vmulps ymm10,ymm10,ymm8
    vcvtdq2ps ymm\a,ymm\a
    vfmadd231ps ymm\b,ymm\a,ymm10
.endm
vnni_entry llmcpu_screen3_quad,2
    mov eax,0x01010101
    vmovd xmm15,eax
    vpbroadcastd ymm15,xmm15
    mov eax,0x07070707
    vmovd xmm12,eax
    vpbroadcastd ymm12,xmm12
    vpxor ymm14,ymm12,ymm15
    // The high half of r10 holds the column stride in bytes. The
    // low half counts groups of eight rows. All input records have
    // 64 bytes and each column reserves space for 256 records.
    shl r11,32
    or r10,r11
    shl ecx,6
.p2align 5
.Ls3q_tile:
    mov r11d,ecx
    shr r11d,1
    add r11,rcx
    add r11,r8
    vxorps ymm4,ymm4,ymm4
    vxorps ymm5,ymm5,ymm5
    vxorps ymm6,ymm6,ymm6
    vxorps ymm7,ymm7,ymm7
    xor eax,eax
.p2align 5
.Ls3q_k:
    .irp a,0,1,2,3
        vpbroadcastd ymm\a,[r9+rax+16384*\a+32]
    .endr
    vmovdqu ymm8,[r8]
    vmovdqu ymm9,[r8+32]
    vmovdqu ymm10,[r8+64]
    .irp v,8,9,10
        vpand ymm11,ymm\v,ymm12
        four_screen_dot 2*(\v-8)
        vpsrlw ymm11,ymm\v,3
        vpand ymm11,ymm11,ymm12
        four_screen_dot 2*(\v-8)+1
    .endr
    .irp v,8,9
        vpsrlw ymm11,ymm\v,5
        vpsrlw ymm13,ymm10,6+(\v-8)
        vpand ymm11,ymm11,ymm14
        vpand ymm13,ymm13,ymm15
        vpor ymm11,ymm11,ymm13
        four_screen_dot 6+(\v-8)
    .endr
    vcvtph2ps ymm8,[r11]
    four_screen_acc 0,4
    four_screen_acc 1,5
    four_screen_acc 2,6
    four_screen_acc 3,7
    add r8,96
    add r11,16
    add eax,64
    cmp eax,ecx
    jb .Ls3q_k
    mov r8,r11
    mov r11,r10
    shr r11,32
    vmovups [rdx],ymm4
    vmovups [rdx+r11],ymm5
    vmovups [rdx+2*r11],ymm6
    lea r11,[r11+2*r11]
    vmovups [rdx+r11],ymm7
    add rdx,32
    sub r10,1
    test r10d,r10d
    jne .Ls3q_tile
finish llmcpu_screen3_quad
.purgem four_screen_dot
.purgem four_screen_acc

#ifndef LLMCPU_VL
// Paired binary64 evaluation of exp(-g), then the reference binary32
// conversion, addition and division. Mark lanes near any binary32
// rounding midpoint so the caller can use its original scalar expf.
// (number of vectors, result, input, byte masks)
entry llmcpu_sigmoid8,0
    vmovapd ymm10,[rip+.Lsig_bias]
    vmovapd ymm11,[rip+.Lsig_inv]
    vmovapd ymm12,[rip+.Lsig_ln2]
    vmovaps ymm13,[rip+.Lsig_one]
    vmovdqa ymm14,[rip+.Lsig_mag]
    vmovdqa ymm15,[rip+.Lsig_sign]
.p2align 5
.Lsig_loop:
    vmovups ymm0,[r8]
    vpand ymm9,ymm0,ymm14
    vpsubd ymm9,ymm9,[rip+.Lsig_min]
    // Inside iff 0 <= abs(g)-first < end-first in unsigned arithmetic.
    // Move the unsigned comparison to signed space for AVX2.
    vpxor ymm9,ymm9,ymm15
    vpcmpgtd ymm9,ymm9,[rip+.Lsig_limit]
    vandnps ymm0,ymm9,ymm0
    vextractf128 xmm2,ymm0,1
    vcvtps2pd ymm1,xmm0
    vcvtps2pd ymm2,xmm2
    // The low bits of the biased doubles encode n = round(-g/ln(2)).
    // Shift before removing the bias. No integer conversion is needed.
    vmovapd ymm3,ymm10
    vmovapd ymm4,ymm10
    vfmadd231pd ymm3,ymm1,ymm11
    vfmadd231pd ymm4,ymm2,ymm11
    vpsllq ymm5,ymm3,52
    vpsllq ymm6,ymm4,52
    vsubpd ymm3,ymm3,ymm10
    vsubpd ymm4,ymm4,ymm10
    vfmsub231pd ymm1,ymm3,ymm12
    vfmsub231pd ymm2,ymm4,ymm12
    vmovapd ymm3,[rip+.Lsig_p8]
    vmovapd ymm4,ymm3
    .irp i,7,6,5,4,3,2,1,0
        vmovapd ymm7,[rip+.Lsig_p\i]
        vfmadd213pd ymm3,ymm1,ymm7
        vfmadd213pd ymm4,ymm2,ymm7
    .endr
    vpaddq ymm3,ymm3,ymm5
    vpaddq ymm4,ymm4,ymm6
    vshufps ymm5,ymm3,ymm4,0x88
    vcvtpd2ps xmm3,ymm3
    vcvtpd2ps xmm4,ymm4
    vinsertf128 ymm3,ymm3,xmm4,1
    vaddps ymm3,ymm3,ymm13
    vdivps ymm3,ymm13,ymm3
    // 29 bits drop when reducing a normal binary64 to binary32.
    // Recenter the low 29 around the halfway point. One full ULP
    // scales to 2^32 and the guard has radius 2^-10 ULP. Exactly
    // representable values may also be marked (abs(INT_MIN)).
    vpermq ymm5,ymm5,0xd8
    vpslld ymm5,ymm5,3
    vpxor ymm5,ymm5,ymm15
    vpabsd ymm5,ymm5
    vmovdqa ymm6,[rip+.Lsig_guard]
    vpcmpgtd ymm5,ymm6,ymm5
    vpor ymm9,ymm9,ymm5
    vmovmskps eax,ymm9
    mov [r9],al
    vmovups [rdx],ymm3
    add r8,32
    add rdx,32
    inc r9
    dec ecx
    jne .Lsig_loop
finish llmcpu_sigmoid8

// Chebyshev interpolation at the nine roots of T9 scaled to
// [-ln(2)/2,ln(2)/2]. The runtime checks the resulting instruction
// sequence against this process's library over the whole fast domain.
.p2align 5
.Lsig_bias: .double 6755399441055744.0,6755399441055744.0,6755399441055744.0,6755399441055744.0
.Lsig_inv:  .rept 4
    .double -1.4426950408889634074
.endr
.Lsig_ln2:  .rept 4
    .double -0.69314718055994530942
.endr
.Lsig_one:   .fill 8,4,0x3f800000
.Lsig_sign:  .fill 8,4,0x80000000
.Lsig_mag:   .fill 8,4,0x7fffffff
.Lsig_min:   .fill 8,4,0x39800000
.Lsig_limit: .fill 8,4,0x887fffff
.Lsig_guard: .fill 8,4,0x00400001
.Lsig_p0: .rept 4
    .double 1.0
.endr
.Lsig_p1: .rept 4
    .double 0.9999999999797852
.endr
.Lsig_p2: .rept 4
    .double 0.49999999999797934
.endr
.Lsig_p3: .rept 4
    .double 0.16666666891045775
.endr
.Lsig_p4: .rept 4
    .double 0.041666666890957
.endr
.Lsig_p5: .rept 4
    .double 0.008333266097949614
.endr
.Lsig_p6: .rept 4
    .double 0.0013888821677630362
.endr
.Lsig_p7: .rept 4
    .double 0.00019915866926782682
.endr
.Lsig_p8: .rept 4
    .double 0.00002487616402262597
.endr

// Four contiguous hyper-connection input streams. The matching sigmoid
// values have already been corrected and arranged in 128-float strips.
// Preserve this build's four separate products or contracted FMAs.
// (vectors, destination, x, sigmoid, x stride in bytes, scale pointer)
.macro stream_reduce name, fused
entry \name,2,0
    vbroadcastss ymm4,[r11]
    lea r11,[r8+2*r10]
    vxorps ymm5,ymm5,ymm5
.p2align 4
.Lstream_loop\@:
    vmovups ymm0,[r8]
    vmovups ymm1,[r8+r10]
    vmovups ymm2,[r11]
    vmovups ymm3,[r11+r10]
    .if \fused
        vfmadd132ps ymm0,ymm5,[r9]
    .else
        vmulps ymm0,ymm0,[r9]
        vaddps ymm0,ymm0,ymm5
    .endif
    .irp i,1,2,3
        .if \fused
            vfmadd231ps ymm0,ymm\i,[r9+512*\i]
        .else
            vmulps ymm\i,ymm\i,[r9+512*\i]
            vaddps ymm0,ymm0,ymm\i
        .endif
    .endr
    vmulps ymm0,ymm0,ymm4
    vmovups [rdx],ymm0
    add r8,32
    add r9,32
    add r11,32
    add rdx,32
    dec ecx
    jne .Lstream_loop\@
finish \name,0
.endm
stream_reduce llmcpu_hc4_separate,0
stream_reduce llmcpu_hc4_fused,1
#endif

// Eight sign bits per byte, in planes 32 activation bytes apart. Move
// one plane to bit 7 for VNNI. Keep three independent chains without
// Win64 saves. The final division is exact, even for negative sums.
// 8192 * 128 * 128 fits in int32, including every intermediate sum.
// (blocks of 256, packed signs, signed activation) -> sum at positive bits
vnni_entry llmcpu_sign_dot,0,0
    vpxor ymm0,ymm0,ymm0
    vpxor ymm1,ymm1,ymm1
    vpxor ymm2,ymm2,ymm2
    vmovdqa ymm4,[rip+.Lsign_bit]
.p2align 4
.Lsign_loop:
    vmovdqu ymm3,[rdx]
    .irp i,0,1,2,3,4,5,6,7
        .if \i == 7
            vpand ymm5,ymm3,ymm4
        .else
            vpsllw ymm5,ymm3,7-\i
            vpand ymm5,ymm5,ymm4
        .endif
        .if \i%3 == 0
            {vex} vpdpbusd ymm0,ymm5,[r8+32*\i]
        .elseif \i%3 == 1
            {vex} vpdpbusd ymm1,ymm5,[r8+32*\i]
        .else
            {vex} vpdpbusd ymm2,ymm5,[r8+32*\i]
        .endif
    .endr
    add rdx,32
    add r8,256
    dec ecx
    jne .Lsign_loop
    vpaddd ymm0,ymm0,ymm1
    vpaddd ymm0,ymm0,ymm2
    vextracti128 xmm1,ymm0,1
    vpaddd xmm0,xmm0,xmm1
    vpshufd xmm1,xmm0,0x4e
    vpaddd xmm0,xmm0,xmm1
    vpshufd xmm1,xmm0,0xb1
    vpaddd xmm0,xmm0,xmm1
    vmovd eax,xmm0
    sar eax,7
finish llmcpu_sign_dot,0
.p2align 5
.Lsign_bit:
    .fill 32,1,128

#ifndef LLMCPU_VL
// Offline fit of the three-bit estimates. Each row starts with seven
// choices of sign and scale. For a fixed integer vector q, rank the fits
// by the energy they explain, (w' D^2 q)^2 / (q' D^2 q), in each block.
// Preserve the integer vector that produced the scale, even at ties.
.macro fit_sum vec,lo,tmp
    vextractf128 \tmp,\vec,1
    vaddps \lo,\lo,\tmp
    vmovhlps \tmp,\lo,\lo
    vaddps \lo,\lo,\tmp
    vshufps \tmp,\lo,\lo,0x55
    vaddss \lo,\lo,\tmp
.endm
.macro fit_lane w,q,off
    vmulps ymm10,\w,ymm11
    vroundps ymm10,ymm10,8
    vmaxps ymm10,ymm10,ymm12
    vminps \q,ymm10,ymm13
    vmulps ymm10,\q,[r9+\off]
    vfmadd231ps ymm9,ymm10,\q
    vfmadd231ps ymm8,ymm10,\w
.endm
entry llmcpu_fit_blocks,-1
    vbroadcastss ymm12,DWORD PTR [rip+.Lfit_min]
    vbroadcastss ymm13,DWORD PTR [rip+.Lfit_max]
.Lfit_next:
    .irp i,0,1,2,3
        vmovups ymm\i,[r8+32*\i]
    .endr
    vmaxps ymm4,ymm0,ymm1
    vmaxps ymm5,ymm2,ymm3
    vminps ymm6,ymm0,ymm1
    vminps ymm7,ymm2,ymm3
    vmaxps ymm4,ymm4,ymm5
    vminps ymm6,ymm6,ymm7
    vextractf128 xmm5,ymm4,1
    vextractf128 xmm7,ymm6,1
    vmaxps xmm4,xmm4,xmm5
    vminps xmm6,xmm6,xmm7
    .irp mask,0x4e,0xb1
        vshufps xmm5,xmm4,xmm4,\mask
        vshufps xmm7,xmm6,xmm6,\mask
        vmaxps xmm4,xmm4,xmm5
        vminps xmm6,xmm6,xmm7
    .endr
    vxorps xmm7,xmm7,xmm7
    vsubss xmm14,xmm7,xmm6
    vucomiss xmm4,xmm14
    jbe .Lfit_sign
    vsubss xmm14,xmm7,xmm4
.Lfit_sign:
    vmovaps xmm15,xmm12
    lea r11,[rip+.Lfit_starts]
.Lfit_start:
    vmulss xmm11,xmm14,[r11]
    mov eax,5
.Lfit_iter:
    vxorps xmm8,xmm8,xmm8
    vxorps xmm9,xmm9,xmm9
    vucomiss xmm11,xmm8
    je .Lfit_inv
    vmovss xmm10,[rip+.Lgate_one]
    vdivss xmm11,xmm10,xmm11
.Lfit_inv:
    vbroadcastss ymm11,xmm11
    fit_lane ymm0,ymm4,0
    fit_lane ymm1,ymm5,32
    fit_lane ymm2,ymm6,64
    fit_lane ymm3,ymm7,96
    fit_sum ymm8,xmm8,xmm10
    fit_sum ymm9,xmm9,xmm10
    vmaxss xmm9,xmm9,[rip+.Lfit_floor]
    vdivss xmm11,xmm8,xmm9
    dec eax
    jne .Lfit_iter
    vmulss xmm8,xmm11,xmm8
    vucomiss xmm8,xmm15
    jbe .Lfit_skip
    vmovaps xmm15,xmm8
    vmovss [r10],xmm11
    vmovups [rdx],ymm4
    vmovups [rdx+32],ymm5
    vmovups [rdx+64],ymm6
    vmovups [rdx+96],ymm7
.Lfit_skip:
    add r11,4
    cmp DWORD PTR [r11],0
    jne .Lfit_start
    add r8,128
    add r9,128
    add rdx,128
    add r10,4
    dec ecx
    jne .Lfit_next
finish llmcpu_fit_blocks

// One sweep of integer coordinate descent. Keep p=V D(w-sq) in ymm0.
// Remove the old residual, minimize the resulting one-variable convex
// quadratic on [-4,3] intersected with the integers, then put it back.
// Layout of each column is eight directions, D_i, 1/(1/lambda+v_i'v_i).
.macro fit_sweep name, affine
entry \name,3
    vmovups ymm0,[r11]
.Lfit_group\@:
    vmovss xmm7,[r10]
    vxorps xmm6,xmm6,xmm6
    vucomiss xmm7,xmm6
    je .Lfit_zero\@
    .if \affine
        // The offset is the negative residue of any lattice point.
        vcvttss2si eax,DWORD PTR [rdx]
        neg eax
        and eax,15
        add eax,16
        vcvtsi2ss xmm8,xmm6,eax
        vmovss xmm9,[rip+.Lfit_step]
        vmovss xmm10,[rip+.Lfit_reciprocal]
    .endif
    mov eax,32
.Lfit_code\@:
    .if \affine == 2
        // A lattice group can choose a separate residue for each
        // octet while retaining one shared scale for all 32 entries.
        test eax,7
        jne .Lsame_octet\@
        vcvttps2dq xmm8,[rdx]
        vpxor xmm11,xmm11,xmm11
        vpsubd xmm8,xmm11,xmm8
        vpand xmm8,xmm8,[rip+.Laffine_offset]
        vpor xmm8,xmm8,[rip+.Laffine_base]
        vcvtdq2ps xmm8,xmm8
.Lsame_octet\@:
    .endif
    vmulss xmm1,xmm7,[r9+32]
    vmovss xmm2,[r8]
    vmovups ymm3,[r9]
    vmovss xmm4,[rdx]
    vfnmadd213ss xmm4,xmm1,xmm2
    vbroadcastss ymm4,xmm4
    vfnmadd231ps ymm0,ymm3,ymm4
    vmulps ymm4,ymm0,ymm3
    fit_sum ymm4,xmm4,xmm5
    vfmadd132ss xmm4,xmm2,[r9+36]
    vdivss xmm4,xmm4,xmm1
    .if \affine
        vaddss xmm4,xmm4,xmm8
        vmulss xmm4,xmm4,xmm10
        vroundss xmm4,xmm4,xmm4,8
        vmaxss xmm4,xmm4,xmm6
        vminss xmm4,xmm4,[rip+.Lfit_max]
        vfmsub132ss xmm4,xmm8,xmm9
    .else
    vroundss xmm4,xmm4,xmm4,8
    vmaxss xmm4,xmm4,[rip+.Lfit_min]
    vminss xmm4,xmm4,[rip+.Lfit_max]
    .endif
    vmovss [rdx],xmm4
    vfnmadd213ss xmm4,xmm1,xmm2
    vbroadcastss ymm4,xmm4
    vfmadd231ps ymm0,ymm3,ymm4
    add r8,4
    add r9,40
    add rdx,4
    dec eax
    jne .Lfit_code\@
    jmp .Lfit_advance\@
.Lfit_zero\@:
    add r8,128
    add r9,1280
    add rdx,128
.Lfit_advance\@:
    add r10,4
    dec ecx
    jne .Lfit_group\@
finish \name
.endm
fit_sweep llmcpu_fit_codes,0
fit_sweep llmcpu_fit_affine_codes,1
fit_sweep llmcpu_fit_lattice_codes,2
.purgem fit_sum
.purgem fit_lane
#endif

// Bounded mixed-precision estimate. Eight calibrated columns use three
// bits and the other 24 use two, with a common bias of four. Decode the
// latter as twice the stored integer, before applying the shared scale.
// 8 rows x (8*3+24*2) bits occupy 72 bytes, followed across the tile by
// 16 bytes of half scales per block. Exact rescoring uses the GGUF.
vnni_entry llmcpu_screen_mixed,1
    vpbroadcastd ymm10,[rip+.Lm3low]
    vpsllw ymm11,ymm10,3
    vpbroadcastd ymm12,[rip+.Lm2low]
    vpsllw ymm13,ymm12,2
    vpsllw ymm14,ymm12,6
    shl ecx,6
.p2align 5
.Lsm_tile:
    mov r11d,ecx
    shr r11d,3
    add r11,rcx
    add r11,r8
    vxorps ymm15,ymm15,ymm15
    xor eax,eax
.p2align 5
.Lsm_k:
    vmovdqu ymm6,[r8]
    vmovdqu ymm7,[r8+32]
    vpbroadcastq ymm8,[r8+64]
    // Each byte x encodes the last four 2-bit codes. Duplicate it
    // into two words, retain opposite nibbles and spread the pairs
    // 6 bits apart. Both results land at bits 4..5 in each byte.
    vpshufb ymm8,ymm8,[rip+.Lmix_dup]
    vpand ymm8,ymm8,[rip+.Lmix_nibble]
    vpmullw ymm8,ymm8,[rip+.Lmix_spread]
    vpand ymm8,ymm8,[rip+.Lmix_30]
    vpbroadcastd ymm0,[r9+rax+32]
    vpxor ymm1,ymm1,ymm1
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
    vpxor ymm4,ymm4,ymm4
    // A single shift by 3 handles a 3-bit field at bit 3 and
    // both 2-bit fields at bit 4. The sum is a multiple of 8.
    .irp j,0,1,2,3,4,5,6,7
        vpbroadcastd ymm9,[r9+rax+4*\j]
        .if \j==0
            vpand ymm5,ymm6,ymm10
            {vex} vpdpbusd ymm0,ymm5,ymm9
        .elseif \j==1
            vpand ymm5,ymm6,ymm11
            {vex} vpdpbusd ymm1,ymm5,ymm9
        .elseif \j==2
            vpand ymm5,ymm6,ymm14
            {vex} vpdpbusd ymm2,ymm5,ymm9
        .elseif \j==3
            vpand ymm5,ymm7,ymm12
            {vex} vpdpbusd ymm3,ymm5,ymm9
        .elseif \j==4
            vpand ymm5,ymm7,ymm13
            {vex} vpdpbusd ymm4,ymm5,ymm9
        .elseif \j==5
            vpand ymm5,ymm7,[rip+.Lmix_30]
            {vex} vpdpbusd ymm1,ymm5,ymm9
        .elseif \j==6
            vpand ymm5,ymm7,ymm14
            {vex} vpdpbusd ymm2,ymm5,ymm9
        .else
            {vex} vpdpbusd ymm1,ymm8,ymm9
        .endif
    .endr
    vcvtph2ps ymm7,[r11]
    vbroadcastss ymm8,[r9+rax+36]
    vpsrad ymm1,ymm1,3
    vpsrad ymm2,ymm2,5
    vpslld ymm3,ymm3,1
    vpsrad ymm4,ymm4,1
    vpaddd ymm0,ymm0,ymm1
    vpaddd ymm3,ymm3,ymm4
    vmulps ymm7,ymm7,ymm8
    vpaddd ymm0,ymm0,ymm2
    vpaddd ymm0,ymm0,ymm3
    vcvtdq2ps ymm0,ymm0
    vfmadd231ps ymm15,ymm0,ymm7
    add r8,72
    add r11,16
    add eax,64
    cmp eax,ecx
    jb .Lsm_k
    vmovups [rdx],ymm15
    mov r8,r11
    add rdx,32
    dec r10d
    jne .Lsm_tile
finish llmcpu_screen_mixed


#ifndef LLMCPU_VL
// Broadcast one residual stream's mixing coefficient over 32 FP32
// coordinates at a time. The original multiply rounds before the add.
// (groups of 32, destination, block output, residual, coefficient)
entry llmcpu_hc_row,3,0
    vbroadcastss ymm4,[r10]
.p2align 5
.Lhc_row:
    .irp i,0,1,2,3
        vmulps ymm\i,ymm4,[r8+32*\i]
    .endr
    .irp i,0,1,2,3
        vaddps ymm\i,ymm\i,[r9+32*\i]
        vmovups [rdx+32*\i],ymm\i
    .endr
    add r8,128
    add r9,128
    add rdx,128
    dec ecx
    jne .Lhc_row
finish llmcpu_hc_row,0

// One gated delta update in an independent stripe of 128-wide state
// rows. Match the original FP32 order for decay, both dot products,
// the residual and the outer product. The second pass recomputes the
// cheap decay multiply, avoiding a temporary write of the entire state.
// (row pairs, attention output, state [rows, 128], step parameters)
entry llmcpu_delta128,0
    mov r10,[r9]
    vmovq xmm12,[r9+16]
    mov rax,[r9+40]
    vbroadcastss ymm15,[r9+24]
.p2align 5
.Ldelta_rows:
    f32_pair_init
    .irp j,0,128,256,384
        .irp i,0,1,2,3
            vmulps ymm8,ymm15,[rax+\j+32*\i]
            vmulps ymm9,ymm15,[rax+\j+32*\i+512]
            vmovups ymm10,[r10+\j+32*\i]
            vfmadd231ps ymm\i,ymm8,ymm10
            .if \i == 0
                vfmadd231ps ymm4,ymm9,ymm10
            .elseif \i == 1
                vfmadd231ps ymm5,ymm9,ymm10
            .elseif \i == 2
                vfmadd231ps ymm6,ymm9,ymm10
            .else
                vfmadd231ps ymm7,ymm9,ymm10
            .endif
        .endr
    .endr
    f32_pair_reduce
    vmovq r11,xmm12
    vmovq xmm1,[r11]
    add r11,8
    vmovq xmm12,r11
    mov r11,[r9+8]
    vsubps xmm1,xmm1,xmm0
    vbroadcastss xmm2,[r9+28]
    vmulps xmm1,xmm1,xmm2
    vshufps xmm2,xmm1,xmm1,0x55
    vbroadcastss ymm13,xmm1
    vbroadcastss ymm14,xmm2

    // A replay only reconstructs state. It does not emit attention.
    test r11,r11
    jz .Ldelta_replay
    f32_pair_init
    .irp j,0,128,256,384
        .irp i,0,1,2,3
            vmulps ymm8,ymm15,[rax+\j+32*\i]
            vmulps ymm9,ymm15,[rax+\j+32*\i+512]
            vmovups ymm10,[r10+\j+32*\i]
            vmovups ymm11,[r11+\j+32*\i]
            vfmadd231ps ymm8,ymm10,ymm13
            vfmadd231ps ymm9,ymm10,ymm14
            vmovups [r8+\j+32*\i],ymm8
            vmovups [r8+\j+32*\i+512],ymm9
            vfmadd231ps ymm\i,ymm8,ymm11
            .if \i == 0
                vfmadd231ps ymm4,ymm9,ymm11
            .elseif \i == 1
                vfmadd231ps ymm5,ymm9,ymm11
            .elseif \i == 2
                vfmadd231ps ymm6,ymm9,ymm11
            .else
                vfmadd231ps ymm7,ymm9,ymm11
            .endif
        .endr
    .endr
    f32_pair_reduce
    vbroadcastss xmm1,[r9+32]
    vmulps xmm0,xmm0,xmm1
    vmovq [rdx],xmm0
    add rdx,8
    jmp .Ldelta_advance
.p2align 5
.Ldelta_replay:
    .irp j,0,32,64,96,128,160,192,224,256,288,320,352,384,416,448,480
        vmulps ymm8,ymm15,[rax+\j]
        vmulps ymm9,ymm15,[rax+\j+512]
        vmovups ymm10,[r10+\j]
        vfmadd231ps ymm8,ymm10,ymm13
        vfmadd231ps ymm9,ymm10,ymm14
        vmovups [r8+\j],ymm8
        vmovups [r8+\j+512],ymm9
    .endr
.Ldelta_advance:
    add rax,1024
    add r8,1024
    dec ecx
    jne .Ldelta_rows
finish llmcpu_delta128

// Start a series of dependent state updates. Store the decayed state
// and its projection against k[0]. Unlike intermediate passes this
// consumes a separate prior state, and emits no attention result.
entry llmcpu_delta_begin,0
    mov r10,[r9]
    mov rax,[r9+40]
    vbroadcastss ymm15,[r9+24]
.p2align 5
.Lpipe_init:
    f32_pair_init
    .irp j,0,128,256,384
        .irp i,0,1,2,3
            vmulps ymm8,ymm15,[rax+\j+32*\i]
            vmulps ymm9,ymm15,[rax+\j+32*\i+512]
            vmovups ymm10,[r10+\j+32*\i]
            vmovups [r8+\j+32*\i],ymm8
            vmovups [r8+\j+32*\i+512],ymm9
            vfmadd231ps ymm\i,ymm8,ymm10
            .if \i == 0
                vfmadd231ps ymm4,ymm9,ymm10
            .elseif \i == 1
                vfmadd231ps ymm5,ymm9,ymm10
            .elseif \i == 2
                vfmadd231ps ymm6,ymm9,ymm10
            .else
                vfmadd231ps ymm7,ymm9,ymm10
            .endif
        .endr
    .endr
    f32_pair_reduce
    vmovq [rdx],xmm0
    add rdx,8
    add rax,1024
    add r8,1024
    dec ecx
    jne .Lpipe_init
finish llmcpu_delta_begin

// Finish the current step's rank-one update and accumulate q[t].
// Multiply by the *next* decay once, retaining the rounded product
// both in memory and in the four accumulators for k[t+1]. Each of
// the two reductions keeps its original sequence of FP32 additions.
// Step coefficients fit in at most 512 bytes of private scratch.
entry llmcpu_delta_next,0
    vmovss xmm10,[r9+32]
    mov rax,[r9+16]
    vbroadcastss ymm15,[r9+24]
    vbroadcastss ymm11,[r9+28]
    mov r10,[r9+48]
    xor r11d,r11d
.p2align 5
.Lpipe_coeff:
    vmovups ymm0,[rax+4*r11]
    vsubps ymm0,ymm0,[r10+4*r11]
    vmulps ymm0,ymm0,ymm11
    vmovups [r10+4*r11],ymm0
    add r11d,8
    cmp r11d,ecx
    jb .Lpipe_coeff
    mov r10,[r9]
    mov r11,[r9+8]
    mov rax,[r9+40]
    mov r9,[r9+48]
.p2align 5
.Lpipe_row:
    f32_pair_init
    vbroadcastss ymm14,[r9]
    .irp j,0,128,256,384
        .irp i,0,1,2,3
            vmovups ymm8,[r10+\j+32*\i]
            vfmadd213ps ymm8,ymm14,[r8+\j+32*\i]
            vfmadd231ps ymm\i,ymm8,[r11+\j+32*\i]
            vmulps ymm9,ymm15,ymm8
            vmovups [r8+\j+32*\i],ymm9
            .if \i == 0
                vfmadd231ps ymm4,ymm9,[rax+\j+32*\i]
            .elseif \i == 1
                vfmadd231ps ymm5,ymm9,[rax+\j+32*\i]
            .elseif \i == 2
                vfmadd231ps ymm6,ymm9,[rax+\j+32*\i]
            .else
                vfmadd231ps ymm7,ymm9,[rax+\j+32*\i]
            .endif
        .endr
    .endr
    f32_pair_reduce
    vmulss xmm1,xmm0,xmm10
    vextractps [r9],xmm0,1
    add r9,4
    vmovss [rdx],xmm1
    add rdx,4
    add r8,512
    dec ecx
    jne .Lpipe_row
finish llmcpu_delta_next

// Finishing a strip and advancing a replay both project a pair of
// updated rows onto a shared vector. Only replay applies the next
// decay immediately. Its last step stores just the final state.
.macro delta_close name,replay,project
entry \name,0
    mov r10,[r9]
    mov rax,[r9+48]
    vbroadcastss xmm15,[r9+28]
    .if \replay
        mov r11,[r9+40]
        vbroadcastss ymm12,[r9+24]
    .else
        mov r11,[r9+8]
        vbroadcastss xmm12,[r9+32]
    .endif
    mov r9,[r9+16]
.p2align 5
.Lpipe_end\@:
    vmovq xmm1,[r9]
    vmovq xmm2,[rax]
    vsubps xmm1,xmm1,xmm2
    vmulps xmm1,xmm1,xmm15
    vshufps xmm2,xmm1,xmm1,0x55
    vbroadcastss ymm13,xmm1
    vbroadcastss ymm14,xmm2
    .if \project
        f32_pair_init
    .endif
    .irp j,0,128,256,384
        .irp i,0,1,2,3
            vmovups ymm8,[r8+\j+32*\i]
            vmovups ymm9,[r8+\j+32*\i+512]
            vmovups ymm10,[r10+\j+32*\i]
            vfmadd231ps ymm8,ymm10,ymm13
            vfmadd231ps ymm9,ymm10,ymm14
            .if \replay && \project
                vmulps ymm8,ymm8,ymm12
                vmulps ymm9,ymm9,ymm12
            .endif
            vmovups [r8+\j+32*\i],ymm8
            vmovups [r8+\j+32*\i+512],ymm9
            .if \project
                vmovups ymm11,[r11+\j+32*\i]
                vfmadd231ps ymm\i,ymm8,ymm11
                .if \i == 0
                    vfmadd231ps ymm4,ymm9,ymm11
                .elseif \i == 1
                    vfmadd231ps ymm5,ymm9,ymm11
                .elseif \i == 2
                    vfmadd231ps ymm6,ymm9,ymm11
                .else
                    vfmadd231ps ymm7,ymm9,ymm11
                .endif
            .endif
        .endr
    .endr
    .if \project
        f32_pair_reduce
        .if !\replay
            vmulps xmm0,xmm0,xmm12
        .endif
        vmovq [rdx],xmm0
        add rdx,8
    .endif
    add rax,8
    add r9,8
    add r8,1024
    dec ecx
    jne .Lpipe_end\@
finish \name
.endm
delta_close llmcpu_delta_end,0,1
delta_close llmcpu_delta_repeat,1,1
delta_close llmcpu_delta_commit,1,0

// Expand each BF16 activation once per slab. Keep the weights compact,
// interleaving only the small set of input vectors being reused together.
// (groups of eight, workspace, activations, input stride in bytes, count)
entry llmcpu_expand_bf16,1,0
    mov eax,r10d
    shl r10d,5
.p2align 4
.Lbf_expand:
    vpmovzxwd ymm0,[r8]
    vpslld ymm0,ymm0,16
    vmovaps [rdx],ymm0
    cmp eax,2
    jl .Lbf_next
    vpmovzxwd ymm1,[r8+r9]
    vpslld ymm1,ymm1,16
    vmovaps [rdx+32],ymm1
    je .Lbf_next
    vpmovzxwd ymm2,[r8+r9*2]
    vpslld ymm2,ymm2,16
    vmovaps [rdx+64],ymm2
.Lbf_next:
    add r8,16
    add rdx,r10
    dec ecx
    jne .Lbf_expand
finish llmcpu_expand_bf16,0

// Prompt processing. Four weight rows, two or three independent inputs.
// Match the accumulation order of the AVX2 tinyBLAS kernel in ggml.
.macro bf16_product addr,i,j,k,num
    vpmovzxwd ymm15,[\addr]
    vpslld ymm15,ymm15,16
    vfmadd231ps ymm\i,ymm15,ymm12
    vfmadd231ps ymm\j,ymm15,ymm13
    .if \num == 3
        vfmadd231ps ymm\k,ymm15,ymm14
    .endif
.endm

.macro bf16_tile name,num
entry \name,2
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    lea rax,[r10+r10*2]
.p2align 5
.Lbf_loop\@:
    vmovaps ymm12,[r9]
    vmovaps ymm13,[r9+32]
    .if \num == 3
        vmovaps ymm14,[r9+64]
    .endif
    bf16_product r8,0,4,8,\num
    bf16_product r8+r10,1,5,9,\num
    bf16_product r8+r10*2,2,6,10,\num
    bf16_product r8+rax,3,7,11,\num
    add r9,32*\num
    add r8,16
    dec ecx
    jne .Lbf_loop\@
    reduce_rows 0,1,2,3,0
    add rdx,r11
    reduce_rows 4,5,6,7,0
    .if \num == 3
        add rdx,r11
        reduce_rows 8,9,10,11,0
    .endif
finish \name
.endm
bf16_tile llmcpu_bf16_pair,2
bf16_tile llmcpu_bf16_triple,3

// Widen one strip of four BF16 neurons in the order consumed by
// the 4 x 3 FMA loop. Each FP32 result has 16 zero low bits. Warm
// tiles can reuse this same strip for many consecutive prompt tokens.
// (groups of eight, destination, source row, source stride in bytes)
entry llmcpu_bf16_strip,0,0
    lea rax,[r9+2*r9]
.p2align 5
.Lbf_strip:
    vpmovzxwd ymm0,[r8]
    vpmovzxwd ymm1,[r8+r9]
    vpmovzxwd ymm2,[r8+2*r9]
    vpmovzxwd ymm3,[r8+rax]
    .irp i,0,1,2,3
        vpslld ymm\i,ymm\i,16
        vmovaps [rdx+32*\i],ymm\i
    .endr
    add r8,16
    add rdx,128
    dec ecx
    jne .Lbf_strip
finish llmcpu_bf16_strip,0

// (groups of 16, result, widened weights, widened inputs, triples,
// output pitch in bytes). Keep the same eight chains and the original
// final reduction. The unroll never reorders two FMAs on one chain.
entry llmcpu_bf16_panel,2
    shl ecx,8
.Lbf_panel_triple:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    mov rax,rcx
.p2align 5
.Lbf_panel:
    .irp j,0,1
        vmovaps ymm12,[r9+96*\j]
        vmovaps ymm13,[r9+96*\j+32]
        vmovaps ymm14,[r9+96*\j+64]
        .irp i,0,1,2,3
            vmovaps ymm15,[r8+128*\j+32*\i]
            vfmadd231ps ymm\i,ymm15,ymm12
            .if \i == 0
                vfmadd231ps ymm4,ymm15,ymm13
                vfmadd231ps ymm8,ymm15,ymm14
            .elseif \i == 1
                vfmadd231ps ymm5,ymm15,ymm13
                vfmadd231ps ymm9,ymm15,ymm14
            .elseif \i == 2
                vfmadd231ps ymm6,ymm15,ymm13
                vfmadd231ps ymm10,ymm15,ymm14
            .else
                vfmadd231ps ymm7,ymm15,ymm13
                vfmadd231ps ymm11,ymm15,ymm14
            .endif
        .endr
    .endr
    add r9,192
    add r8,256
    sub rax,256
    jne .Lbf_panel
    reduce_rows 0,1,2,3,0
    add rdx,r11
    reduce_rows 4,5,6,7,0
    add rdx,r11
    reduce_rows 8,9,10,11,0
    add rdx,r11
    sub r8,rcx
    dec r10d
    jne .Lbf_panel_triple
finish llmcpu_bf16_panel

// Decode uses four independent partial sums in ggml. Positions 0 and
// 2 are combined first, then 1 and 3, before the final lane reduction.
entry llmcpu_bf16_one,1
    .irp i,0,1,2,3,4,5,6,7
        vxorps ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lbf_one:
    .irp i,0,1,2,3
        vmovaps ymm8,[r9+32*\i]
        vpmovzxwd ymm9,[r8+16*\i]
        vpmovzxwd ymm10,[r8+r10+16*\i]
        vpslld ymm9,ymm9,16
        vpslld ymm10,ymm10,16
        vfmadd231ps ymm\i,ymm9,ymm8
        .if \i == 0
            vfmadd231ps ymm4,ymm10,ymm8
        .elseif \i == 1
            vfmadd231ps ymm5,ymm10,ymm8
        .elseif \i == 2
            vfmadd231ps ymm6,ymm10,ymm8
        .else
            vfmadd231ps ymm7,ymm10,ymm8
        .endif
    .endr
    add r8,64
    add r9,128
    dec ecx
    jne .Lbf_one
    vaddps ymm0,ymm0,ymm2
    vaddps ymm1,ymm1,ymm3
    vaddps ymm4,ymm4,ymm6
    vaddps ymm5,ymm5,ymm7
    vaddps ymm0,ymm0,ymm1
    vaddps ymm4,ymm4,ymm5
    reduce8
    add rdx,4
    vmovaps ymm0,ymm4
    reduce8
finish llmcpu_bf16_one

// Two consecutive 32-value groups keep their 64 low bytes verbatim.
// A nibble in the next 32 bytes selects each missing high byte.
// Each AVX2 lane has its own table. The offline byte order lets the
// two unpacks reconstruct the original FP32 operands in reduction order.
.macro bf12_part i,a,b,c,d
    .if \i
        vpsrlw ymm12,ymm12,4
    .endif
    vpand ymm11,ymm12,ymm14
    vpshufb ymm11,ymm13,ymm11
    vmovdqu ymm10,[r8+32*\i]
    vpunpcklbw ymm9,ymm10,ymm11
    vpunpckhbw ymm10,ymm10,ymm11
    vpunpcklwd ymm11,ymm15,ymm9
    vpunpckhwd ymm9,ymm15,ymm9
    vfmadd231ps ymm\a,ymm11,[r9+128*\i]
    vfmadd231ps ymm\b,ymm9,[r9+128*\i+32]
    vpunpcklwd ymm11,ymm15,ymm10
    vpunpckhwd ymm10,ymm15,ymm10
    vfmadd231ps ymm\c,ymm11,[r9+128*\i+64]
    vfmadd231ps ymm\d,ymm10,[r9+128*\i+96]
.endm

.macro bf12_block a,b,c,d
    movzx eax,WORD PTR [r8+96]
    vmovdqu ymm12,[r8+64]
    vmovdqu ymm13,[r10+rax*4]
    bf12_part 0,\a,\b,\c,\d
    bf12_part 1,\a,\b,\c,\d
    add r8,98
.endm

// (groups per row, output, packed pairs, expanded input, table base, pairs)
entry llmcpu_bf12_pair,3
    vmovd xmm8,ecx
    vpxor ymm15,ymm15,ymm15
    vmovdqa ymm14,[rip+.Lnibbles]
.Lbf12_rows:
    f32_pair_init
.p2align 5
.Lbf12_groups:
    bf12_block 0,1,2,3
    bf12_block 4,5,6,7
    add r9,256
    dec ecx
    jne .Lbf12_groups
    vmovd ecx,xmm8
    mov eax,ecx
    shl eax,8
    sub r9,rax
    vaddps ymm0,ymm0,ymm2
    vaddps ymm1,ymm1,ymm3
    vaddps ymm0,ymm0,ymm1
    vaddps ymm4,ymm4,ymm6
    vaddps ymm5,ymm5,ymm7
    vaddps ymm4,ymm4,ymm5
    reduce8
    add rdx,4
    vmovaps ymm0,ymm4
    reduce8
    add rdx,4
    dec r11d
    jne .Lbf12_rows
finish llmcpu_bf12_pair

// Packed BF16 verification. Each 98-byte record reproduces 64 weights.
// Its partner belongs to the next neuron, so adjacent groups in this
// row are 196 bytes apart. Reuse each unpacked FP32 vector over two or
// three columns, with the original four independent sums per column.
.macro bf12_fma reg,nt,pos,a,b,c
    vfmadd231ps ymm\a,ymm\reg,[r9+32*(\pos*\nt)]
    vfmadd231ps ymm\b,ymm\reg,[r9+32*(\pos*\nt+1)]
    .if \nt == 3
        vfmadd231ps ymm\c,ymm\reg,[r9+32*(\pos*\nt+2)]
    .endif
.endm

.macro bf12_decode nt,half,base
    .if \nt == 2
        .if \half
            vpsrlw ymm8,ymm8,4
        .else
            vmovdqu ymm8,[r8+64]
            vmovdqu ymm9,[r10+rax*4]
        .endif
        vpand ymm12,ymm8,ymm10
        vpshufb ymm12,ymm9,ymm12
    .else
        // Twelve accumulators leave four registers for the decoder.
        // Reload the two 32-byte operands instead of spilling a sum.
        vmovdqu ymm12,[r8+64]
        .if \half
            vpsrlw ymm12,ymm12,4
        .endif
        vpand ymm12,ymm12,[rip+.Lnibbles]
        vmovdqu ymm13,[r10+rax*4]
        vpshufb ymm12,ymm13,ymm12
    .endif
    vmovdqu ymm13,[r8+32*\half]
    vpunpcklbw ymm14,ymm13,ymm12
    vpunpckhbw ymm13,ymm13,ymm12
    vpunpcklwd ymm12,ymm15,ymm14
    vpunpckhwd ymm14,ymm15,ymm14
    bf12_fma 12,\nt,(\base+0),0,4,8
    bf12_fma 14,\nt,(\base+1),1,5,9
    vpunpcklwd ymm12,ymm15,ymm13
    vpunpckhwd ymm13,ymm15,ymm13
    bf12_fma 12,\nt,(\base+2),2,6,10
    bf12_fma 13,\nt,(\base+3),3,7,11
.endm

// A one-vector ggml dot has four independent partial sums. For a short
// verification batch, keep that reduction tree for every input while
// reusing each weight load and each BF16 expansion two or three times.
// BF16 inputs are interleaved by llmcpu_expand_bf16, F32 inputs are
// addressed with their original stride. Neither kernel changes precision.
.macro verify_step bf,nt,t,a,b,c
    .if \bf
        vpmovzxwd ymm12,[r8+16*\t]
        vpslld ymm12,ymm12,16
        vfmadd231ps ymm\a,ymm12,[r9+32*(\t*\nt)]
        vfmadd231ps ymm\b,ymm12,[r9+32*(\t*\nt+1)]
        .if \nt == 3
            vfmadd231ps ymm\c,ymm12,[r9+32*(\t*\nt+2)]
        .endif
    .else
        vmovups ymm12,[r8+32*\t]
        vfmadd231ps ymm\a,ymm12,[r9+32*\t]
        vfmadd231ps ymm\b,ymm12,[r9+r10+32*\t]
        .if \nt == 3
            vfmadd231ps ymm\c,ymm12,[r9+2*r10+32*\t]
        .endif
    .endif
.endm

// (groups of 32, output, one row, inputs, input stride bytes, output stride bytes)
// Packed BF16 uses groups of 64 and a table pointer in argument five.
.macro verify_products name,bf,nt,packed=0
    .if \packed
        entry \name,3
        vpxor ymm15,ymm15,ymm15
        .if \nt == 2
            vmovdqa ymm10,[rip+.Lnibbles]
        .endif
    .else
        entry \name,2
    .endif
    f32_pair_init
    .if \nt == 3
        .irp i,8,9,10,11
            vxorps ymm\i,ymm\i,ymm\i
        .endr
    .endif
.p2align 5
.Lverify_loop\@:
    .if \packed
        movzx eax,WORD PTR [r8+96]
        bf12_decode \nt,0,0
        bf12_decode \nt,1,4
        add r8,196
        add r9,256*\nt
    .else
        verify_step \bf,\nt,0,0,4,8
        verify_step \bf,\nt,1,1,5,9
        verify_step \bf,\nt,2,2,6,10
        verify_step \bf,\nt,3,3,7,11
        .if \bf
            add r8,64
            add r9,128*\nt
        .else
            add r8,128
            add r9,128
        .endif
    .endif
    dec ecx
    jne .Lverify_loop\@
    .if \nt == 3
        vaddps ymm8,ymm8,ymm10
        vaddps ymm9,ymm9,ymm11
        vaddps ymm8,ymm8,ymm9
    .endif
    .if \bf
        vaddps ymm0,ymm0,ymm2
        vaddps ymm1,ymm1,ymm3
        vaddps ymm4,ymm4,ymm6
        vaddps ymm5,ymm5,ymm7
        vaddps ymm0,ymm0,ymm1
        vaddps ymm4,ymm4,ymm5
        reduce8
        add rdx,r11
        vmovaps ymm0,ymm4
        reduce8
        .if \nt == 3
            add rdx,r11
            vmovaps ymm0,ymm8
            reduce8
        .endif
    .else
        f32_pair_reduce
        vmovss [rdx],xmm0
        vextractps [rdx+r11],xmm0,1
        .if \nt == 3
            vextractf128 xmm9,ymm8,1
            vaddps xmm8,xmm8,xmm9
            vhaddps xmm8,xmm8,xmm8
            vhaddps xmm8,xmm8,xmm8
            vmovss [rdx+2*r11],xmm8
        .endif
    .endif
finish \name
.endm
verify_products llmcpu_verify_bf16_pair,1,2
verify_products llmcpu_verify_bf16_triple,1,3
verify_products llmcpu_verify_bf12_pair,1,2,1
verify_products llmcpu_verify_bf12_triple,1,3,1
.purgem bf12_fma
.purgem bf12_decode
verify_products llmcpu_verify_f32_pair,0,2
verify_products llmcpu_verify_f32_triple,0,3
#endif

// Four Q8_K inputs share each Q6_K bit-plane decode. Dot products use
// the same eight integer lanes and the same FP32 reduction tree as GEMV.
.macro quad6_dot reg,addr,offset
    vpmaddubsw ymm14,ymm12,[\addr+4+\offset]
    {vex} vpdpwssd ymm\reg,ymm14,ymm13
.endm

.macro quad6_half off,lane,eight=0
    vperm2i128 ymm9,ymm8,ymm8,\lane
    vmovdqu ymm11,[r8+128+32*\off]
    .irp idx,0,2,1,3
        .if \idx == 0 || \idx == 1
            vmovdqu ymm10,[r8+64*\off+32*\idx]
            vpand ymm13,ymm10,[rip+.Lnibbles]
            vpsllw ymm12,ymm11,4-2*\idx
            vpand ymm12,ymm12,ymm15
        .else
            vpsrlw ymm13,ymm10,4
            vpand ymm13,ymm13,[rip+.Lnibbles]
            .if \idx == 2
                vpand ymm12,ymm11,ymm15
            .else
                vpsrlw ymm12,ymm11,2
                vpand ymm12,ymm12,ymm15
            .endif
        .endif
        vpor ymm12,ymm12,ymm13
        vpshufb ymm13,ymm9,[rip+.Lscale6+32*\idx]
        .if \eight
            quad6_dot 0,r9,128*\off+32*\idx
            quad6_dot 1,r9+r10,128*\off+32*\idx
            quad6_dot 2,r9+2*r10,128*\off+32*\idx
            quad6_dot 3,r11,128*\off+32*\idx
            quad6_dot 4,rax,128*\off+32*\idx
            quad6_dot 5,rax+r10,128*\off+32*\idx
            quad6_dot 6,rax+2*r10,128*\off+32*\idx
            quad6_dot 7,r11+4*r10,128*\off+32*\idx
        .else
            quad6_dot 4,r9,128*\off+32*\idx
            quad6_dot 5,rcx,128*\off+32*\idx
            quad6_dot 6,r10,128*\off+32*\idx
            quad6_dot 7,r11,128*\off+32*\idx
        .endif
    .endr
.endm
.macro quad6_bias reg,addr
    vpmaddwd ymm\reg,ymm8,[\addr+260]
    vpslld ymm\reg,ymm\reg,5
    vpsubd ymm\reg,ymm14,ymm\reg
.endm
.macro quad6_finish acc,reg,addr
    vbroadcastss ymm10,[\addr]
    vcvtdq2ps ymm\reg,ymm\reg
    vmulps ymm10,ymm10,ymm9
    vfmadd231ps ymm\acc,ymm\reg,ymm10
    add \addr,292
.endm

// (blocks, scratch[4], weights, llmcpu_row vectors[4])
vnni_entry llmcpu_q6k_quad,0
    mov eax,ecx
    mov rcx,[r9+16]
    mov r10,[r9+32]
    mov r11,[r9+48]
    mov r9,[r9]
    .irp i,0,1,2,3
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    vmovdqa ymm15,[rip+.Lsix_high]
.p2align 5
.Lblock6_quad:
    vpmovsxbw ymm8,[r8+192]
    vpxor ymm14,ymm14,ymm14
    quad6_bias 4,r9
    quad6_bias 5,rcx
    quad6_bias 6,r10
    quad6_bias 7,r11
    quad6_half 0,0x00
    quad6_half 1,0x11
    vpbroadcastw xmm9,[r8+208]
    vcvtph2ps ymm9,xmm9
    quad6_finish 0,4,r9
    quad6_finish 1,5,rcx
    quad6_finish 2,6,r10
    quad6_finish 3,7,r11
    add r8,210
    dec eax
    jne .Lblock6_quad
    reduce_rows 0,1,2,3,0
finish llmcpu_q6k_quad

// Five input vectors, e.g. one anchor and four DSpark guesses. Keep all
// five integer and five FP32 chains live. The other six YMM registers
// decode one half of the Q6_K block and broadcast each scale pair.
.macro five6_take reg,addr,offset
    vpmaddubsw ymm15,ymm13,[\addr+4+\offset]
    {vex} vpdpwssd ymm\reg,ymm15,ymm14
.endm

.macro five6_half off,lane
    vpmovsxbw ymm10,[r8+192]
    vperm2i128 ymm10,ymm10,ymm10,\lane
    vmovdqu ymm12,[r8+128+32*\off]
    .irp idx,0,2,1,3
        .if \idx == 0 || \idx == 1
            vmovdqu ymm11,[r8+64*\off+32*\idx]
            vpand ymm13,ymm11,[rip+.Lnibbles]
            vpsllw ymm14,ymm12,4-2*\idx
            vpand ymm14,ymm14,[rip+.Lsix_high]
        .else
            vpsrlw ymm13,ymm11,4
            vpand ymm13,ymm13,[rip+.Lnibbles]
            .if \idx == 2
                vpand ymm14,ymm12,[rip+.Lsix_high]
            .else
                vpsrlw ymm14,ymm12,2
                vpand ymm14,ymm14,[rip+.Lsix_high]
            .endif
        .endif
        vpor ymm13,ymm13,ymm14
        vpshufb ymm14,ymm10,[rip+.Lscale6+32*\idx]
        five6_take 5,r9,128*\off+32*\idx
        five6_take 6,r9+r10,128*\off+32*\idx
        five6_take 7,r9+2*r10,128*\off+32*\idx
        five6_take 8,r11,128*\off+32*\idx
        five6_take 9,r11+r10,128*\off+32*\idx
    .endr
.endm

.macro five6_bias reg,addr
    vpmaddwd ymm\reg,ymm10,[\addr+260]
    vpslld ymm\reg,ymm\reg,5
    vpsubd ymm\reg,ymm15,ymm\reg
.endm

.macro five6_add n,reg,addr
    vbroadcastss ymm11,[\addr]
    vcvtdq2ps ymm\reg,ymm\reg
    vmulps ymm11,ymm11,ymm10
    vfmadd231ps ymm\n,ymm\reg,ymm11
.endm

// (blocks, scores[5], Q6_K weights, Q8_K inputs, input stride in bytes)
vnni_entry llmcpu_q6k_five,1
    lea r11,[r9+2*r10]
    add r11,r10
    .irp i,0,1,2,3,4
        vxorps ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lblock6_five:
    vpmovsxbw ymm10,[r8+192]
    vpxor ymm15,ymm15,ymm15
    five6_bias 5,r9
    five6_bias 6,r9+r10
    five6_bias 7,r9+2*r10
    five6_bias 8,r11
    five6_bias 9,r11+r10
    five6_half 0,0x00
    five6_half 1,0x11
    vpbroadcastw xmm10,[r8+208]
    vcvtph2ps ymm10,xmm10
    five6_add 0,5,r9
    five6_add 1,6,r9+r10
    five6_add 2,7,r9+2*r10
    five6_add 3,8,r11
    five6_add 4,9,r11+r10
    add r8,210
    add r9,292
    add r11,292
    dec ecx
    jne .Lblock6_five
    reduce_rows 0,1,2,3,0
    vmovaps ymm0,ymm4
    add rdx,16
    reduce8
finish llmcpu_q6k_five

// For a regular input matrix, hold eight integer accumulators and use
// three pointer bases for all eight rows. Spill only the floating point
// sums, once per 256-weight block. The caller owns 256 bytes of scratch.
.macro eight6_finish reg,addr
    vbroadcastss ymm10,[\addr]
    vcvtdq2ps ymm\reg,ymm\reg
    vmulps ymm10,ymm10,ymm9
    vfmadd213ps ymm\reg,ymm10,[rdx+32*\reg]
    vmovups [rdx+32*\reg],ymm\reg
.endm

// (blocks, aligned scratch[64], weights, first input, byte stride)
vnni_entry llmcpu_q6k_eight,1
    lea r11,[r9+r10*2]
    add r11,r10
    lea rax,[r9+r10*4]
    vxorps ymm0,ymm0,ymm0
    .irp i,0,1,2,3,4,5,6,7
        vmovups [rdx+32*\i],ymm0
    .endr
    vmovdqa ymm15,[rip+.Lsix_high]
.p2align 5
.Lblock6_eight:
    vpmovsxbw ymm8,[r8+192]
    vpxor ymm14,ymm14,ymm14
    quad6_bias 0,r9
    quad6_bias 1,r9+r10
    quad6_bias 2,r9+2*r10
    quad6_bias 3,r11
    quad6_bias 4,rax
    quad6_bias 5,rax+r10
    quad6_bias 6,rax+2*r10
    quad6_bias 7,r11+4*r10
    quad6_half 0,0x00,1
    quad6_half 1,0x11,1
    vpbroadcastw xmm9,[r8+208]
    vcvtph2ps ymm9,xmm9
    eight6_finish 0,r9
    eight6_finish 1,r9+r10
    eight6_finish 2,r9+2*r10
    eight6_finish 3,r11
    eight6_finish 4,rax
    eight6_finish 5,rax+r10
    eight6_finish 6,rax+2*r10
    eight6_finish 7,r11+4*r10
    add r8,210
    add r9,292
    add r11,292
    add rax,292
    dec ecx
    jne .Lblock6_eight
    reduce_rows 0,1,2,3,0
    reduce_rows 4,5,6,7,16
finish llmcpu_q6k_eight

// Tiled Q6_K rounds after each complete integer block. Unlike the
// row-major kernel above, the lanes below are eight independent input
// positions by the time we convert to float. Each input slab holds
// eight Q8_K blocks and a second, contiguous copy of their scales.
.macro q6_tile8 name,fused
vnni_entry \name,0
    mov r10d,292
    lea r11,[r9+3*292]
    lea rax,[r9+4*292]
    vxorps ymm0,ymm0,ymm0
    vmovups [rdx],ymm0
    vmovdqa ymm15,[rip+.Lsix_high]
.p2align 5
.Ltile8_slab\@:
    vpmovsxbw ymm8,[r8+192]
    vpxor ymm14,ymm14,ymm14
    quad6_bias 0,r9
    quad6_bias 1,r9+r10
    quad6_bias 2,r9+2*r10
    quad6_bias 3,r11
    quad6_bias 4,rax
    quad6_bias 5,rax+r10
    quad6_bias 6,rax+2*r10
    quad6_bias 7,r11+4*r10
    quad6_half 0,0x00,1
    quad6_half 1,0x11,1
    // Each complete dot is at most 256 * 32 * 128 * 128 in
    // magnitude, so these horizontal integer sums are exact.
    vphaddd ymm0,ymm0,ymm1
    vphaddd ymm2,ymm2,ymm3
    vphaddd ymm4,ymm4,ymm5
    vphaddd ymm6,ymm6,ymm7
    vphaddd ymm0,ymm0,ymm2
    vphaddd ymm4,ymm4,ymm6
    vperm2i128 ymm1,ymm0,ymm4,0x31
    vperm2i128 ymm0,ymm0,ymm4,0x20
    vpaddd ymm0,ymm0,ymm1
    vpbroadcastw xmm1,[r8+208]
    vcvtph2ps ymm1,xmm1
    vxorps ymm2,ymm2,ymm2
    vsubps ymm1,ymm1,ymm2
    vcvtdq2ps ymm0,ymm0
    vmulps ymm0,ymm0,ymm1
    .if \fused
        vmovups ymm1,[r9+2336]
        vfmadd213ps ymm0,ymm1,[rdx]
    .else
        vmulps ymm0,ymm0,[r9+2336]
        vaddps ymm0,ymm0,[rdx]
    .endif
    vmovups [rdx],ymm0
    add r8,210
    add r9,2368
    add r11,2368
    add rax,2368
    dec ecx
    jne .Ltile8_slab\@
finish \name
.endm
q6_tile8 llmcpu_q6k_slab8,0
q6_tile8 llmcpu_q6k_slab8_fma,1

// Eight tokens per output neuron. Amortize Q5_0's fifth-bit expansion
// and the half-to-float conversion over all eight independent accumulators.
// Four and eight tokens use the mantissa-biased activation records.
.macro eight_tokens name,bits,step
vnni_entry \name,0
    .irp i,0,1,2,3,4,5,6,7
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    .if \bits == 5
        vmovdqa ymm12,[rip+.Lbit_index]
        vmovdqa ymm13,[rip+.Lbit_mask]
        vmovdqa ymm14,[rip+.Lnibbles]
    .else
        vmovdqa ymm12,[rip+.Lflip]
    .endif
    vbroadcastss ymm15,[rip+.Lmantissa_base]
.p2align 5
.Leight\@:
    .if \bits == 5
        vpbroadcastd ymm9,[r8+2]
        vpshufb ymm9,ymm9,ymm12
        vpand ymm9,ymm9,ymm13
        vpcmpeqb ymm9,ymm9,ymm13
        vpand ymm9,ymm9,[rip+.Lfive]
        vbroadcasti128 ymm8,[r8+6]
        vpsrlw ymm10,ymm8,4
        vpblendd ymm8,ymm8,ymm10,0xf0
        vpand ymm8,ymm8,ymm14
        vpor ymm8,ymm8,ymm9
    .else
        vpxor ymm8,ymm12,[r8+2]
    .endif
    vpbroadcastw xmm9,[r8]
    vcvtph2ps ymm9,xmm9
    .irp i,0,1,2,3,4,5,6,7
        vmovdqa ymm10,[r9+32+96*\i]
        {vex} vpdpbusd ymm10,ymm8,[r9+96*\i]
        vmulps ymm11,ymm9,[r9+64+96*\i]
        vsubps ymm10,ymm10,ymm15
        vfmadd231ps ymm\i,ymm10,ymm11
    .endr
    add r8,\step
    add r9,768
    dec ecx
    jne .Leight\@
    reduce_rows 0,1,2,3,0
    reduce_rows 4,5,6,7,16
finish \name
.endm
eight_tokens llmcpu_q5_eight,5,22
eight_tokens llmcpu_q8_eight,8,34

// Two weights by four tokens. One set of corrected input bytes feeds both
// rows, with half the per-block activation footprint of the eight-token path.
.macro unpack32 bits,w,scale,addr
    .if \bits == 5
        vpbroadcastd ymm12,[\addr+2]
        vpshufb ymm12,ymm12,[rip+.Lbit_index]
        vpand ymm12,ymm12,[rip+.Lbit_mask]
        vpxor ymm13,ymm13,ymm13
        vpcmpeqb ymm12,ymm12,ymm13
        vpandn ymm12,ymm12,[rip+.Lfive]
        vbroadcasti128 ymm\w,[\addr+6]
        vpsrlw ymm13,ymm\w,4
        vpblendd ymm\w,ymm\w,ymm13,0xf0
        vpand ymm\w,ymm\w,[rip+.Lnibbles]
        vpor ymm\w,ymm\w,ymm12
    .else
        vpxor ymm\w,ymm15,[\addr+2]
    .endif
    vpbroadcastw xmm\scale,[\addr]
    vcvtph2ps ymm\scale,xmm\scale
.endm

.macro four_tokens name,bits,step
vnni_entry \name,1
    .irp i,0,1,2,3,4,5,6,7
        vxorps ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lfour_tokens\@:
    .if \bits == 8
        vmovdqa ymm15,[rip+.Lflip]
    .endif
    unpack32 \bits,8,10,r8
    unpack32 \bits,9,11,r8+r10
    vbroadcastss ymm15,[rip+.Lmantissa_base]
    .irp i,0,1,2,3
        vmovdqa ymm12,[r9+32+96*\i]
        vmovdqa ymm13,ymm12
        vmovdqa ymm14,[r9+96*\i]
        {vex} vpdpbusd ymm12,ymm8,ymm14
        {vex} vpdpbusd ymm13,ymm9,ymm14
        vsubps ymm12,ymm12,ymm15
        vsubps ymm13,ymm13,ymm15
        vmulps ymm14,ymm10,[r9+64+96*\i]
        vfmadd231ps ymm\i,ymm12,ymm14
        vmulps ymm14,ymm11,[r9+64+96*\i]
        .if \i == 0
            vfmadd231ps ymm4,ymm13,ymm14
        .elseif \i == 1
            vfmadd231ps ymm5,ymm13,ymm14
        .elseif \i == 2
            vfmadd231ps ymm6,ymm13,ymm14
        .else
            vfmadd231ps ymm7,ymm13,ymm14
        .endif
    .endr
    add r8,\step
    add r9,384
    dec ecx
    jne .Lfour_tokens\@
    reduce_rows 0,1,2,3,0
    reduce_rows 4,5,6,7,16
finish \name
.endm
four_tokens llmcpu_q5_four,5,22
four_tokens llmcpu_q8_four,8,34

// Transpose only the activation stripes for two or four verified
// positions. In a 128-bit half, two tokens use stripes [0,0,1,1]
// then [2,2,3,3]. Four tokens share one stripe in that half. The
// upper half always holds the corresponding stripes four places on.
// All integer corrections keep the original four-product grouping.
// (blocks, aligned workspace, token descriptors)
.macro transpose_inputs name,tokens,integer=0
vnni_entry \name,0
    .if !\integer
        check_unbias .Ltranspose_end\@
    .endif
    vmovdqa ymm12,[rip+.Lflip]
    .if \integer
        vpxor ymm14,ymm14,ymm14
    .else
        vmovdqa ymm14,[rip+.Lmantissa_base]
    .endif
    vpxor ymm15,ymm15,ymm15
    mov r9,[r8+16]
    .if \tokens == 4
        mov r10,[r8+32]
        mov r11,[r8+48]
    .endif
    mov r8,[r8]
.p2align 5
.Lprepare_transpose\@:
    vmovdqu ymm0,[r8+2]
    vmovdqu ymm1,[r9+2]
    vmovd xmm8,[r8]
    vpinsrw xmm8,xmm8,[r9],1
    vpunpckldq ymm4,ymm0,ymm1
    vpunpckhdq ymm5,ymm0,ymm1
    .if \tokens == 4
        vmovdqu ymm2,[r10+2]
        vmovdqu ymm3,[r11+2]
        vpinsrw xmm8,xmm8,[r10],2
        vpinsrw xmm8,xmm8,[r11],3
        vpunpckldq ymm6,ymm2,ymm3
        vpunpckhdq ymm7,ymm2,ymm3
        vpunpcklqdq ymm0,ymm4,ymm6
        vpunpckhqdq ymm1,ymm4,ymm6
        vpunpcklqdq ymm2,ymm5,ymm7
        vpunpckhqdq ymm3,ymm5,ymm7
        vpunpcklqdq xmm8,xmm8,xmm8
        add r10,34
        add r11,34
    .else
        vmovdqa ymm0,ymm4
        vmovdqa ymm1,ymm5
        vpshufd xmm8,xmm8,0
    .endif
    vcvtph2ps ymm8,xmm8
    vmovaps [rdx+64*\tokens],ymm8
    .irp i,0,1,2,3
        .if \i < \tokens
            vpcmpeqb ymm5,ymm\i,ymm12
            vpor ymm15,ymm15,ymm5
            vpxor ymm4,ymm4,ymm4
            {vex} vpdpbusd ymm4,ymm12,ymm\i
            vpsubd ymm4,ymm14,ymm4
            vmovdqa [rdx+64*\i],ymm\i
            vmovdqa [rdx+64*\i+32],ymm4
        .endif
    .endr
    add r8,34
    add r9,34
    add rdx,64*\tokens+32
    dec ecx
    jne .Lprepare_transpose\@
    vpmovmskb eax,ymm15
.Ltranspose_end\@:
finish \name
.endm
transpose_inputs llmcpu_prepare_q8_transpose2,2
transpose_inputs llmcpu_prepare_q8_transpose4,4
transpose_inputs llmcpu_prepare_q8_integer4,4,1

// Each 128-bit half holds two or four tokens from the same stripes.
// A second panel can supply one, two or four more positions. With
// two four-token panels each weight shuffle serves both dot products.
.macro transpose_stripe i,j,main,tail
    .if \i<\main
        vmovdqa ymm12,[r9+64*\i+32]
        .if \main==4
            vpshufd ymm9,ymm8,0x55*\i
        .else
            vpshufd ymm9,ymm8,0x50+0xaa*\i
        .endif
        {vex} vpdpbusd ymm12,ymm9,[r9+64*\i]
        vsubps ymm12,ymm12,ymm15
        vfmadd231ps ymm\i,ymm12,ymm10
        .if \tail==4
            vmovdqa ymm12,[rdx+64*\i+32]
            {vex} vpdpbusd ymm12,ymm9,[rdx+64*\i]
            vsubps ymm12,ymm12,ymm15
            vfmadd231ps ymm\j,ymm12,ymm11
        .endif
    .endif
.endm

// One scale vector per panel supplies every FP32 chain in a block.
// End pointers let the hot loop count up from -rows and write the
// separate outputs directly, with no output transpose or temporary.
// (blocks, one end pointer per output, weights, workspace, rows)
// A sliced product passes the output pointers at the beginning of a
// descriptor. Keep the same eight chains between passes. Only the last
// slice runs the reduction or touches a user's output.
.macro transpose_rows name,main,tail,ahead,pad=0,slice=0
vnni_entry \name,1
    .if \tail || \slice
        // Use rdx for the second activation stream inside the loop.
        vmovq xmm13,rdx
        vpinsrd xmm13,xmm13,ecx,2
    .else
        vmovd xmm6,ecx
    .endif
    vmovdqa ymm14,[rip+.Lflip]
    vmovdqa ymm15,[rip+.Lmantissa_base]
    lea r11,[rip+ggml_table_f32_f16]
    neg r10
    .if \slice
        shl r10,8                       // 256 bytes of partial sums per row
    .endif
.Ltranspose_row\@:
    .if \slice
        cmp DWORD PTR [rdx+88],0
        je .Lclear_slice\@
        mov rax,[rdx+80]
        .irp i,0,1,2,3,4,5,6,7
            .if \i<\main+\tail
                vmovaps ymm\i,[rax+r10+32*\i]
            .endif
        .endr
        jmp .Lhave_slice\@
.Lclear_slice\@:
    .elseif \tail
        imul eax,ecx,64*\main+32
        lea rdx,[r9+rax]
    .endif
    .irp i,0,1,2,3,4,5,6,7
        .if \i<\main+\tail
            vxorps ymm\i,ymm\i,ymm\i
        .endif
    .endr
    .if \slice
.Lhave_slice\@:
        .if \tail
            mov rdx,[rdx+64]
        .endif
    .endif
.p2align 5
.Ltranspose_block\@:
    .if \ahead
        // The caller leaves the last 1,600 bytes on the plain path.
        prefetcht0 [r8+1536]
    .endif
    movzx eax,word ptr [r8]
    vpxor ymm8,ymm14,[r8+2]
    vbroadcastss ymm10,[r11+rax*4]
    .if \tail
        vmulps ymm11,ymm10,[rdx+64*\tail]
    .endif
    vmulps ymm10,ymm10,[r9+64*\main]
    transpose_stripe 0,4,\main,\tail
    transpose_stripe 1,5,\main,\tail
    transpose_stripe 2,6,\main,\tail
    transpose_stripe 3,7,\main,\tail
    .if \tail==1
        // The final token stays in the original stripe order.
        vmovdqa ymm12,[rdx+32]
        {vex} vpdpbusd ymm12,ymm8,[rdx]
        vsubps ymm12,ymm12,ymm15
        vfmadd231ps ymm\main,ymm12,ymm11
    .elseif \tail==2
        vmovdqa ymm12,[rdx+32]
        vpshufd ymm9,ymm8,0x50
        {vex} vpdpbusd ymm12,ymm9,[rdx]
        vsubps ymm12,ymm12,ymm15
        vfmadd231ps ymm4,ymm12,ymm11
        vmovdqa ymm12,[rdx+96]
        vpshufd ymm9,ymm8,0xfa
        {vex} vpdpbusd ymm12,ymm9,[rdx+64]
        vsubps ymm12,ymm12,ymm15
        vfmadd231ps ymm5,ymm12,ymm11
    .endif
    add r9,64*\main+32
    .if \tail
        add rdx,64*\tail+32
    .endif
    add r8,34
    dec ecx
    jne .Ltranspose_block\@
    .if \tail || \slice
        vpextrd ecx,xmm13,2
        vmovq rdx,xmm13
    .else
        vmovd ecx,xmm6
    .endif
    imul eax,ecx,64*\main+32
    sub r9,rax
    .if \slice
        add r8,[rdx+72]                 // skip the rest of this weight row
        cmp DWORD PTR [rdx+88],2
        je .Lfinish_slice\@
        mov rax,[rdx+80]
        .irp i,0,1,2,3,4,5,6,7
            .if \i<\main+\tail
                vmovaps [rax+r10+32*\i],ymm\i
            .endif
        .endr
        add r10,256
        jne .Ltranspose_row\@
        jmp .Ldone_slice\@
.Lfinish_slice\@:
        sar r10,8
    .endif
    // Retain the reference (0+4, 1+5, 2+6, 3+7) tree per token.
    .irp i,0,1,2,3,4,5,6,7
        .if \i<\main+\tail
            vextractf128 xmm12,ymm\i,1
            vaddps xmm\i,xmm12,xmm\i
        .endif
    .endr
    .if \main==4
        vaddps xmm0,xmm0,xmm2
        vaddps xmm1,xmm1,xmm3
        vaddps xmm0,xmm0,xmm1
    .else
        vaddps xmm0,xmm0,xmm1
        vmovhlps xmm12,xmm0,xmm0
        vaddps xmm0,xmm0,xmm12
    .endif
    .if \tail==4
        vaddps xmm4,xmm4,xmm6
        vaddps xmm5,xmm5,xmm7
        vaddps xmm4,xmm4,xmm5
    .elseif \tail==2
        vaddps xmm4,xmm4,xmm5
        vmovhlps xmm12,xmm4,xmm4
        vaddps xmm4,xmm4,xmm12
    .elseif \tail==1
        vmovhlps xmm12,xmm\main,xmm\main
        vaddps xmm\main,xmm\main,xmm12
        vshufps xmm12,xmm\main,xmm\main,0x55
        vaddss xmm\main,xmm\main,xmm12
    .endif
    .irp i,0,1,2,3
        .if \i<\main
            mov rax,[rdx+8*\i]
            vextractps DWORD PTR [rax+4*r10],xmm0,\i
        .endif
        .if \i<\tail-\pad
            mov rax,[rdx+8*(\main+\i)]
            vextractps DWORD PTR [rax+4*r10],xmm\main,\i
        .endif
    .endr
    .if \slice
        shl r10,8
        add r10,256
    .else
        inc r10
    .endif
    jne .Ltranspose_row\@
.Ldone_slice\@:
finish \name
.endm
.macro transpose_width n,main,tail,pad=0
transpose_rows llmcpu_q8_transpose\n,\main,\tail,0,\pad
transpose_rows llmcpu_q8_transpose\n\()_ahead,\main,\tail,1,\pad
.endm
transpose_width 2,2,0
transpose_width 3,2,1
transpose_width 4,4,0
transpose_width 5,4,1
transpose_width 6,4,2
transpose_width 7,4,4,1
transpose_width 8,4,4
transpose_rows llmcpu_q8_slice3,2,1,0,0,1
transpose_rows llmcpu_q8_slice4,4,0,0,0,1
transpose_rows llmcpu_q8_slice5,4,1,0,0,1
transpose_rows llmcpu_q8_slice6,4,2,0,0,1
transpose_rows llmcpu_q8_slice7,4,4,0,1,1
transpose_rows llmcpu_q8_slice8,4,4,0,0,1
.purgem transpose_width
.purgem transpose_stripe
.purgem transpose_rows
.purgem transpose_inputs

// Four inputs and two adjacent output rows. The two dots in a stripe
// start at the same correction. With all 16 registers occupied, the
// integer variant recovers one register by using vcvtdq2ps. Its signed
// four-byte dot has magnitude <= 4*128*127, so the conversion is exact.
// Both variants keep K in order and preserve the reference reduction.
// (blocks <= 256, four output ends, contiguous weights, inputs, even rows)
.macro twin_stripe i,j,integer
    vmovdqa ymm12,[r9+64*\i+32]
    vmovdqa ymm13,ymm12
    .if \integer
        vmovdqa ymm15,[r9+64*\i]
        vpshufd ymm14,ymm8,0x55*\i
        {vex} vpdpbusd ymm12,ymm14,ymm15
        vpshufd ymm14,ymm9,0x55*\i
        {vex} vpdpbusd ymm13,ymm14,ymm15
        vcvtdq2ps ymm12,ymm12
        vcvtdq2ps ymm13,ymm13
    .else
        vpshufd ymm14,ymm8,0x55*\i
        {vex} vpdpbusd ymm12,ymm14,[r9+64*\i]
        vpshufd ymm14,ymm9,0x55*\i
        {vex} vpdpbusd ymm13,ymm14,[r9+64*\i]
        vsubps ymm12,ymm12,ymm15
        vsubps ymm13,ymm13,ymm15
    .endif
    vfmadd231ps ymm\i,ymm12,ymm10
    vfmadd231ps ymm\j,ymm13,ymm11
.endm

.macro twin_rows name,integer,ahead
vnni_entry \name,1
#ifdef _WIN32
    // The last eight local bytes and the caller's first argument slot.
    mov [rsp+160],rdx
    mov [rsp+176],ecx
#endif
    imul r11d,ecx,34
    lea rdx,[rip+ggml_table_f32_f16]
    neg r10
    .if !\integer
        vmovdqa ymm15,[rip+.Lmantissa_base]
    .endif
.Ltwin_next\@:
    f32_pair_init
.p2align 5
.Ltwin_block\@:
    .if \ahead
        prefetcht0 [r8+1536]
        prefetcht0 [r8+r11+1536]
    .endif
    vmovdqa ymm14,[rip+.Lflip]
    vpxor ymm8,ymm14,[r8+2]
    vpxor ymm9,ymm14,[r8+r11+2]
    movzx eax,word ptr [r8]
    vbroadcastss ymm10,[rdx+rax*4]
    movzx eax,word ptr [r8+r11]
    vbroadcastss ymm11,[rdx+rax*4]
    vmovaps ymm12,[r9+256]
    vmulps ymm10,ymm10,ymm12
    vmulps ymm11,ymm11,ymm12
    twin_stripe 0,4,\integer
    twin_stripe 1,5,\integer
    twin_stripe 2,6,\integer
    twin_stripe 3,7,\integer
    add r8,34
    add r9,288
    dec ecx
    jne .Ltwin_block\@
    add r8,r11
#ifdef _WIN32
    mov ecx,[rsp+176]
#else
    mov ecx,edi
#endif
    imul eax,ecx,288
    sub r9,rax
    .irp i,0,1,2,3,4,5,6,7
        vextractf128 xmm12,ymm\i,1
        vaddps xmm\i,xmm12,xmm\i
    .endr
    vaddps xmm0,xmm0,xmm2
    vaddps xmm1,xmm1,xmm3
    vaddps xmm4,xmm4,xmm6
    vaddps xmm5,xmm5,xmm7
    vaddps xmm0,xmm0,xmm1
    vaddps xmm4,xmm4,xmm5
    vunpcklps xmm12,xmm0,xmm4
    vunpckhps xmm13,xmm0,xmm4
#ifdef _WIN32
    mov rax,[rsp+160]
#else
    mov rax,rsi
#endif
    mov rdx,[rax]
    vmovlps [rdx+4*r10],xmm12
    mov rdx,[rax+8]
    vmovhps [rdx+4*r10],xmm12
    mov rdx,[rax+16]
    vmovlps [rdx+4*r10],xmm13
    mov rdx,[rax+24]
    vmovhps [rdx+4*r10],xmm13
    lea rdx,[rip+ggml_table_f32_f16]
    add r10,2
    jne .Ltwin_next\@
finish \name
.endm
twin_rows llmcpu_q8_twin,0,0
twin_rows llmcpu_q8_twin_ahead,0,1
twin_rows llmcpu_q8_integer,1,0
twin_rows llmcpu_q8_integer_ahead,1,1
.purgem twin_rows
.purgem twin_stripe

// Keep the two 128-bit halves of a register on two different tokens.
// Each pair of activations contributes 160 bytes per 32 input columns:
// two 32-byte signed inputs, two vectors of mantissa-biased correction
// terms and ONE scale vector shared by both halves of each dot.
// (blocks, aligned workspace, two or four input/output descriptors)
.macro dual_prepare name,pairs
vnni_entry \name,0,2
    check_unbias .Ldual_end\@
    vmovdqa ymm14,[rip+.Lflip]
    vmovdqa ymm15,[rip+.Lmantissa_base]
    vpxor ymm13,ymm13,ymm13
    .if \pairs == 2
        mov r11d,2
    .endif
.Ldual_next\@:
    mov r9,[r8]
    mov r10,[r8+16*\pairs]
    mov eax,ecx
.p2align 5
.Ldual_prep\@:
    vmovdqu xmm0,[r9+2]
    vmovdqu xmm1,[r9+18]
    vinserti128 ymm0,ymm0,[r10+2],1
    vinserti128 ymm1,ymm1,[r10+18],1
    vpcmpeqb ymm2,ymm0,ymm14
    vpcmpeqb ymm3,ymm1,ymm14
    vpor ymm13,ymm13,ymm2
    vpor ymm13,ymm13,ymm3
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
    {vex} vpdpbusd ymm2,ymm14,ymm0
    {vex} vpdpbusd ymm3,ymm14,ymm1
    vpsubd ymm2,ymm15,ymm2
    vpsubd ymm3,ymm15,ymm3
    vpbroadcastw xmm4,[r9]
    vpbroadcastw xmm5,[r10]
    vpunpcklqdq xmm4,xmm4,xmm5
    vcvtph2ps ymm4,xmm4
    vmovdqa [rdx],ymm0
    vmovdqa [rdx+32],ymm1
    vmovdqa [rdx+64],ymm2
    vmovdqa [rdx+96],ymm3
    vmovaps [rdx+128],ymm4
    add r9,34
    add r10,34
    add rdx,160*\pairs
    dec eax
    jne .Ldual_prep\@
    .if \pairs == 2
        imul eax,ecx,320
        sub rdx,rax
        add rdx,160
        add r8,16
        dec r11d
        jne .Ldual_next\@
    .endif
    vpmovmskb eax,ymm13
.Ldual_end\@:
finish \name,2
.endm
dual_prepare llmcpu_prepare_q8_dual2,1
dual_prepare llmcpu_prepare_q8_dual4,2
.purgem check_unbias

// Broadcast one weight half to both tokens. The product of the two
// binary16 scales is reused by the low and high halves. For two tokens,
// hold both correction vectors across all four adjacent weight rows.
.macro dual_row addr,a,b,c,d,pairs
    vbroadcasti128 ymm8,[\addr+2]
    vbroadcasti128 ymm9,[\addr+18]
    vpxor ymm8,ymm8,ymm15
    vpxor ymm9,ymm9,ymm15
    vpbroadcastw xmm10,[\addr]
    vcvtph2ps ymm10,xmm10
    .if \pairs == 1
        vmovdqa ymm11,ymm12
        {vex} vpdpbusd ymm11,ymm8,[r9]
        vmovdqa ymm8,ymm13
        {vex} vpdpbusd ymm8,ymm9,[r9+32]
        vmulps ymm10,ymm10,[r9+128]
        vsubps ymm11,ymm11,ymm14
        vsubps ymm8,ymm8,ymm14
        vfmadd231ps ymm\a,ymm11,ymm10
        vfmadd231ps ymm\b,ymm8,ymm10
    .else
        .irp p,0,160
            vmovdqa ymm11,[r9+\p+64]
            vmovdqa ymm12,[r9+\p+96]
            {vex} vpdpbusd ymm11,ymm8,[r9+\p]
            {vex} vpdpbusd ymm12,ymm9,[r9+\p+32]
            vmulps ymm13,ymm10,[r9+\p+128]
            vsubps ymm11,ymm11,ymm14
            vsubps ymm12,ymm12,ymm14
            .if \p
                vfmadd231ps ymm\c,ymm11,ymm13
                vfmadd231ps ymm\d,ymm12,ymm13
            .else
                vfmadd231ps ymm\a,ymm11,ymm13
                vfmadd231ps ymm\b,ymm12,ymm13
            .endif
        .endr
    .endif
.endm

// (blocks, eight results, unmodified Q8_0 rows, prepared input, row stride)
.macro dual_product name,pairs
vnni_entry \name,1
    .irp i,0,1,2,3,4,5,6,7
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    vmovdqa ymm15,[rip+.Lflip]
    vmovdqa ymm14,[rip+.Lmantissa_base]
.p2align 5
.Ldual_product\@:
    .if \pairs == 1
        lea rax,[r8+2*r10]
        vmovdqa ymm12,[r9+64]
        vmovdqa ymm13,[r9+96]
        dual_row r8,0,1,0,0,1
        dual_row r8+r10,2,3,0,0,1
        dual_row rax,4,5,0,0,1
        dual_row rax+r10,6,7,0,0,1
    .else
        dual_row r8,0,1,2,3,2
        dual_row r8+r10,4,5,6,7,2
    .endif
    add r8,34
    add r9,160*\pairs
    dec ecx
    jne .Ldual_product\@
    // Same (4+4), (2+2), (1+1) tree as reduce_rows. For four
    // tokens the inputs were paired (0,2), (1,3). Restore row order.
    vaddps ymm0,ymm1,ymm0
    vaddps ymm2,ymm3,ymm2
    vaddps ymm4,ymm5,ymm4
    vaddps ymm6,ymm7,ymm6
    vshufps ymm8,ymm0,ymm2,0x44
    vshufps ymm9,ymm0,ymm2,0xee
    vshufps ymm10,ymm4,ymm6,0x44
    vshufps ymm11,ymm4,ymm6,0xee
    vaddps ymm8,ymm8,ymm9
    vaddps ymm10,ymm10,ymm11
    vhaddps ymm0,ymm8,ymm10
    .if \pairs == 2
        vpermq ymm0,ymm0,0xd8
    .endif
    vmovups [rdx],ymm0
finish \name
.endm
dual_product llmcpu_q8_dual2,1
dual_product llmcpu_q8_dual4,2
.purgem dual_prepare
.purgem dual_row
.purgem dual_product

// Transpose the two upper bits of the row and four-byte column indices.
// For the lowest bit, blend pairs of rows instead. Stripe j, lane i has
// neuron i XOR (j & 1) and reduction term (j & ~1) + (i & 1). Adjacent
// stripes can now share broadcasts of eight input bytes and two seeds.
.macro diagonal_pairs
    vpunpcklqdq ymm8,ymm0,ymm2
    vpunpckhqdq ymm10,ymm0,ymm2
    vpunpcklqdq ymm9,ymm1,ymm3
    vpunpckhqdq ymm11,ymm1,ymm3
    vpunpcklqdq ymm12,ymm4,ymm6
    vpunpckhqdq ymm14,ymm4,ymm6
    vpunpcklqdq ymm13,ymm5,ymm7
    vpunpckhqdq ymm15,ymm5,ymm7
    vperm2i128 ymm0,ymm8,ymm12,0x20
    vperm2i128 ymm4,ymm8,ymm12,0x31
    vperm2i128 ymm1,ymm9,ymm13,0x20
    vperm2i128 ymm5,ymm9,ymm13,0x31
    vperm2i128 ymm2,ymm10,ymm14,0x20
    vperm2i128 ymm6,ymm10,ymm14,0x31
    vperm2i128 ymm3,ymm11,ymm15,0x20
    vperm2i128 ymm7,ymm11,ymm15,0x31
    vpblendd ymm8,ymm0,ymm1,0xaa
    vpblendd ymm9,ymm1,ymm0,0xaa
    vpblendd ymm10,ymm2,ymm3,0xaa
    vpblendd ymm11,ymm3,ymm2,0xaa
    vpblendd ymm12,ymm4,ymm5,0xaa
    vpblendd ymm13,ymm5,ymm4,0xaa
    vpblendd ymm14,ymm6,ymm7,0xaa
    vpblendd ymm15,ymm7,ymm6,0xaa
.endm

// Eight rows in four-byte stripes, followed by the eight FP32 scales.
// Ordered dots and regrouped prompt dots can share the plain transpose.
// (blocks, destination, source row 0, row stride)
.macro prompt_weights name, bits,diagonal=0
entry \name,0
    lea r10,[r9+2*r9]
    lea r11,[r8+4*r9]
.p2align 5
.Lprompt_w8\@:
    vmovd xmm12,[r8]
    vpinsrw xmm12,xmm12,[r8+r9],1
    vpinsrw xmm12,xmm12,[r8+2*r9],2
    vpinsrw xmm12,xmm12,[r8+r10],3
    vmovd xmm13,[r11]
    vpinsrw xmm13,xmm13,[r11+r9],1
    vpinsrw xmm13,xmm13,[r11+2*r9],2
    vpinsrw xmm13,xmm13,[r11+r10],3
    vpunpcklqdq xmm12,xmm12,xmm13
    vcvtph2ps ymm12,xmm12
    vmovaps [rdx+256],ymm12
    .if \bits == 5
        // Add 112 to the raw unsigned Q5 codes. This embeds -16..15
        // into the very same offset-128 domain as the Q8 panel.
        vmovdqa ymm14,[rip+.Lq5_panel]
        unpack32 5,0,11,r8
        unpack32 5,1,11,r8+r9
        unpack32 5,2,11,r8+2*r9
        unpack32 5,3,11,r8+r10
        unpack32 5,4,11,r11
        unpack32 5,5,11,r11+r9
        unpack32 5,6,11,r11+2*r9
        unpack32 5,7,11,r11+r10
        .irp i,0,1,2,3,4,5,6,7
            vpaddb ymm\i,ymm\i,ymm14
        .endr
    .else
        vmovdqa ymm15,[rip+.Lflip]
        vpxor ymm0,ymm15,[r8+2]
        vpxor ymm1,ymm15,[r8+r9+2]
        vpxor ymm2,ymm15,[r8+2*r9+2]
        vpxor ymm3,ymm15,[r8+r10+2]
        vpxor ymm4,ymm15,[r11+2]
        vpxor ymm5,ymm15,[r11+r9+2]
        vpxor ymm6,ymm15,[r11+2*r9+2]
        vpxor ymm7,ymm15,[r11+r10+2]
    .endif
    .if \diagonal
        diagonal_pairs
    .else
        transpose_dword_rows
    .endif
    .irp i,8,9,10,11,12,13,14,15
        vmovdqa [rdx+32*(\i-8)],ymm\i
    .endr
    add rdx,288
    .if \bits == 5
        add r8,22
        add r11,22
    .else
        add r8,34
        add r11,34
    .endif
    dec ecx
    jne .Lprompt_w8\@
finish \name
.endm
prompt_weights llmcpu_prompt_w8,8
prompt_weights llmcpu_prompt_w5,5
prompt_weights llmcpu_diagonal_w8,8,1
prompt_weights llmcpu_diagonal_w5,5,1

// Expand eight rows of a joint expert into the same ordered VNNI
// panel as prompt_w5 and prompt_w8. The low half and the high half
// have independent alphabets and share the original FP16 block scale.
.macro joint_panel_row i
    movzx eax,WORD PTR [r8+16]
    vmovdqu ymm\i,[r11+4*rax]
    shr eax,3
    vmovss xmm10,[r10+4*rax]
    vbroadcasti128 ymm8,[r8]
    vpsrlw ymm9,ymm8,4
    vpblendd ymm8,ymm8,ymm9,0xf0
    vpand ymm8,ymm8,ymm15
    vpshufb ymm\i,ymm\i,ymm8
    vmovss [rdx+256+4*\i],xmm10
    add r8,r9
.endm

// (blocks, destination, source, row stride, reserved, JointTable)
entry llmcpu_prompt_joint,2
    mov r10,[r11+8]
    mov r11,[r11]
.p2align 5
.Ljoint_w8:
    vmovdqa ymm15,[rip+.Lnibbles]
    .irp i,0,1,2,3,4,5,6,7
        joint_panel_row \i
    .endr
    transpose_dword_rows
    .irp i,8,9,10,11,12,13,14,15
        vmovdqa [rdx+32*(\i-8)],ymm\i
    .endr
    add rdx,288
    lea rax,[8*r9]
    sub r8,rax
    add r8,18
    dec ecx
    jne .Ljoint_w8
finish llmcpu_prompt_joint

// Move the eight reduction lanes into separate registers. The scale
// vector is shared by all eight partial sums, and the final butterfly
// has precisely the same operand order as reduce8.
.macro ordered_products woff,xoff,mantissa=0
    .irp j,0,1,2,3,4,5,6,7
        vpbroadcastd ymm8,[r9+32+4*\j+\xoff]
        vpbroadcastd ymm9,[r9+4*\j+\xoff]
        vmovdqa ymm10,[r8+32*\j+\woff]
        {vex} vpdpbusd ymm8,ymm10,ymm9
        .if \mantissa
            // The integer accumulator now contains the FP32 bits for
            // 12582912 + dot. Subtract the exact origin in FP32.
            vsubps ymm8,ymm8,ymm14
        .else
            vcvtdq2ps ymm8,ymm8
        .endif
        vfmadd231ps ymm\j,ymm8,ymm15
    .endr
.endm

#ifndef LLMCPU_VL
// Qwen4 sparse attention. The full-set path compares integer encodings
// so NaNs, infinity and either sign above 2^30 always fail the guard.
// Inputs and outputs can be unaligned. Count is in groups of eight.
entry llmcpu_qsa_safe,0,0
    vpxor ymm0,ymm0,ymm0
.p2align 5
.Lqsa_bounds:
    vmovdqu ymm1,[rdx]
    vpslld ymm1,ymm1,1
    vpmaxud ymm0,ymm0,ymm1
    add rdx,32
    dec ecx
    jne .Lqsa_bounds
    vpsrld ymm0,ymm0,1
    vpbroadcastd ymm1,[rip+.Lqsa_max]
    vpcmpgtd ymm0,ymm0,ymm1
    xor eax,eax
    vptest ymm0,ymm0
    sete al
finish llmcpu_qsa_safe,0

entry llmcpu_qsa_ids,0,0
    vmovdqa ymm0,[rip+.Lqsa_first]
    vpbroadcastd ymm1,[rip+.Lqsa_step]
.p2align 5
.Lqsa_ids:
    vmovdqu [rdx],ymm0
    vpaddd ymm0,ymm0,ymm1
    add rdx,32
    dec ecx
    jne .Lqsa_ids
finish llmcpu_qsa_ids,0

// Verify one or two trailing KV pages before reducing the query as
// a shorter decode. Only the exact FP16 -infinity encoding may vanish.
// A finite bias, signed zero, +inf or NaN keeps the original extent.
entry llmcpu_masked_pages,0,0
    xor eax,eax
    lea r8d,[rcx-1]
    cmp r8d,1
    ja .Lpages_done
    vpcmpeqd ymm4,ymm4,ymm4
    vpsllw ymm4,ymm4,10
    shl ecx,2
.p2align 5
.Lpages_more:
    vpcmpeqw ymm0,ymm4,[rdx]
    vpcmpeqw ymm1,ymm4,[rdx+32]
    vpcmpeqw ymm2,ymm4,[rdx+64]
    vpcmpeqw ymm3,ymm4,[rdx+96]
    vpand ymm0,ymm0,ymm1
    vpand ymm2,ymm2,ymm3
    vpand ymm0,ymm0,ymm2
    vpmovmskb r8d,ymm0
    cmp r8d,-1
    jne .Lpages_done
    add rdx,128
    dec ecx
    jne .Lpages_more
    mov eax,1
.Lpages_done:
finish llmcpu_masked_pages,0

entry llmcpu_qsa_mask,0,0
.p2align 5
.Lqsa_mask:
    vcvtph2ps ymm0,XMMWORD PTR [r8]
    vmovups [rdx],ymm0
    add r8,16
    add rdx,32
    dec ecx
    jne .Lqsa_mask
finish llmcpu_qsa_mask,0
.p2align 5
.Lqsa_first:
    .long 0,1,2,3,4,5,6,7
.Lqsa_step:
    .long 8
.Lqsa_max:
    .long 0x4e800000

// One bit per visible entry for each of eight queries over a shared
// 32-cell tile. Return their union in bits 0..31 and mark any mask
// other than +0 or -infinity in bit 32 so the caller can fall back.
// (query count, bit sets, first binary16 mask row, stride in bytes)
entry llmcpu_qsa_visible,0,0
    xor eax,eax
    vpxor ymm4,ymm4,ymm4
    vpcmpeqd ymm5,ymm5,ymm5
    vpsllw ymm5,ymm5,10
.p2align 5
.Lqsa_visibility:
    vmovdqu ymm0,[r8]
    vmovdqu ymm1,[r8+32]
    vpcmpeqw ymm2,ymm0,ymm5
    vpcmpeqw ymm3,ymm1,ymm5
    vpandn ymm0,ymm2,ymm0
    vpandn ymm1,ymm3,ymm1
    vpacksswb ymm2,ymm2,ymm3
    vpor ymm4,ymm4,ymm0
    vpor ymm4,ymm4,ymm1
    vpermq ymm2,ymm2,0xd8
    vpmovmskb r10d,ymm2
    not r10d
    or eax,r10d
    mov [rdx],r10d
    add r8,r9
    add rdx,4
    dec ecx
    jne .Lqsa_visibility
    xor r10d,r10d
    vptest ymm4,ymm4
    setnz r10b
    shl r10,32
    or rax,r10
finish llmcpu_qsa_visible,0

// Shared F16 key/value reads for two or three query heads. Queries stay
// in FP32. Each head preserves the mixed F16 x FP32 reduction order.
// (key count, output, first key, queries, width, key stride in bytes).
.macro kv_dot_lane h,a,b,c,heads
    vcvtph2ps ymm12,XMMWORD PTR [r8+16*\h]
    vfmadd231ps ymm\a,ymm12,[r9+32*\h]
    vfmadd231ps ymm\b,ymm12,[r9+r10+32*\h]
    .if \heads == 3
        vfmadd231ps ymm\c,ymm12,[r9+r10*2+32*\h]
    .endif
.endm
.macro kv_reduce a,b,c,d
    vaddps ymm\a,ymm\a,ymm\b
    vaddps ymm\c,ymm\c,ymm\d
    vaddps ymm\a,ymm\a,ymm\c
    vextractf128 xmm12,ymm\a,1
    vaddps xmm\a,xmm\a,xmm12
.endm
.macro kv_scores name,heads,indexed=0
entry \name,2
    .if \indexed
        mov r11,r8
    .else
        lea rax,[r10*2]
        sub r11,rax
    .endif
    shl r10,2
.p2align 5
.Lkv_key\@:
    .if \indexed
        mov r8,[r11]
        add r11,8
    .endif
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
        .if \i < 4*\heads
            vxorps xmm\i,xmm\i,xmm\i
        .endif
    .endr
    mov rax,r10
.Lkv_dot\@:
    kv_dot_lane 0,0,4,8,\heads
    kv_dot_lane 1,1,5,9,\heads
    kv_dot_lane 2,2,6,10,\heads
    kv_dot_lane 3,3,7,11,\heads
    add r8,64
    add r9,128
    sub rax,128
    jne .Lkv_dot\@
    sub r9,r10
    .if !\indexed
        add r8,r11
    .endif
    kv_reduce 0,1,2,3
    kv_reduce 4,5,6,7
    vshufps xmm12,xmm0,xmm4,0x44
    vshufps xmm13,xmm0,xmm4,0xee
    vaddps xmm0,xmm12,xmm13
    .if \heads == 3
        kv_reduce 8,9,10,11
        vmovhlps xmm12,xmm8,xmm8
        vaddps xmm8,xmm8,xmm12
        vhaddps xmm0,xmm0,xmm8
        vextractps [rdx+8],xmm0,2
    .else
        vhaddps xmm0,xmm0,xmm0
    .endif
    vmovq [rdx],xmm0
    add rdx,4*\heads
    dec ecx
    jne .Lkv_key\@
finish \name
.endm
kv_scores llmcpu_kv_scores2,2
kv_scores llmcpu_kv_scores3,3
kv_scores llmcpu_kv_indexed2,2,1
kv_scores llmcpu_kv_indexed3,3,1

// Keep a slab of 32 value coordinates per head in registers. Replay each
// key's two softmax factors in the same order as the streaming reference.
// (record count, head sums, records, head width)
.macro kv_value_lane a,b,c,heads
    vcvtph2ps ymm15,XMMWORD PTR [rax+r11+16*\a]
    vfmadd231ps ymm\a,ymm15,ymm12
    vfmadd231ps ymm\b,ymm15,ymm13
    .if \heads == 3
        vfmadd231ps ymm\c,ymm15,ymm14
    .endif
.endm
.macro kv_values name,heads
entry \name,0
    mov r10d,r9d
    shl r10,2
    imul ecx,ecx,40
    lea r9,[r8+rcx]
    xor r11d,r11d
.Lkv_slab\@:
    .irp i,0,1,2,3
        vmovups ymm\i,[rdx+32*\i]
    .endr
    .irp i,4,5,6,7
        vmovups ymm\i,[rdx+r10+32*(\i-4)]
    .endr
    .if \heads == 3
        .irp i,8,9,10,11
            vmovups ymm\i,[rdx+r10*2+32*(\i-8)]
        .endr
    .endif
.p2align 5
.Lkv_step\@:
    mov rax,[r8]
    cmp DWORD PTR [r8+32],0
    je .Lkv_accumulate\@
    vbroadcastss ymm12,[r8+20]
    vbroadcastss ymm13,[r8+24]
    .irp i,0,1,2,3
        vmulps ymm\i,ymm\i,ymm12
    .endr
    .irp i,4,5,6,7
        vmulps ymm\i,ymm\i,ymm13
    .endr
    .if \heads == 3
        vbroadcastss ymm14,[r8+28]
        .irp i,8,9,10,11
            vmulps ymm\i,ymm\i,ymm14
        .endr
    .endif
.Lkv_accumulate\@:
    vbroadcastss ymm12,[r8+8]
    vbroadcastss ymm13,[r8+12]
    .if \heads == 3
        vbroadcastss ymm14,[r8+16]
    .endif
    kv_value_lane 0,4,8,\heads
    kv_value_lane 1,5,9,\heads
    kv_value_lane 2,6,10,\heads
    kv_value_lane 3,7,11,\heads
    add r8,40
    cmp r8,r9
    jb .Lkv_step\@
    sub r8,rcx
    .irp i,0,1,2,3
        vmovups [rdx+32*\i],ymm\i
    .endr
    .irp i,4,5,6,7
        vmovups [rdx+r10+32*(\i-4)],ymm\i
    .endr
    .if \heads == 3
        .irp i,8,9,10,11
            vmovups [rdx+r10*2+32*(\i-8)],ymm\i
        .endr
    .endif
    add rdx,128
    add r11,64
    lea rax,[r11+r11]
    cmp rax,r10
    jb .Lkv_slab\@
finish \name
.endm
kv_values llmcpu_kv_values2,2
kv_values llmcpu_kv_values3,3
.purgem kv_dot_lane
.purgem kv_reduce
.purgem kv_scores
.purgem kv_values
.purgem kv_value_lane

#endif

.macro ordered_sum
    vaddps ymm0,ymm4,ymm0
    vaddps ymm1,ymm5,ymm1
    vaddps ymm2,ymm6,ymm2
    vaddps ymm3,ymm7,ymm3
    vaddps ymm0,ymm0,ymm2
    vaddps ymm1,ymm1,ymm3
    vaddps ymm0,ymm0,ymm1
    vmovups [rdx],ymm0
.endm

vnni_entry llmcpu_prompt_ordered,0
    // Requires prepare32_mantissa. The signed sum of four byte products
    // is at most 65536 in magnitude. Throughout [2^23,2^24), every change
    // of one in the FP32 encoding changes the number by exactly one.
    vbroadcastss ymm14,[rip+.Lmantissa_base]
    f32_pair_init
.p2align 5
.Lprompt_ordered:
    vbroadcastss ymm15,[r9+64]
    vmulps ymm15,ymm15,[r8+256]
    ordered_products 0,0,1
    add r8,288
    add r9,96
    dec ecx
    jne .Lprompt_ordered
    ordered_sum
finish llmcpu_prompt_ordered

// A pair of adjacent stripes uses the original signed
// four-byte dot and its own exact FP32 scale product in each lane.
// Across K, odd stripes carry the adjacent neuron's scale and sum.
// Restore the low bit of the row number once, at the last reduction.
.macro diagonal_dot even,odd,woff=0,xoff=0
    vpbroadcastq ymm8,[r9+\xoff+4*\even]
    vpbroadcastq ymm9,[r9+\xoff+32+4*\even]
    vmovdqa ymm10,ymm9
    vmovdqa ymm11,[r8+\woff+32*\even]
    vmovdqa ymm13,[r8+\woff+32*\odd]
    {vex} vpdpbusd ymm10,ymm11,ymm8
    {vex} vpdpbusd ymm9,ymm13,ymm8
    vsubps ymm10,ymm10,ymm15
    vsubps ymm9,ymm9,ymm15
    vfmadd231ps ymm\even,ymm10,ymm14
    vfmadd231ps ymm\odd,ymm9,ymm12
.endm

.macro diagonal_reduce
    vaddps ymm0,ymm4,ymm0
    vaddps ymm1,ymm5,ymm1
    vaddps ymm2,ymm6,ymm2
    vaddps ymm3,ymm7,ymm3
    vaddps ymm0,ymm0,ymm2
    vaddps ymm1,ymm1,ymm3
    vpshufd ymm1,ymm1,0xb1
    // Restore the operand order even for the odd-numbered neurons.
    vblendps ymm2,ymm0,ymm1,0xaa
    vblendps ymm1,ymm1,ymm0,0xaa
    vaddps ymm0,ymm2,ymm1
    vmovups [rdx],ymm0
.endm

// Carry all 8 x 8 partial sums across pieces of a wide K dimension.
// Flags bit 0 reloads sums, bit 1 finishes the reduction. Rounding
// stays identical to the uninterrupted kernel. State is 32-byte aligned.
.macro diagonal_product name, carry
vnni_entry \name,3*\carry
    vmovaps ymm15,[rip+.Lmantissa_base]
.if \carry
    test r11d,1
    jz .Linit\@
    .irp i,0,1,2,3,4,5,6,7
        vmovaps ymm\i,[r10+32*\i]
    .endr
    jmp .Lstep\@
.Linit\@:
.endif
    f32_pair_init
.p2align 5
.Lstep\@:
    vmovaps ymm14,[r9+64]
    vmulps ymm14,ymm14,[r8+256]
    vpshufd ymm12,ymm14,0xb1
    diagonal_dot 0,1
    diagonal_dot 2,3
    diagonal_dot 4,5
    diagonal_dot 6,7
    add r8,288
    add r9,96
    dec ecx
    jne .Lstep\@
.if \carry
    test r11d,2
    jnz .Lreduce\@
    .irp i,0,1,2,3,4,5,6,7
        vmovaps [r10+32*\i],ymm\i
    .endr
    jmp .Lend\@
.Lreduce\@:
.endif
    diagonal_reduce
.Lend\@:
finish \name
.endm

diagonal_product llmcpu_prompt_diagonal,0
diagonal_product llmcpu_prompt_carry,1

// Offline 8 x 64 panels, two adjacent output rows intertwined.
// The 512 unsigned bytes are followed by 16 binary16 scales. Each
// stripe pair shares its input and biased seed. All eight floating
// point chains retain their original operation and reduction order.
// Same arguments and pitches as llmcpu_q8_packed_{cols,tokens}.
.macro paired_q8 name,batch
vnni_entry \name,1+\batch
    mov eax,ecx
    vmovaps ymm15,[rip+.Lmantissa_base]
.if \batch
    // Keep both bounded 32-bit strides live without a saved GPR.
    shl r11,32
    imul ecx,eax,544
    or r11,rcx
.else
    imul r11d,ecx,192
.endif
.Lpaired_row\@:
    f32_pair_init
    mov ecx,eax
.p2align 5
.Lpaired_k\@:
    .irp block,0,1
        vcvtph2ps ymm14,[r8+512+16*\block]
        vmulps ymm14,ymm14,[r9+64+96*\block]
        vpshufd ymm12,ymm14,0xb1
        diagonal_dot 0,1,256*\block,96*\block
        diagonal_dot 2,3,256*\block,96*\block
        diagonal_dot 4,5,256*\block,96*\block
        diagonal_dot 6,7,256*\block,96*\block
    .endr
    add r8,544
    add r9,192
    dec ecx
    jne .Lpaired_k\@
    diagonal_reduce
.if \batch
    mov ecx,r11d
    sub r8,rcx
    mov rcx,r11
    shr rcx,32
    add rdx,rcx
.else
    sub r9,r11
    add rdx,32
.endif
    dec r10d
    jne .Lpaired_row\@
finish \name
.endm
paired_q8 llmcpu_q8d_cols,0
paired_q8 llmcpu_q8d_tokens,1

// Dense decode with no format expansion. Each 8 x 64 tile has 512
// offset bytes and two groups of eight half scales. Grouping two
// blocks together keeps every stripe load aligned and needs no padding.
// For one input, iterate over output groups. For multiple inputs,
// hold the same weight group hot and advance the activation pointer.
// Both loops use the exact same sequence of products and reductions.
.macro packed_q8 name, batch
vnni_entry \name,1+\batch
    mov eax,ecx
    .if \batch
        vmovd xmm12,r11d
        imul r11d,ecx,544
    .else
        imul r11d,ecx,192
    .endif
.Lq8pack_rows\@:
    f32_pair_init
    mov ecx,eax
.p2align 5
.Lq8pack_groups\@:
    vcvtph2ps ymm15,[r8+512]
    vmulps ymm15,ymm15,[r9+64]
    ordered_products 0,0
    vcvtph2ps ymm15,[r8+528]
    vmulps ymm15,ymm15,[r9+160]
    ordered_products 256,96
    add r8,544
    add r9,192
    dec ecx
    jne .Lq8pack_groups\@
    ordered_sum
    .if \batch
        sub r8,r11
        vmovd ecx,xmm12
        add rdx,rcx
    .else
        sub r9,r11
        add rdx,32
    .endif
    dec r10d
    jne .Lq8pack_rows\@
finish \name
.endm
// (groups per row, output, packed tiles, prepared input, tiles)
packed_q8 llmcpu_q8_packed_cols,0
// (groups per row, output, packed tile, prepared inputs, tokens, output stride in bytes)
packed_q8 llmcpu_q8_packed_tokens,1

// Four signed vectors, four bias terms and four activation scales.
// (blocks, destination, source, stride, groups of 4)
.macro prompt_inputs name, indirect
vnni_entry \name,1
    .if \indirect
        mov r9,[r8+16]
        mov r10,[r8+32]
        mov r11,[r8+48]
        mov r8,[r8]
    .else
        lea r11,[r9+2*r9]
    .endif
    vmovdqa ymm15,[rip+.Lflip]
    vpxor ymm14,ymm14,ymm14
    vpxor ymm13,ymm13,ymm13
.Lprompt_group\@:
    mov eax,ecx
.p2align 5
.Lprompt_x4\@:
    .if \indirect
        vmovdqu ymm0,[r8+2]
        vmovdqu ymm1,[r9+2]
        vmovdqu ymm2,[r10+2]
        vmovdqu ymm3,[r11+2]
        vmovd xmm8,[r8]
        vpinsrw xmm8,xmm8,[r9],1
        vpinsrw xmm8,xmm8,[r10],2
        vpinsrw xmm8,xmm8,[r11],3
    .else
        vmovdqu ymm0,[r8+2]
        vmovdqu ymm1,[r8+r9+2]
        vmovdqu ymm2,[r8+2*r9+2]
        vmovdqu ymm3,[r8+r11+2]
        vmovd xmm8,[r8]
        vpinsrw xmm8,xmm8,[r8+r9],1
        vpinsrw xmm8,xmm8,[r8+2*r9],2
        vpinsrw xmm8,xmm8,[r8+r11],3
    .endif
    vcvtph2ps xmm8,xmm8
    vmovaps [rdx+144],xmm8
    .irp i,0,1,2,3
        vmovdqa [rdx+32*\i],ymm\i
        vpcmpeqb ymm9,ymm15,ymm\i
        vpor ymm14,ymm14,ymm9
    .endr
    vpxor ymm4,ymm4,ymm4
    vpxor ymm5,ymm5,ymm5
    vpxor ymm6,ymm6,ymm6
    vpxor ymm7,ymm7,ymm7
    {vex} vpdpbusd ymm4,ymm15,ymm0
    {vex} vpdpbusd ymm5,ymm15,ymm1
    {vex} vpdpbusd ymm6,ymm15,ymm2
    {vex} vpdpbusd ymm7,ymm15,ymm3
    vphaddd ymm4,ymm4,ymm5
    vphaddd ymm6,ymm6,ymm7
    vphaddd ymm4,ymm4,ymm6
    vextracti128 xmm5,ymm4,1
    vpaddd xmm4,xmm4,xmm5
    vpsubd xmm4,xmm13,xmm4
    vmovdqa [rdx+128],xmm4
    add rdx,160
    .if \indirect
        add r9,34
        add r10,34
        add r11,34
    .endif
    add r8,34
    dec eax
    jne .Lprompt_x4\@
    .if !\indirect
    imul eax,ecx,34
    lea r8,[r8+4*r9]
    sub r8,rax
    dec r10d
    jne .Lprompt_group\@
    .endif
    vpmovmskb eax,ymm14
finish \name
.endm
prompt_inputs llmcpu_prompt_x4,0
prompt_inputs llmcpu_prompt_gather,1

// For 8 rows x 4 columns, replace 32 vector scale multiplies, 32
// int-to-float conversions and 32 FMAs by four of each. The packed
// weights are reused over the whole group before the next 8 rows.
// (blocks, destination, packed W, packed X, output pitch in bytes, groups)
.macro prompt_compute name, indirect
vnni_entry \name,2
.Lpq_group\@:
    vxorps ymm0,ymm0,ymm0
    vxorps ymm1,ymm1,ymm1
    vxorps ymm2,ymm2,ymm2
    vxorps ymm3,ymm3,ymm3
    mov eax,ecx
.p2align 5
.Lprompt_q8\@:
    vpbroadcastd ymm4,[r9+128]
    vpbroadcastd ymm5,[r9+132]
    vpbroadcastd ymm6,[r9+136]
    vpbroadcastd ymm7,[r9+140]
    .irp j,0,1,2,3,4,5,6,7
        vmovdqa ymm8,[r8+32*\j]
        vpbroadcastd ymm9,[r9+4*\j]
        vpbroadcastd ymm10,[r9+32+4*\j]
        vpbroadcastd ymm11,[r9+64+4*\j]
        vpbroadcastd ymm12,[r9+96+4*\j]
        {vex} vpdpbusd ymm4,ymm8,ymm9
        {vex} vpdpbusd ymm5,ymm8,ymm10
        {vex} vpdpbusd ymm6,ymm8,ymm11
        {vex} vpdpbusd ymm7,ymm8,ymm12
    .endr
    vmovaps ymm8,[r8+256]
    vbroadcastss ymm9,[r9+144]
    vbroadcastss ymm10,[r9+148]
    vbroadcastss ymm11,[r9+152]
    vbroadcastss ymm12,[r9+156]
    vcvtdq2ps ymm4,ymm4
    vcvtdq2ps ymm5,ymm5
    vcvtdq2ps ymm6,ymm6
    vcvtdq2ps ymm7,ymm7
    vmulps ymm9,ymm8,ymm9
    vmulps ymm10,ymm8,ymm10
    vmulps ymm11,ymm8,ymm11
    vmulps ymm12,ymm8,ymm12
    vfmadd231ps ymm0,ymm4,ymm9
    vfmadd231ps ymm1,ymm5,ymm10
    vfmadd231ps ymm2,ymm6,ymm11
    vfmadd231ps ymm3,ymm7,ymm12
    add r8,288
    add r9,160
    dec eax
    jne .Lprompt_q8\@
    imul eax,ecx,288
    sub r8,rax
    .if \indirect
        .irp i,0,1,2,3
            mov rax,[rdx+8+16*\i]
            vmovups [rax+r10],ymm\i
        .endr
        add rdx,64
    .else
    vmovups [rdx],ymm0
    vmovups [rdx+r10],ymm1
    lea rdx,[rdx+2*r10]
    vmovups [rdx],ymm2
    vmovups [rdx+r10],ymm3
    lea rdx,[rdx+2*r10]
    .endif
    dec r11d
    jne .Lpq_group\@
finish \name
.endm
prompt_compute llmcpu_prompt_q8,0
prompt_compute llmcpu_prompt_scatter,1

// Three live columns are common when two guesses are verified with
// their anchor. Hold all twelve FP32 chains across the full dot product.
.macro triple_dot reg,t
    vmovdqa ymm12,[r9+32+96*\t]
    {vex} vpdpbusd ymm12,ymm14,[r9+96*\t]
    vmulps ymm13,ymm15,[r9+64+96*\t]
    vcvtdq2ps ymm12,ymm12
    vfmadd231ps ymm\reg,ymm12,ymm13
.endm
.macro triple_row bits,addr,a,b,c
    .if \bits == 8
        vmovdqa ymm15,[rip+.Lflip]
    .endif
    unpack32 \bits,14,15,\addr
    triple_dot \a,0
    triple_dot \b,1
    triple_dot \c,2
.endm
.macro three_tokens name,bits,step
vnni_entry \name,1
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    lea rax,[r8+2*r10]
.p2align 5
.Lthree_tokens\@:
    triple_row \bits,r8,0,4,8
    triple_row \bits,r8+r10,1,5,9
    triple_row \bits,rax,2,6,10
    triple_row \bits,rax+r10,3,7,11
    add r8,\step
    add rax,\step
    add r9,288
    dec ecx
    jne .Lthree_tokens\@
    reduce_rows 0,1,2,3,0
    reduce_rows 4,5,6,7,16
    reduce_rows 8,9,10,11,32
finish \name
.endm
three_tokens llmcpu_q5_three,5,22
three_tokens llmcpu_q8_three,8,34

// (blocks, scratch[4 or 8 floats], weights, first input, row stride, second input)
.macro four_rows name,bits,step,args,centered
vnni_entry \name,\args
    .irp i,0,1,2,3
        vxorps ymm\i,ymm\i,ymm\i
    .endr
    .if \args == 2
        .irp i,4,5,6,7
            vxorps ymm\i,ymm\i,ymm\i
        .endr
    .endif
.p2align 5
.Lrow_tile\@:
    .if \centered
        vmovdqa ymm8,[r9]
        vmovdqa ymm10,[r9+32]
        .if \args == 2
            vmovdqa ymm9,[r11]
            vmovdqa ymm11,[r11+32]
        .endif
    .else
        vmovdqu ymm8,[r9+2]
        vpbroadcastw xmm10,[r9]
        vcvtph2ps ymm10,xmm10
        vmovdqu ymm9,[r11+2]
        vpbroadcastw xmm11,[r11]
        vcvtph2ps ymm11,xmm11
        add r11,34
    .endif
    lea rax,[r8+2*r10]
    dot_row \bits,r8,0,4,(\args-1),\centered
    dot_row \bits,r8+r10,1,5,(\args-1),\centered
    dot_row \bits,rax,2,6,(\args-1),\centered
    dot_row \bits,rax+r10,3,7,(\args-1),\centered
    add r8,\step
    .if \centered
        add r9,96
        .if \args == 2
            add r11,96
        .endif
    .else
        add r9,34
    .endif
    dec ecx
    jne .Lrow_tile\@
    reduce_rows 0,1,2,3,0
    .if \args == 2
        reduce_rows 4,5,6,7,16
    .endif
finish \name
.endm
four_rows llmcpu_q5x4_pair,5,22,2,0
four_rows llmcpu_q8x4_pair,8,34,2,0
four_rows llmcpu_q5x4_offset,5,22,1,1
four_rows llmcpu_q8x4_offset,8,34,1,1
four_rows llmcpu_q5x4_offset_pair,5,22,2,1
four_rows llmcpu_q8x4_offset_pair,8,34,2,1

#ifndef LLMCPU_VL
// Lossless conversion from ordinary GGUF Q4_K to Q4_Kx8. A 4-by-4
// transpose of qwords moves 128 bytes without extracting scalar values.
.macro transpose_quant base, offset, half
    vmovdqu ymm0,[\base+16+\offset]
    vmovdqu ymm1,[\base+r9+16+\offset]
    vmovdqu ymm2,[\base+2*r9+16+\offset]
    vmovdqu ymm3,[\base+r11+16+\offset]
    vpunpcklqdq ymm4,ymm0,ymm1
    vpunpckhqdq ymm5,ymm0,ymm1
    vpunpcklqdq ymm6,ymm2,ymm3
    vpunpckhqdq ymm7,ymm2,ymm3
    vperm2i128 ymm0,ymm4,ymm6,0x20
    vperm2i128 ymm1,ymm5,ymm7,0x20
    vperm2i128 ymm2,ymm4,ymm6,0x31
    vperm2i128 ymm3,ymm5,ymm7,0x31
    .irp i,0,1,2,3
        vmovdqu [rdx+128+8*\offset+\half+64*\i],ymm\i
    .endr
.endm

// blocks per row, destination, source, source row stride in bytes, tiles
entry llmcpu_pack,1
    vmovd xmm15,ecx
    lea r11,[r9+2*r9]
.Lpack_tile:
    vmovd eax,xmm15
.p2align 5
.Lpack_block:
    lea rcx,[r8+4*r9]
    // Transpose the eight headers into d|dmin, a, b and c. The 12-byte
    // scale record in each row holds three dwords a, b and c. Each lane
    // of a and b has six low bits for subgroups 0..3 and two high bits
    // for 4..7. The remaining nibbles for 4..7 live together in c.
    vmovdqu xmm0,[r8]
    vmovdqu xmm1,[r8+r9]
    vmovdqu xmm2,[r8+2*r9]
    vmovdqu xmm3,[r8+r11]
    vinserti128 ymm0,ymm0,[rcx],1
    vinserti128 ymm1,ymm1,[rcx+r9],1
    vinserti128 ymm2,ymm2,[rcx+2*r9],1
    vinserti128 ymm3,ymm3,[rcx+r11],1
    vpunpckldq ymm4,ymm0,ymm1
    vpunpckhdq ymm5,ymm0,ymm1
    vpunpckldq ymm6,ymm2,ymm3
    vpunpckhdq ymm7,ymm2,ymm3
    vpunpcklqdq ymm8,ymm4,ymm6
    vpunpckhqdq ymm9,ymm4,ymm6
    vpunpcklqdq ymm10,ymm5,ymm7
    vpunpckhqdq ymm11,ymm5,ymm7
    vpshufb ymm8,ymm8,[rip+.Lhalves]
    vpermq ymm8,ymm8,0xd8
    vmovdqu [rdx],ymm8
    vperm2i128 ymm0,ymm9,ymm10,0x20
    vperm2i128 ymm1,ymm9,ymm10,0x31
    // First four groups: preserve six bits from rows 0..3, move the
    // upper two bits of each scale from rows 4..7 into the free bits.
    vpand ymm2,ymm0,[rip+.Lsix]
    vpsllw ymm3,ymm1,2
    vpand ymm3,ymm3,[rip+.Lhigh2]
    vpor ymm2,ymm2,ymm3
    // Last four groups: bit pairs come from both halves, while the
    // low nibbles are split into scale and minimum in separate lanes.
    vpand ymm4,ymm0,[rip+.Lhigh2]
    vpsrlw ymm4,ymm4,2
    vpand ymm5,ymm1,[rip+.Lhigh2]
    vpor ymm4,ymm4,ymm5
    vpsrlw xmm5,xmm11,4
    vinserti128 ymm6,ymm11,xmm5,1
    vpand ymm6,ymm6,[rip+.Lnibbles]
    vpor ymm4,ymm4,ymm6
    // c for groups 0..3 packs two nibbles. For 4..7 the originals
    // already contain the desired nibbles. Only transpose those.
    vextracti128 xmm5,ymm1,1
    vpsllw xmm5,xmm5,4
    vpand xmm5,xmm5,[rip+.Lhigh4]
    vpand xmm6,xmm1,[rip+.Lnibbles]
    vpor xmm6,xmm6,xmm5
    vinserti128 ymm6,ymm11,xmm6,0
    vperm2i128 ymm0,ymm2,ymm4,0x20
    vperm2i128 ymm1,ymm2,ymm4,0x31
    vpshufb ymm0,ymm0,[rip+.Ltranspose4]
    vpshufb ymm1,ymm1,[rip+.Ltranspose4]
    vpshufb ymm6,ymm6,[rip+.Ltranspose4]
    // Interleave 3-by-4 dwords into four consecutive 12-byte records
    // per lane, with no holes or overlapping stores.
    vpunpckldq ymm3,ymm0,ymm1
    vpunpckhdq ymm4,ymm0,ymm1
    vpshufd ymm5,ymm3,0x84
    vpshufd ymm0,ymm6,0x00
    vpblendd ymm5,ymm5,ymm0,0x44
    vpshufd ymm0,ymm3,0x0f
    vpblendd ymm0,ymm0,ymm6,0x22
    vpunpcklqdq ymm0,ymm0,ymm4
    vpshufd ymm7,ymm6,0xee
    vpshufd ymm8,ymm4,0xf8
    vpblendd ymm7,ymm7,ymm8,0x66
    vmovdqu [rdx+32],xmm5
    vmovdqu [rdx+48],xmm0
    vmovdqu [rdx+64],xmm7
    vextracti128 [rdx+80],ymm5,1
    vextracti128 [rdx+96],ymm0,1
    vextracti128 [rdx+112],ymm7,1
    .irp bytes,0,32,64,96
        transpose_quant r8,\bytes,0
        transpose_quant rcx,\bytes,32
    .endr
    add r8,144
    add rdx,1152
    dec eax
    jne .Lpack_block
    // The inner loop consumed one of the eight input rows.
    lea r8,[r8+4*r9]
    add r8,r11
    dec r10d
    jne .Lpack_tile
finish llmcpu_pack

// Bandwidth probe only. Walk complete cache lines, with four independent
// AVX2 chains. (number of 256-byte blocks, address). No write traffic.
.p2align 5
.globl llmcpu_stream_read
#ifndef _WIN32
.type llmcpu_stream_read,@function
#endif
llmcpu_stream_read:
#ifndef _WIN32
    mov rcx,rdi
    mov rdx,rsi
#endif
    .irp i,0,1,2,3
        vpxor ymm\i,ymm\i,ymm\i
    .endr
.p2align 5
.Lread_block:
    .irp j,0,128
        .irp i,0,1,2,3
            vpxor ymm\i,ymm\i,[rdx+\j+32*\i]
        .endr
    .endr
    add rdx,256
    dec rcx
    jne .Lread_block
    vpxor ymm0,ymm0,ymm1
    vpxor ymm2,ymm2,ymm3
    vpxor ymm0,ymm0,ymm2
    vextracti128 xmm1,ymm0,1
    vpxor xmm0,xmm0,xmm1
    vpsrldq xmm1,xmm0,8
    vpxor xmm0,xmm0,xmm1
    vmovq rax,xmm0
    vzeroupper
    ret
#ifndef _WIN32
.size llmcpu_stream_read,.-llmcpu_stream_read
#endif

// The cache probe supplies a shuffled cycle of whole cache lines.
// Each address depends on the previous load. No speculative strides.
// (groups of eight loads, initial pointer) -> final pointer
.p2align 5
.globl llmcpu_chase
#ifndef _WIN32
.type llmcpu_chase,@function
#endif
llmcpu_chase:
#ifndef _WIN32
    mov rcx,rdi
    mov rax,rsi
#else
    mov rax,rdx
#endif
.p2align 5
.Lchase:
    .rept 8
        mov rax,[rax]
    .endr
    dec rcx
    jne .Lchase
    ret
#ifndef _WIN32
.size llmcpu_chase,.-llmcpu_chase
#endif

// Four consecutive rows of p fields. Numeric fields are 0..999999.
// Extend eight columns of degree <= 2 from their last three records.
// The first difference increases by the second difference each step.
// A negative or seven-digit value makes the unsigned maximum too large.
// The three input rows contain 0..999999, so even an invalid first step
// cannot wrap before we record the invalid value. Never consume a failed
// forecast. (positive count, 8*count destinations, three rows of eight).
entry llmcpu_advance8,0,0
    xor eax,eax
    test ecx,ecx
    jle .Ladvance_done
    vmovdqu ymm0,[r8+64]
    vmovdqu ymm1,[r8+32]
    vpsubd ymm2,ymm1,[r8]
    vpsubd ymm1,ymm0,ymm1
    vpsubd ymm2,ymm1,ymm2
    vpxor ymm3,ymm3,ymm3
.p2align 4
.Ladvance_loop:
    vpaddd ymm1,ymm1,ymm2
    vpaddd ymm0,ymm0,ymm1
    vpmaxud ymm3,ymm3,ymm0
    vmovdqu [rdx],ymm0
    add rdx,32
    dec ecx
    jne .Ladvance_loop
    mov ecx,999999
    vmovd xmm4,ecx
    vpbroadcastd ymm4,xmm4
    vpminud ymm4,ymm4,ymm3
    vpxor ymm4,ymm4,ymm3
    vptest ymm4,ymm4
    sete al
.Ladvance_done:
finish llmcpu_advance8,0

// Ordinary token IDs are complemented, so the sign bit identifies them.
// Validate the third finite difference on numbers and exact equality
// wherever any row contains text. Return 1 for an arithmetic progression,
// 2 for a quadratic, 0 for a mismatch or an entirely static pattern.
// (p, first field). The overlapping tail repeats only idempotent tests.
entry llmcpu_period,0,2
    xor eax,eax
    test ecx,ecx
    jle .Lperiod_end
    mov ecx,ecx
    lea r8,[rdx+4*rcx]
    lea r9,[r8+4*rcx]
    lea r10,[r9+4*rcx]
    vpxor ymm4,ymm4,ymm4
    vpxor ymm5,ymm5,ymm5
    cmp ecx,8
    jae .Lperiod_big
    vmovd xmm12,ecx
    vpbroadcastd ymm12,xmm12
    vpcmpgtd ymm12,ymm12,[rip+.Lperiod_lanes]
    vpmaskmovd ymm0,ymm12,[r10]
    vpmaskmovd ymm1,ymm12,[r9]
    vpmaskmovd ymm2,ymm12,[r8]
    vpmaskmovd ymm3,ymm12,[rdx]
    xor ecx,ecx
    jmp .Lperiod_diff
.Lperiod_big:
    sub ecx,8
.p2align 4
.Lperiod_chunk:
    vmovdqu ymm0,[r10+4*rcx]
    vmovdqu ymm1,[r9+4*rcx]
    vmovdqu ymm2,[r8+4*rcx]
    vmovdqu ymm3,[rdx+4*rcx]
.Lperiod_diff:
    vpor ymm12,ymm0,ymm1
    vpor ymm13,ymm2,ymm3
    vpor ymm12,ymm12,ymm13
    vpsrad ymm12,ymm12,31
    vpsubd ymm0,ymm0,ymm1
    vpsubd ymm1,ymm1,ymm2
    vpsubd ymm2,ymm2,ymm3
    vpor ymm13,ymm0,ymm1
    vpor ymm13,ymm13,ymm2
    vptest ymm13,ymm12
    jnz .Lperiod_end
    vpor ymm4,ymm4,ymm13
    vpsubd ymm0,ymm0,ymm1
    vpsubd ymm1,ymm1,ymm2
    vpxor ymm2,ymm0,ymm1
    vptest ymm2,ymm2
    jnz .Lperiod_end
    vpor ymm5,ymm5,ymm0
    test ecx,ecx
    jz .Lperiod_valid
    sub ecx,8
    cmovb ecx,eax
    jmp .Lperiod_chunk
.Lperiod_valid:
    vptest ymm4,ymm4
    jz .Lperiod_end
    vptest ymm5,ymm5
    setnz al
    inc eax
.Lperiod_end:
finish llmcpu_period,2
.p2align 5
.Lperiod_lanes: .long 0,1,2,3,4,5,6,7

// Exact length of a common suffix of two token ranges. Pointers are
// one past their last element. A zero count never dereferences either.
// The highest mismatch in a block is the first when scanning backwards.
.p2align 5
.globl llmcpu_equal_suffix
#ifndef _WIN32
.type llmcpu_equal_suffix,@function
#endif
llmcpu_equal_suffix:
#ifndef _WIN32
    mov r8,rdx
    mov rdx,rsi
    mov rcx,rdi
#endif
    xor eax,eax
.Lsuffix_block:
    cmp r8,8
    jb .Lsuffix_tail
    sub rcx,32
    sub rdx,32
    vmovdqu ymm0,[rcx]
    vpcmpeqd ymm0,ymm0,[rdx]
    vmovmskps r9d,ymm0
    xor r9d,255
    jnz .Lsuffix_mismatch
    add rax,8
    sub r8,8
    jmp .Lsuffix_block
.Lsuffix_mismatch:
    bsr r9d,r9d
    add rax,7
    sub rax,r9
    vzeroupper
    ret
.Lsuffix_tail:
    test r8,r8
    jz .Lsuffix_end
    mov r9d,[rcx-4]
    cmp r9d,[rdx-4]
    jne .Lsuffix_end
    sub rcx,4
    sub rdx,4
    inc rax
    dec r8
    jmp .Lsuffix_tail
.Lsuffix_end:
    vzeroupper
    ret
#ifndef _WIN32
.size llmcpu_equal_suffix,.-llmcpu_equal_suffix
#endif

// Reverse search for a token ID. Return the position after the match or
// zero if absent. Never read before the start, even for very short prompts.
.p2align 5
.globl llmcpu_previous
#ifndef _WIN32
.type llmcpu_previous,@function
#endif
llmcpu_previous:
#ifndef _WIN32
    mov r8d,edx
    mov rdx,rsi
    mov rcx,rdi
#endif
    vmovd xmm0,r8d
    vpbroadcastd ymm0,xmm0
.Lsearch:
    cmp rdx,8
    jb .Lshort
    sub rdx,8
    vpcmpeqd ymm1,ymm0,[rcx+rdx*4]
    vmovmskps eax,ymm1
    test eax,eax
    jz .Lsearch
    bsr eax,eax
    lea rax,[rdx+rax+1]
    vzeroupper
    ret
.Lshort:
    mov rax,rdx
.Lone:
    test rax,rax
    jz .Lfound
    cmp [rcx+rax*4-4],r8d
    je .Lfound
    dec rax
    jmp .Lone
.Lfound:
    vzeroupper
    ret
#ifndef _WIN32
.size llmcpu_previous,.-llmcpu_previous
#endif
#endif

#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.p2align 5
.Lnibbles:
    .fill 32,1,15
.Lhigh4:
    .fill 32,1,240
.Lflip:
    .fill 32,1,128
.Lfive:
    .fill 32,1,16
.Lq5_panel:
    .fill 32,1,112
.Lsix_high:
    .fill 32,1,48
.Lsix:
    .fill 32,1,63
.Lhigh2:
    .fill 32,1,192
.Lhalves:
    .rept 2
        .byte 0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15
    .endr
.Ltranspose4:
    .rept 2
        .byte 0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15
    .endr
.Lbit_index:
    .irp i,0,1,2,3
        .fill 8,1,\i
    .endr
.Lbit_mask:
    .rept 4
        .byte 1,2,4,8,16,32,64,128
    .endr
.Lm3low:
    .long 0x07070707
.Lm2low:
    .long 0x03030303
.p2align 5
.Lmix_dup:
    .irp i,0,1,2,3,4,5,6,7
        .byte \i,255,\i,255
    .endr
.Lmix_nibble:
    .fill 8,4,0x00f0000f
.Lmix_spread:
    .rept 8
        .short 1040,65
    .endr
.Lmix_30:
    .fill 32,1,48
.Lrecord_s0:
    .byte 4,255,4,255,7,255,7,255,10,255,10,255,13,255,13,255
    .byte 0,255,0,255,3,255,3,255,6,255,6,255,9,255,9,255
.Lrecord_s1:
    .byte 6,255,6,255,9,255,9,255,12,255,12,255,15,255,15,255
    .byte 2,255,2,255,5,255,5,255,8,255,8,255,11,255,11,255
.Lrecord_min:
    .byte 4,5,5,6,7,8,8,9,10,11,11,12,13,14,14,15
    .byte 0,1,1,2,3,4,4,5,6,7,7,8,9,10,10,11
.Lrecord_shifts:
    .rept 8
        .short 1024,4096
    .endr
.Lrecord_six:
    .fill 16,2,63
.Lrecord_low:
    .fill 8,4,0x0000003f
.Lrecord_c:
    .fill 8,4,0x00000fc0
.Lrecord_d:
    .fill 8,4,0x0003f000
.Lrecord_drop:
    .rept 2
        .byte 0,1,2,4,5,6,8,9,10,12,13,14,255,255,255,255
    .endr
.Lscale_fields:
    .byte 4,5,6,7, 4,5,6,7, 8,9,10,11, 8,9,10,11
    .byte 0,1,2,3, 0,1,2,3, 4,5,6,7, 4,5,6,7
.Lscale_pairs:
    .fill 4,4,0x0f0e0d0c
    .fill 4,4,0x0b0a0908
.Lminimum_words:
    .byte 0,255,8,255,1,255,9,255,4,255,12,255,5,255,13,255
    .byte 2,255,10,255,3,255,11,255,6,255,14,255,7,255,15,255
.Ls108:
    .byte 0,255,0,255,1,255,1,255,4,255,4,255,5,255,5,255
    .byte 2,255,2,255,3,255,3,255,6,255,6,255,7,255,7,255
.Lscale_repeat:
    .rept 2
        .byte 0,0,1,1,4,4,5,5,2,2,3,3,6,6,7,7
    .endr
.Lscale_shift:
    .rept 4
        .long 0,2
    .endr
.Lscale_mask:
    .rept 4
        .long 0x3f3f3f3f,0x30303030
    .endr
.Lnibble_shift:
    .rept 2
        .long 32,0,32,4
    .endr
.Lgate_rational:
    .irp value,0x3e9058e0,0x3e7679b1,0x3abfbc9e,0x3aa18e00,0xb84d2b7d,0xb82089d8,0x3f588550,0x3f38db60,0x3eaf769c,0x3e95c65f
        .fill 8,4,\value
    .endr
.Lgate_exp:
    .irp value,0x41b8aa3b,0xbdb17218,0x2f82e308,0x3c088889,0x3d2aaaab,0x3e2aaaab,0x3f000000
        .fill 8,4,\value
    .endr
.Lgate_point9:
    .fill 8,4,0x3f666666
.Lgate_one:
    .fill 8,4,0x3f800000
.Lfit_starts:
    .float .25,.195,.157,-.20,-.16,.30,-.25,0
.Lfit_min:
    .float -4
.Lfit_max:
    .float 3
.Lfit_step:
    .float 16.
.Lfit_reciprocal:
    .float 0.0625
.Lfit_floor:
    .float 0.03125
.p2align 5
.Lgate_two:
    .fill 8,4,0x40000000
.Lgate_high:
    .long 0x3f800000,0x3f8b95c2,0x3f9837f0,0x3fa5fed7,0x3fb504f3,0x3fc5672a,0x3fd744fd,0x3feac0c7
.Lgate_low:
    .long 0x00000000,0xb260aba1,0x33231b71,0xb32c9d5e,0x32cfe77a,0x320aa837,0xb2d4a58a,0xb24116de
.Lgate_min:
    .fill 8,4,0xb9800000
.Lgate_span:
    .fill 8,4,0x879fffff
.Lgate_31:
    .fill 8,4,31
.Lgate_mul:
    .fill 8,4,0x9e3779b1
.Laffine_mask:
    .fill 8,4,0x03030303
.Laffine_offset:
    .fill 8,4,15
.Laffine_base:
    .fill 8,4,16
.Lmantissa_base:
    .fill 8,4,0x4b400000
.Lscreen_weave:
    .long 0,4,1,5,2,6,3,7
.Lscreen_first:
    .fill 8,4,0
.Lscreen_stride:
    .fill 8,4,8
.Lscreen_reject:
    .fill 8,4,0xff800000
.Lscale6:
    .irp i,0,4,8,12
        .rept 8
            .byte \i,\i+1
        .endr
        .rept 8
            .byte \i+2,\i+3
        .endr
    .endr
#ifndef _WIN32
.section .note.GNU-stack,"",@progbits
#endif
