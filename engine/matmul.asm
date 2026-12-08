; VENDORED from llm.asm by Alexey Fateev (alesha-pro), https://github.com/alesha-pro/llm.asm (MIT); taken via our fork github.com/tcsenpai/llm.asm, branch qwen35-kernel, commit 1c73255 (adds Qwen3.5) (shared/matmul.asm).
; Do not edit here: change upstream and re-vendor. ringzero changes (M4.8 batched prefill), all marked "ringzero":
; quantize_x_q8_0_to (caller buffers), matmul_q8_0_batch_range, quantize_batch_q8_0 and the bmm_* job.
; ringzero (M7): Q4_0 weights (W4A8). A weight pointer with bit 0 set (transformer.asm desc_tag_q4) is a Q4_0 split-row
; tensor [K/2 nibble bytes][K/32 fp16 d], upstream llm.asm nibble order (32-byte group g: byte j = element 64g+j low,
; 64g+32+j high): matmul_q8_0_range jumps to matmul_q4_0_range, and the batch kernels unpack
; each Q4_0 row once into a per-thread Q8_0 row (q - 8 as int8, same fp16 scales) and run unchanged on it. The integer
; block dots and the float sequence are the Q8 kernel's, so a Q4_0 row gives bit for bit what the Q8 kernel gives on
; its int8 unpacking, in decode and in both batch kernels.
; ringzero (E9): ported upstream llm.asm #134 (one float step per Q8_0/Q4 block, "A5": every kernel here, see
; ROWDOT_A5), #137 (AVX-512 VNNI batched kernel, matmul_q8_0_batch_avx512, same bytes, chosen at run time) and
; #154 (its notes; the Q8B_MAX_N % 16 guard is not needed here: the kernel clamps token rows to bmm_b - 1).
; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;                        Batched prefill runs matmul_q8_0_batch_avx512 instead on
;                        CPUs with AVX-512 VNNI (bmm_vnni = 2, same bytes).
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384
%define Q4_ROWBUF (Q8_MAX_K + Q8_MAX_K / 16)  ; ringzero (M7)
%define Q4V_MAXB 4                          ; ringzero (M4.8a): batch rows at most for matmul_q4v_range

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
global quantize_x_q8_0_to                ; ringzero
global matmul_q8_0_batch_range           ; ringzero
global quantize_batch_q8_0               ; ringzero
global bmm_w
global bmm_out
global bmm_k
global bmm_b
global bmm_xq
global bmm_xs
global bmm_xstride
global bmm_ostride
global bmm_vnni
global bmm_caps
global bmm_xc
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global matmul_q4_0_range                 ; ringzero (M7)
global dot_f32_avx2
global saxpy_f32_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    lea     rdx, [rel q8_xq]
    lea     rcx, [rel q8_xs]
; ringzero (batched prefill): void quantize_x_q8_0_to(const float *x, uint64 K, int8 *xq /*32B aligned*/, float *xs)
; the same quantizer with caller buffers (one call per prompt token, identical bytes)
quantize_x_q8_0_to:
    mov     r9, rdx
    mov     r10, rcx
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32

    vpbroadcastd ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    vbroadcastss ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

; ----------------------------------------------------------------------------
; ringzero: one float step per block (upstream llm.asm #134, "A5"). Every Q8_0 / Q4_0 kernel below (1-token,
; batched AVX2, batched AVX-VNNI, Q4 multi-stream, AVX-512 VNNI) does this one sequence per row and token, so they
; all give the same bytes at any thread count and chunking:
;   T_b   = sum of the block's 32 products w * x, exact (integer)
;   s_b   = fl(ws_b * xs_b)
;   F[q] += float(T_b) * s_b   (fused), b = 4g + q, for whole 128-byte groups
;   t    += float(T_b) * s_b   (fused), the tail blocks in order
;   out   = ((F0 + F1) + (F2 + F3)) + t        (t = +0.0 without tail blocks: keep the add, it maps -0 to +0)
; F0..F3 live in the 4 lanes of xmm10, t in xmm11. Block index r9 (scales [r8 + r9*2] fp16 or [r8 + r9*4] fp32,
; activation scales [xs + r9*4]).
; ----------------------------------------------------------------------------
; one block's 8 int32 lanes (sum = T_b): |w| (u8) * (x * sign(w)) (x is never -128), pairs <= 2*127*127
%macro A5_BLK 2                         ; %1 = ymm acc number, %2 = byte offset
    vmovdqu    ymm9, [rax + %2]         ; w
    vpabsb     ymm8, ymm9               ; |w|
    vmovdqa    ymm%1, [r11 + %2]        ; x
    vpsignb    ymm%1, ymm%1, ymm9       ; x * sign(w)
    vpmaddubsw ymm%1, ymm8, ymm%1
    vpmaddwd   ymm%1, ymm%1, ymm15      ; 8 x int32
%endmacro

; the four blocks' lanes in ymm%1..ymm%4 -> xmm%1 = float([T0 T1 T2 T3]); clobbers ymm%2, ymm%3
%macro A5_T4R 4
    vphaddd ymm%1, ymm%1, ymm%2
    vphaddd ymm%3, ymm%3, ymm%4
    vphaddd ymm%1, ymm%1, ymm%3
    vextracti128 xmm%2, ymm%1, 1
    vpaddd  xmm%1, xmm%1, xmm%2
    vcvtdq2ps xmm%1, xmm%1
%endmacro
%define A5_T4 A5_T4R 0, 1, 2, 3

; F (xmm%2) += float T (xmm%4) * fl(ws * xs) of blocks r9 .. r9+3; %1 = 1 fp16 / 0 fp32 ws at r8, xs at %3. Clobbers xmm2.
%macro A5_F4 4
%if %1
    vcvtph2ps xmm2, qword [r8 + r9*2]
%else
    vmovups xmm2, [r8 + r9*4]
%endif
    vmulps  xmm2, xmm2, [%3 + r9*4]     ; ws * xs
    vfmadd231ps xmm%2, xmm%4, xmm2
%endmacro

; tail block r9: ymm0's 8 lanes -> T, t (xmm11) += float(T) * fl(ws * xs); %1 = 1 fp16. Clobbers xmm1, xmm2, ecx.
%macro A5_T1 1
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
%if %1
    movzx   ecx, word [r8 + r9*2]
    vmovd   xmm2, ecx
    vcvtph2ps xmm2, xmm2
%else
    vmovss  xmm2, [r8 + r9*4]
%endif
    vmulss  xmm2, xmm2, [rbp + r9*4]
    vfmadd231ss xmm11, xmm0, xmm2
%endmacro

; xmm0 = ((F0 + F1) + (F2 + F3)) + t
%macro A5_RED 0
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
%endmacro

; One Q8_0 row against one token: rax = row weights, r8 = row scales, r11 = xq, rbp = xs, r13 = K & ~127,
; r15 = K, ymm15 = 16x int16(1); xmm0 = result. Clobbers rbx, r9, ecx, ymm0..ymm3, ymm8..ymm11.
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams the row's scales and then the next row.
%macro ROWDOT_A5 1                      ; %1 = 1: fp16 scales, 0: fp32
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx                    ; byte offset
    xor     r9d, r9d                    ; block index
%%grp:
    cmp     rbx, r13
    jae     %%tail
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
    A5_BLK  0, rbx
    A5_BLK  1, rbx + 32
    A5_BLK  2, rbx + 64
    A5_BLK  3, rbx + 96
    A5_T4
    A5_F4   %1, 10, rbp, 0
    add     rbx, 128
    add     r9, 4
    jmp     %%grp
%%tail:
    cmp     rbx, r15
    jae     %%red
    A5_BLK  0, rbx
    A5_T1   %1
    add     rbx, 32
    inc     r9
    jmp     %%tail
%%red:
    A5_RED
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch, ROWDOT_A5 per row
; (one float step per block, upstream #134).
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    test    dil, 1                      ; ringzero (M7): Q4_0-tagged weight pointer
    jnz     matmul_q4_0_range
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)
    ROWDOT_A5 0
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)
    ROWDOT_A5 1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Macro (ringzero M7, A5 since #134): one 64-weight Q4_0 group (32 nibble bytes at rax + %1, upstream llm.asm order:
; low nibbles = weights +0..+31, high = +32..+63, minus 8; activations at r11 + %2) -> the two blocks' 8 int32 lanes in
; ymm%3 and ymm%4: x * (c - 8), exact (|x| u8 times the weight with x's sign, |c - 8| <= 8).
; Needs ymm13 = 32 x 0x0F, ymm14 = 32 x 8, ymm15 = 16 x int16(1). Clobbers ymm4..ymm9.
%macro Q4A5_GROUP 4
    vmovdqu    ymm6, [rax + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm13        ; low nibbles : weights +0 .. +31
    vpand      ymm7, ymm7, ymm13        ; high nibbles: weights +32 .. +63
    vpsubb     ymm6, ymm6, ymm14        ; -> signed [-8, 7]
    vpsubb     ymm7, ymm7, ymm14
    vmovdqa    ymm4, [r11 + %2]
    vmovdqa    ymm5, [r11 + %2 + 32]
    vpabsb     ymm8, ymm4
    vpabsb     ymm9, ymm5
    vpsignb    ymm6, ymm6, ymm4
    vpsignb    ymm7, ymm7, ymm5
    vpmaddubsw ymm%3, ymm8, ymm6
    vpmaddubsw ymm%4, ymm9, ymm7
    vpmaddwd   ymm%3, ymm%3, ymm15
    vpmaddwd   ymm%4, ymm%4, ymm15
%endmacro

; ----------------------------------------------------------------------------
; ringzero (M7): void matmul_q4_0_range(const void *W /*bit 0 set*/, const float *x, float *out, uint64 K, uint64 r0, uint64 r1)
; Q4_0 split rows, row_stride = K/2 + K/16, K % 128 == 0 (the exporter writes Q4_0 only for K % 512 == 0), fp16 d.
; Same activations (q8_xq / q8_xs) and the same A5 float sequence as .row_f16 of matmul_q8_0_range.
; ----------------------------------------------------------------------------
matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    and     rdi, -2                     ; drop the Q4_0 tag
    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm13, [rel q4_m0f]
    vpbroadcastb ymm14, [rel q4_b8]
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128 (== K)
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur = W + r0 * row_stride
    mov     rdi, r15
    shr     rdi, 1                      ; K/2: the scales follow the nibbles

align 16
.row:                                   ; A5 (upstream #134), as ROWDOT_A5 on the int8 unpacking
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rdi]            ; s_cur (fp16)
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t (stays +0: K % 128 == 0, no tail)
    xor     ebx, ebx                    ; xq offset: 0, 128, ...
    xor     r9d, r9d                    ; block index
    xor     r10d, r10d                  ; nibble offset: 0, 64, ...

align 16
.blk4:
    Q8_PREFETCH [r8 + r10]              ; one line per 4 blocks, ~one row ahead (as the Q8 kernel)
    Q4A5_GROUP r10, rbx, 0, 1
    Q4A5_GROUP r10 + 32, rbx + 64, 2, 3
    A5_T4
    A5_F4   1, 10, rbp, 0
    add     rbx, 128
    add     r10, 64
    add     r9, 4
    cmp     rbx, r13
    jb      .blk4

    A5_RED
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row
.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Macro (ringzero M7): unpack the Q4_0 row at rax into the Q8_0 row layout at %1 (K int8 = q - 8, then the K/32 fp16
; scales), so the Q8 batch kernels run on it unchanged. K % 512 == 0. Clobbers rbx, r9, rcx, ymm4..ymm9; r15 = K.
%macro Q4_UNPACK_ROW 1
    vpbroadcastb ymm8, [rel q4_m0f]
    vpbroadcastb ymm9, [rel q4_b8]
    xor     ebx, ebx                    ; nibble offset
    xor     r9d, r9d                    ; int8 offset
%%blk:
    vmovdqu    ymm4, [rax + rbx]
    vpsrlw     ymm5, ymm4, 4
    vpand      ymm4, ymm4, ymm8
    vpand      ymm5, ymm5, ymm8
    vpsubb     ymm4, ymm4, ymm9
    vpsubb     ymm5, ymm5, ymm9
    vmovdqa    [%1 + r9], ymm4
    vmovdqa    [%1 + r9 + 32], ymm5
    add     rbx, 32
    add     r9, 64
    cmp     r9, r15
    jb      %%blk
    mov     r9, r15
    shr     r9, 4                       ; K/16 scale bytes (rbx = K/2 = their offset in the Q4 row)
    xor     ecx, ecx
%%sc:
    vmovdqu    ymm4, [rax + rbx]
    vmovdqu    [%1 + r15], ymm4
    add     rbx, 32
    add     %1, 32
    add     ecx, 32
    cmp     rcx, r9
    jb      %%sc
    sub     %1, rcx                     ; back to the row start
%endmacro

; row stride of the batch job's W into r14 (Q8_0: K + K/16, Q4_0: K/2 + K/16), w_cur = W + r8 * stride into rax
%macro BMM_ROW0 0
    mov     r14, r15
    shr     r14, 4
    mov     rax, r15
    test    byte [rel bmm_w], 1
    jz      %%q8
    shr     rax, 1
%%q8:
    add     r14, rax
    mov     rax, r8
    imul    rax, r14
    mov     rcx, [rel bmm_w]
    and     rcx, -2
    add     rax, rcx
%endmacro

; ----------------------------------------------------------------------------
; ringzero (batched prefill): void matmul_q8_0_batch_range(uint64 r0, uint64 r1, uint64 tid)
; Rows [r0, r1) of W against bmm_b quantized activation rows (bmm_xq: stride K bytes, bmm_xs: stride
; K/8 bytes), out[b * bmm_ostride + r * 4]. FP16 scales only (prefill_init refuses v1 files).
; Each weight row is read from DRAM once and stays in L1 for the B tokens; per (row, token) the
; instruction sequence is exactly .row_f16 above (ROWDOT_A5), so every output is bit-identical to the
; per-token matmul_q8_0_range result. bmm_vnni picks the kernel: 0 this AVX2 one, 1 matmul_q8_0_batch_vnni
; (AVX-VNNI), 2 matmul_q8_0_batch_avx512 (AVX-512 VNNI, K % 128 == 0; AVX2 otherwise). All give the same bytes. ringzero (M7): a Q4_0 W (bit 0) is unpacked row by row into
; q4_rowbuf[tid] first (tid = SMP worker id, 0 on the BSP).
; ----------------------------------------------------------------------------
matmul_q8_0_batch_range:
    mov     eax, [rel bmm_vnni]
    test    eax, eax
    jz      .avx2
    cmp     eax, 2
    jne     matmul_q8_0_batch_vnni
    test    qword [rel bmm_k], 127      ; AVX-512 VNNI: whole 128-byte groups only, else AVX2 (x stays signed in mode 2)
    jz      matmul_q8_0_batch_avx512
.avx2:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    imul    rdx, rdx, Q4_ROWBUF
    lea     rcx, [rel q4_rowbuf]
    add     rdx, rcx
    push    rdx                         ; [rsp] = this thread's Q4 row buffer
    mov     r8, rdi                     ; r0
    sub     rsi, rdi                    ; rows_left
    jle     .exit
    vpbroadcastw ymm15, [rel q8_one16]
    mov     r15, [rel bmm_k]            ; K
    mov     r13, r15
    and     r13, -128                   ; K_128
    BMM_ROW0                            ; r14 = row_stride, rax = w_cur = W + r0 * row_stride
    mov     rdi, [rel bmm_out]
    lea     rdi, [rdi + r8*4]           ; &out[token 0][r0]

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    test    byte [rel bmm_w], 1
    jz      .row8
    mov     rdx, [rsp]
    Q4_UNPACK_ROW rdx
    mov     rax, rdx
.row8:
    lea     r8,  [rax + r15]            ; s_cur (fp16)
    mov     rdx, rdi
    mov     r11, [rel bmm_xq]
    mov     rbp, [rel bmm_xs]
    mov     r10, [rel bmm_b]
.tok:
    ROWDOT_A5 1
    vmovss  [rdx], xmm0
    add     rdx, [rel bmm_ostride]
    add     r11, r15                    ; next token's int8 row
    mov     rcx, r15
    shr     rcx, 3
    add     rbp, rcx                    ; next token's scales (K/32 * 4 B)
    dec     r10
    jnz     .tok

    add     rdi, 4
    mov     rax, r12
    dec     rsi
    jnz     .row
.exit:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ringzero (batched prefill): AVX-VNNI variant of matmul_q8_0_batch_range (bmm_vnni != 0, set by prefill_init
; from CPUID). Activations are stored as x + 128 (u8, quantize_batch_q8_0 flips the sign bit), and per
; weight row C = -128 * sum(w) over each 4-byte group is computed once into a stack buffer; then
; vpdpbusd(C, x + 128, w) = sum(x * w) per int32 lane, the exact integer the AVX2 path gets from
; vpabsb/vpsignb/vpmaddubsw/vpmaddwd (no int16 saturation is possible there: |pair| <= 2*127*127).
; The lanes are summed to the block's T_b and the float part is ROWDOT_A5's sequence, so the outputs
; stay bit-identical. 4 vector ALU ops per 32 MACs per token instead of 7.
; ----------------------------------------------------------------------------
; ----------------------------------------------------------------------------
; ringzero (M4.8a): Q4_0 W, AVX-VNNI, bmm_b <= Q4V_MAXB (the multi-stream decode passes). Called from
; matmul_q8_0_batch_vnni with its arguments (r0, r1, tid). The weights stay packed: each 32-byte group of nibbles
; is expanded to bytes q = 0..15 once per token pair, and vpdpbusd(-8 * sum(x), q, x) gives per int32 lane
; sum((q - 8) * x) over the same 4-byte groups, the exact integer of the AVX2 path (|q - 8| <= 8, no int16
; saturation there). x stays signed for these calls and quantize_batch_q8_0 writes -8 * sum(x) per group into
; q4v_xc. The lanes are summed to the block's T_b and the float part per token is the per-token Q4 kernel's A5
; sequence (upstream #134), so every output is bit-identical. No unpacked row and no -128 * sum(w)
; pass per row: those cost more than the dot products at 1-4 rows.
; ----------------------------------------------------------------------------
; Q4V_LANES nib, xoff, acc0, acc1, ntok, acc0 t1, acc1 t1: one 32-byte nibble group (2 blocks) at [rax + r13 + nib]
; -> int32 lanes per block of token 0 (ymm acc0, acc1) and token 1: vpdpbusd(-8 * sum(x), q, x) = sum((q - 8) * x)
%macro Q4V_LANES 7
    vmovdqu    ymm10, [rax + r13 + %1]
    vpsrlw     ymm11, ymm10, 4
    vpand      ymm10, ymm10, ymm14
    vpand      ymm11, ymm11, ymm14
    vmovdqa    ymm%3, [r12 + rbx + %2]
    {vex} vpdpbusd ymm%3, ymm10, [r11 + rbx + %2]
    vmovdqa    ymm%4, [r12 + rbx + %2 + 32]
    {vex} vpdpbusd ymm%4, ymm11, [r11 + rbx + %2 + 32]
%if %5 == 2
    vmovdqa    ymm%6, [rdx + rbx + %2]
    {vex} vpdpbusd ymm%6, ymm10, [rcx + rbx + %2]
    vmovdqa    ymm%7, [rdx + rbx + %2 + 32]
    {vex} vpdpbusd ymm%7, ymm11, [rcx + rbx + %2 + 32]
%endif
%endmacro

; Q4V_TOK ntok: one row against 1 or 2 tokens (x0 r11 / xs0 rbp / xc0 r12, x1 rcx / xs1 r10 / xc1 rdx), A5
; (upstream #134): F of token 0 in xmm8, of token 1 in xmm9 (t = +0: K % 128 == 0, no tail block)
%macro Q4V_TOK 1
    vxorps  xmm8, xmm8, xmm8
    vxorps  xmm9, xmm9, xmm9
    xor     ebx, ebx                    ; x offset: 0, 128, ...
    xor     r9d, r9d                    ; block index
    xor     r13d, r13d                  ; nibble offset: 0, 64, ...
%%blk4:
    Q8_PREFETCH [r8 + r13]
    Q4V_LANES 0, 0, 0, 1, %1, 4, 5
    Q4V_LANES 32, 64, 2, 3, %1, 6, 7
    vcvtph2ps  xmm12, qword [r8 + r9*2] ; ws of the 4 blocks
    A5_T4R  0, 1, 2, 3
    vmulps     xmm13, xmm12, [rbp + r9*4]
    vfmadd231ps xmm8, xmm0, xmm13
%if %1 == 2
    A5_T4R  4, 5, 6, 7
    vmulps     xmm13, xmm12, [r10 + r9*4]
    vfmadd231ps xmm9, xmm4, xmm13
%endif
    add     rbx, 128
    add     r13, 64
    add     r9, 4
    cmp     rbx, r15
    jb      %%blk4
%endmacro

; xmm%2 = ((F0 + F1) + (F2 + F3)) + 0 of the F in xmm%1 (A5_RED with t = +0 in xmm15)
%macro Q4V_RED 2
    vhaddps xmm%2, xmm%1, xmm%1
    vhaddps xmm%2, xmm%2, xmm%2
    vaddss  xmm%2, xmm%2, xmm15
%endmacro

matmul_q4v_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp] rows_left, [rsp + 8] token
    mov     r8, rdi                     ; r0
    sub     rsi, rdi
    jle     .exit
    mov     [rsp], rsi
    mov     r15, [rel bmm_k]
    BMM_ROW0                            ; r14 = row_stride (K/2 + K/16), rax = w_cur
    mov     rdi, [rel bmm_out]
    lea     rdi, [rdi + r8*4]           ; &out[token 0][r0]
    vpbroadcastb ymm14, [rel q4_m0f]
    vxorps  xmm15, xmm15, xmm15         ; t = +0
.row:
    mov     r8, r15
    shr     r8, 1
    add     r8, rax                     ; fp16 scales follow the K/2 nibble bytes
    mov     qword [rsp + 8], 0
.pair:
    mov     rsi, [rsp + 8]
    cmp     rsi, [rel bmm_b]
    jae     .row_done
    mov     r11, rsi
    imul    r11, r15
    lea     r12, [rel q4v_xc]
    add     r12, r11                    ; xc0 (stride K bytes)
    add     r11, [rel bmm_xq]           ; x0 (stride K bytes)
    mov     rbp, rsi
    imul    rbp, r15
    shr     rbp, 3
    add     rbp, [rel bmm_xs]           ; xs0 (stride K/8 bytes)
    lea     rcx, [r11 + r15]            ; x1
    lea     rdx, [r12 + r15]            ; xc1
    mov     r10, r15
    shr     r10, 3
    add     r10, rbp                    ; xs1
    imul    rsi, [rel bmm_ostride]      ; out offset of token t
    lea     rsi, [rdi + rsi]
    mov     r9, [rsp + 8]
    add     r9, 2
    cmp     r9, [rel bmm_b]
    ja      .one
    Q4V_TOK 2
    Q4V_RED 8, 0
    Q4V_RED 9, 4
    vmovss  [rsi], xmm0
    add     rsi, [rel bmm_ostride]
    vmovss  [rsi], xmm4
    add     qword [rsp + 8], 2
    jmp     .pair
.one:
    Q4V_TOK 1
    Q4V_RED 8, 0
    vmovss  [rsi], xmm0
    add     qword [rsp + 8], 1
    jmp     .pair
.row_done:
    add     rdi, 4
    add     rax, r14
    dec     qword [rsp]
    jnz     .row
.exit:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

matmul_q8_0_batch_vnni:
    test    byte [rel bmm_w], 1           ; ringzero (M4.8a): Q4_0 W at 1..Q4V_MAXB rows
    jz      .q8w
    cmp     qword [rel bmm_b], Q4V_MAXB
    jbe     matmul_q4v_range
.q8w:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r8, rdi                     ; r0
    sub     rsi, rdi                    ; rows_left
    jle     .exit_nf
    lea     r9, [rel q4_rowbuf]         ; ringzero (M7): this thread's Q4 row buffer
    imul    rdx, rdx, Q4_ROWBUF
    add     r9, rdx
    mov     r15, [rel bmm_k]            ; K
    mov     rcx, rsp
    sub     rsp, r15
    sub     rsp, 64
    and     rsp, -32
    mov     [rsp], rcx                  ; caller rsp; C buffer at rsp + 32 (K bytes)
    mov     [rsp + 8], r9               ; Q4 row buffer; [rsp + 16] = current (packed) row
    lea     r12, [rsp + 32]
    vpbroadcastb ymm14, [rel q8_b80]    ; 32 x 0x80 (u8 128)
    vpxor   ymm13, ymm13, ymm13
    mov     r13, r15
    and     r13, -128                   ; K_128
    BMM_ROW0                            ; r14 = row_stride, rax = w_cur
    mov     rdi, [rel bmm_out]
    lea     rdi, [rdi + r8*4]

align 16
.row:
    mov     [rsp + 16], rax
    test    byte [rel bmm_w], 1
    jz      .row8
    mov     rdx, [rsp + 8]
    Q4_UNPACK_ROW rdx
    mov     rax, rdx
.row8:
    lea     r8, [rax + r15]             ; s_cur (fp16)
    xor     ebx, ebx
.corr:                                  ; C[j] = -(128 * sum of each 4 weights), streams the row from DRAM once
    Q8_PREFETCH [r8 + rbx]
    vpxor   ymm6, ymm6, ymm6
    {vex} vpdpbusd ymm6, ymm14, [rax + rbx]
    vpsubd  ymm6, ymm13, ymm6
    vmovdqa [r12 + rbx], ymm6
    add     rbx, 32
    cmp     rbx, r15
    jb      .corr
    mov     rdx, rdi
    mov     r11, [rel bmm_xq]
    mov     rbp, [rel bmm_xs]
    mov     r10, [rel bmm_b]
.tok:                                   ; A5 (upstream #134): the lanes of vpdpbusd summed to T_b, then ROWDOT_A5's floats
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx
    xor     r9d, r9d                    ; block index
    test    r13, r13
    jz      .tail

align 16
.blk4:
    vmovdqa    ymm4, [r11 + rbx + 0]
    vmovdqa    ymm0, [r12 + rbx + 0]
    {vex} vpdpbusd ymm0, ymm4, [rax + rbx + 0]
    vmovdqa    ymm5, [r11 + rbx + 32]
    vmovdqa    ymm1, [r12 + rbx + 32]
    {vex} vpdpbusd ymm1, ymm5, [rax + rbx + 32]
    vmovdqa    ymm6, [r11 + rbx + 64]
    vmovdqa    ymm2, [r12 + rbx + 64]
    {vex} vpdpbusd ymm2, ymm6, [rax + rbx + 64]
    vmovdqa    ymm7, [r11 + rbx + 96]
    vmovdqa    ymm3, [r12 + rbx + 96]
    {vex} vpdpbusd ymm3, ymm7, [rax + rbx + 96]
    A5_T4
    A5_F4   1, 10, rbp, 0
    add     rbx, 128
    add     r9, 4
    cmp     rbx, r13
    jb      .blk4

.tail:
    cmp     rbx, r15
    jae     .red
    vmovdqa    ymm4, [r11 + rbx]
    vmovdqa    ymm0, [r12 + rbx]
    {vex} vpdpbusd ymm0, ymm4, [rax + rbx]
    A5_T1   1
    add     rbx, 32
    inc     r9
    jmp     .tail

.red:
    A5_RED
    vmovss  [rdx], xmm0
    add     rdx, [rel bmm_ostride]
    add     r11, r15
    mov     rcx, r15
    shr     rcx, 3
    add     rbp, rcx
    dec     r10
    jnz     .tok

    add     rdi, 4
    mov     rax, [rsp + 16]
    add     rax, r14
    dec     rsi
    jnz     .row
    mov     rsp, [rsp]
.exit_nf:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ringzero: AVX-512 VNNI batch kernel (bmm_vnni == 2, K % 128 == 0), upstream llm.asm #137 q8r_vnni_range adapted to
; ringzero's buffers (bmm_xq / bmm_xs / bmm_xc rows of K / K/8 / K/8 bytes, out stride bmm_ostride) and Q4_0 weights.
; 16 rows (one per dword lane) against 16 tokens at a time: per 32-byte block the rows' bytes are transposed once so
; that lane r holds row r's 4 bytes at k .. k+3, made unsigned (Q8_0: w + 128; Q4_0: nibble q, (q - 8) + 128 =
; q + 0x78, the same byte); per token the accumulator starts at the block's bmm_xc (-128 times the sum of its 32
; codes, quantize_batch_q8_0) and 8 vpdpbusd against the token's codes broadcast give T_b of all 16 rows, exact.
; Then F[b % 4] += float(T_b) * fl(ws_b * xs_b) (fused) per row and token, and out = ((F0 + F1) + (F2 + F3)) + 0:
; ROWDOT_A5's sequence, so the same bytes as every other kernel here. A partial row block repeats its last row
; (masked store), a partial token block its last token (upstream #154 guards Q8B_MAX_N % 16 instead; ringzero's
; token rows are clamped, so any bmm_b <= prefill_init's max_b is safe and nothing past token n is read or written).
; In: rdi = r0, rsi = r1, rdx = tid (unused: Q4_0 nibbles are expanded in registers, no row buffer).
; ----------------------------------------------------------------------------
%define BZ_F      0                     ; F[q][t]: + (16 q + t) * 64
%define BZ_WS     4096                  ; 4 x 64: ws of the group's blocks
%define BZ_OFF    4352                  ; 16 x 8: row i's offset, min(i, rows - 1) * stride
%define BZ_XQP    4480                  ; 16 x 8: token t's xq row (token min(t0 + t, n - 1))
%define BZ_XSP    4608                  ; 16 x 8: its xs row
%define BZ_W      4736
%define BZ_STRIDE 4744
%define BZ_R1     4752
%define BZ_ROW    4760
%define BZ_T0     4768
%define BZ_GN     4776                  ; groups left
%define BZ_SCOFF  4784                  ; scales in a row: K (Q8_0) or K/2 (Q4_0)
%define BZ_GSTEP  4792                  ; weight bytes per 128-code group: 128 or 64
%define BZ_SP     4800
%define BZ_FRAME  (4808 + 64)

; BZ_BLK q, q4: block q of the group (row codes at r13 + off; Q4_0: nibbles of block pair q >> 1) against 16 tokens
; (xq at [XQP[t] + rsi], xs at [XSP[t] + r14], xc at [XSP[t] + r15]). Clobbers zmm0..zmm23, zmm28..zmm30, r8, r9, rdi, rbp.
%macro BZ_BLK 2
%if %2
%assign bz_src 32 * (%1 >> 1)
%else
%assign bz_src 32 * %1
%endif
%assign qr_i 0
%rep 8
    mov         r8, [rsp + BZ_OFF + 8 * qr_i]
    mov         r9, [rsp + BZ_OFF + 8 * qr_i + 64]
    vmovdqu     ymm%[qr_i], [r13 + r8 + bz_src]
    vinserti64x4 zmm%[qr_i], zmm%[qr_i], [r13 + r9 + bz_src], 1
%if %2
%if %1 & 1
    vpsrlw      zmm%[qr_i], zmm%[qr_i], 4   ; high nibbles: the odd block
%endif
    vpandd      zmm%[qr_i], zmm%[qr_i], zmm31
%endif
%assign qr_i qr_i + 1
%endrep
%assign qr_i 0
%rep 4
%assign qr_a 2 * qr_i
%assign qr_b 2 * qr_i + 1
%assign qr_c 8 + 2 * qr_i
%assign qr_d 9 + 2 * qr_i
    vpunpckldq  zmm%[qr_c], zmm%[qr_a], zmm%[qr_b]
    vpunpckhdq  zmm%[qr_d], zmm%[qr_a], zmm%[qr_b]
%assign qr_i qr_i + 1
%endrep
    vpunpcklqdq zmm0, zmm8, zmm10
    vpunpckhqdq zmm1, zmm8, zmm10
    vpunpcklqdq zmm2, zmm9, zmm11
    vpunpckhqdq zmm3, zmm9, zmm11
    vpunpcklqdq zmm4, zmm12, zmm14
    vpunpckhqdq zmm5, zmm12, zmm14
    vpunpcklqdq zmm6, zmm13, zmm15
    vpunpckhqdq zmm7, zmm13, zmm15
%assign qr_i 0
%rep 4
%assign qr_b 4 + qr_i
%assign qr_c 16 + qr_i
%assign qr_d 20 + qr_i
    vmovdqa64   zmm%[qr_c], zmm%[qr_i]
    vpermt2q    zmm%[qr_c], zmm25, zmm%[qr_b]
    vpermt2q    zmm%[qr_i], zmm26, zmm%[qr_b]
    vpaddb      zmm%[qr_c], zmm%[qr_c], zmm24  ; unsigned weight byte (+ 0x80 or + 0x78, mod 256)
    vpaddb      zmm%[qr_d], zmm%[qr_i], zmm24
%assign qr_i qr_i + 1
%endrep
%assign qr_t 0
%rep 16
    mov         rdi, [rsp + BZ_XQP + 8 * qr_t]
    mov         rbp, [rsp + BZ_XSP + 8 * qr_t]
    vpbroadcastd zmm%[qr_t], [rbp + r15 + 4 * %1]  ; xc
%assign qr_j 0
%rep 8
%assign qr_w 16 + qr_j
    vpdpbusd    zmm%[qr_t], zmm%[qr_w], [rdi + rsi + 32 * %1 + 4 * qr_j]{1to16}
%assign qr_j qr_j + 1
%endrep
%assign qr_t qr_t + 1
%endrep
    vmovaps     zmm30, [rsp + BZ_WS + 64 * %1]
%assign qr_t 0
%rep 16
    vcvtdq2ps   zmm%[qr_t], zmm%[qr_t]
    mov         rbp, [rsp + BZ_XSP + 8 * qr_t]
    vmulps      zmm28, zmm30, [rbp + r14 + 4 * %1]{1to16}   ; ws * xs
    vmovaps     zmm29, [rsp + BZ_F + (16 * %1 + qr_t) * 64]
    vfmadd231ps zmm29, zmm%[qr_t], zmm28
    vmovaps     [rsp + BZ_F + (16 * %1 + qr_t) * 64], zmm29
%assign qr_t qr_t + 1
%endrep
%endmacro

matmul_q8_0_batch_avx512:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, BZ_FRAME
    and     rsp, -64
    mov     [rsp + BZ_SP], rax
    mov     [rsp + BZ_ROW], rdi
    mov     [rsp + BZ_R1], rsi
    mov     rcx, [rel bmm_k]
    mov     rax, rcx
    shr     rax, 4                      ; K/16 fp16 scale bytes
    mov     rdx, rcx                    ; Q8_0: scales at K
    mov     r8d, 128
    vpbroadcastb zmm24, [rel q8_b80]
    test    byte [rel bmm_w], 1
    jz      .q8
    shr     rdx, 1                      ; Q4_0: scales at K/2
    mov     r8d, 64
    vpbroadcastb zmm24, [rel bz_x78]
.q8:
    add     rax, rdx                    ; row stride: K + K/16 or K/2 + K/16
    mov     [rsp + BZ_STRIDE], rax
    mov     [rsp + BZ_SCOFF], rdx
    mov     [rsp + BZ_GSTEP], r8
    mov     rdx, [rel bmm_w]
    and     rdx, -2                     ; drop the Q4_0 tag
    mov     [rsp + BZ_W], rdx
    vmovdqu64   zmm25, [rel q8r_plo]
    vmovdqu64   zmm26, [rel q8r_phi]
    vpbroadcastd zmm27, eax
    vpmulld     zmm27, zmm27, [rel q8r_iota]   ; gather index of row r: r * stride
    vpbroadcastb zmm31, [rel q4_m0f]

.block:
    mov     rax, [rsp + BZ_ROW]
    mov     rcx, [rsp + BZ_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 16
    jbe     .rows
    mov     ecx, 16
.rows:
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k1, edx                     ; the block's rows
    mov     r8, [rsp + BZ_STRIDE]
    xor     edx, edx
    xor     r9d, r9d
.off:
    mov     [rsp + BZ_OFF + 8 * r9], rdx
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 16
    jb      .off
    imul    rax, r8
    add     rax, [rsp + BZ_W]
    mov     rbx, rax                    ; the block's first row
    mov     qword [rsp + BZ_T0], 0

.pass:
    mov     rax, [rsp + BZ_T0]
    cmp     rax, [rel bmm_b]
    jae     .block_next
    mov     r10, [rel bmm_b]
    dec     r10                         ; last token
    mov     r11, [rel bmm_k]
    xor     ecx, ecx
.tt:
    lea     rdx, [rax + rcx]
    cmp     rdx, r10
    cmova   rdx, r10
    mov     r8, rdx
    imul    r8, r11
    add     r8, [rel bmm_xq]
    mov     [rsp + BZ_XQP + 8 * rcx], r8
    mov     r8, r11
    shr     r8, 3
    imul    r8, rdx
    add     r8, [rel bmm_xs]
    mov     [rsp + BZ_XSP + 8 * rcx], r8
    inc     ecx
    cmp     ecx, 16
    jb      .tt
    vpxord  zmm0, zmm0, zmm0
%assign qr_t 0
%rep 64
    vmovaps [rsp + BZ_F + 64 * qr_t], zmm0
%assign qr_t qr_t + 1
%endrep
    mov     r13, rbx                    ; weights of group 0
    mov     r12, rbx
    add     r12, [rsp + BZ_SCOFF]       ; the rows' scales
    mov     rcx, r11
    shr     rcx, 7
    mov     [rsp + BZ_GN], rcx
    xor     esi, esi                    ; code offset of the group in a token row
    xor     r14d, r14d                  ; its xs offset
    mov     r15, [rel bmm_xc]
    sub     r15, [rel bmm_xs]           ; its xc offset from a token's xs row

.group:
    ; fp16 ws of the group's 4 blocks for the 16 rows
    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    kmovw       k2, k1
    vpgatherdd  zmm0{k2}, [r12 + zmm27]         ; blocks 0, 1
    kmovw       k2, k1
    vpgatherdd  zmm1{k2}, [r12 + zmm27 + 4]     ; 2, 3
    vpmovdw     ymm2, zmm0
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + BZ_WS], zmm2
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm2, zmm0
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + BZ_WS + 64], zmm2
    vpmovdw     ymm2, zmm1
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + BZ_WS + 128], zmm2
    vpsrld      zmm1, zmm1, 16
    vpmovdw     ymm2, zmm1
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + BZ_WS + 192], zmm2
    add     r12, 8
    test    byte [rel bmm_w], 1
    jnz     .g4
    BZ_BLK  0, 0
    BZ_BLK  1, 0
    BZ_BLK  2, 0
    BZ_BLK  3, 0
    jmp     .gnext
.g4:
    BZ_BLK  0, 1
    BZ_BLK  1, 1
    BZ_BLK  2, 1
    BZ_BLK  3, 1
.gnext:
    add     r13, [rsp + BZ_GSTEP]
    add     rsi, 128
    add     r14, 16
    add     r15, 16
    dec     qword [rsp + BZ_GN]
    jnz     .group

    ; out = ((F0 + F1) + (F2 + F3)) + 0 for tokens t0 .. min(t0 + 16, n) - 1
    mov     rcx, [rel bmm_b]
    mov     rax, [rsp + BZ_T0]
    sub     rcx, rax
    cmp     rcx, 16
    jbe     .ntok
    mov     ecx, 16
.ntok:
    imul    rax, [rel bmm_ostride]
    add     rax, [rel bmm_out]
    mov     rdx, [rsp + BZ_ROW]
    lea     rax, [rax + rdx * 4]
    lea     rdx, [rsp + BZ_F]
    vpxord  zmm3, zmm3, zmm3
.st_tok:
    vmovaps     zmm0, [rdx]
    vaddps      zmm0, zmm0, [rdx + 1024]
    vmovaps     zmm1, [rdx + 2048]
    vaddps      zmm1, zmm1, [rdx + 3072]
    vaddps      zmm0, zmm0, zmm1
    vaddps      zmm0, zmm0, zmm3
    vmovups     [rax]{k1}, zmm0
    add     rax, [rel bmm_ostride]
    add     rdx, 64
    dec     ecx
    jnz     .st_tok
    add     qword [rsp + BZ_T0], 16
    jmp     .pass
.block_next:
    add     qword [rsp + BZ_ROW], 16
    jmp     .block
.done:
    vzeroupper
    mov     rsp, [rsp + BZ_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ringzero (batched prefill): void quantize_batch_q8_0(const float *x /*rdi*/)
; quantize bmm_b rows of K floats (row b at x + b * bmm_xstride) into bmm_xq / bmm_xs
quantize_batch_q8_0:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, [rel bmm_xq]
    mov     r13, [rel bmm_xs]
    mov     r14, [rel bmm_b]
    mov     r15, [rel bmm_k]
.lp:
    mov     rdi, rbx
    mov     rsi, r15
    mov     rdx, r12
    mov     rcx, r13
    call    quantize_x_q8_0_to
    mov     eax, [rel bmm_vnni]
    test    eax, eax
    je      .no_flip
    cmp     eax, 2
    je      .xc512
    test    byte [rel bmm_w], 1         ; ringzero (M4.8a): matmul_q4v_range keeps x signed and reads
    jz      .flip0                      ; -8 * sum(x) per 4-byte group from q4v_xc (row b at b * K)
    cmp     qword [rel bmm_b], Q4V_MAXB
    ja      .flip0
    mov     rax, r12
    sub     rax, [rel bmm_xq]
    lea     rcx, [rel q4v_xc]
    add     rcx, rax
    vpbroadcastb ymm0, [rel q4v_one]
    vpxor   ymm2, ymm2, ymm2
    xor     eax, eax
.xc:
    vpxor   ymm1, ymm1, ymm1
    {vex} vpdpbusd ymm1, ymm0, [r12 + rax] ; sum of the 4 signed x of each group (1 * x)
    vpslld  ymm1, ymm1, 3
    vpsubd  ymm1, ymm2, ymm1
    vmovdqa [rcx + rax], ymm1
    add     rax, 32
    cmp     rax, r15
    jb      .xc
    jmp     .no_flip
.flip0:
    vpbroadcastb ymm0, [rel q8_b80]     ; VNNI kernel: store x + 128 (u8)
    xor     eax, eax
.flip:
    vpxor   ymm1, ymm0, [r12 + rax]
    vmovdqa [r12 + rax], ymm1
    add     rax, 32
    cmp     rax, r15
    jb      .flip
    jmp     .no_flip
.xc512:                                 ; AVX-512 VNNI (matmul_q8_0_batch_avx512): x stays signed, xc[blk] = -128 * sum of
    mov     rax, r13                    ; its 32 codes into bmm_xc (row b at the offset of its bmm_xs row)
    sub     rax, [rel bmm_xs]
    add     rax, [rel bmm_xc]
    vpbroadcastb ymm0, [rel q4v_one]
    vpbroadcastw ymm2, [rel q8_one16]
    vpxor   xmm4, xmm4, xmm4
    xor     ecx, ecx                    ; block
    xor     edx, edx                    ; code offset
.xcb:
    vpmaddubsw ymm1, ymm0, [r12 + rdx]  ; 1 (u8) * x (s8), pairs
    vpmaddwd ymm1, ymm1, ymm2
    vextracti128 xmm3, ymm1, 1
    vpaddd  xmm1, xmm1, xmm3
    vphaddd xmm1, xmm1, xmm1
    vphaddd xmm1, xmm1, xmm1
    vpslld  xmm1, xmm1, 7
    vpsubd  xmm1, xmm4, xmm1
    vmovd   [rax + rcx*4], xmm1
    inc     rcx
    add     rdx, 32
    cmp     rdx, r15
    jb      .xcb
.no_flip:
    add     rbx, [rel bmm_xstride]
    add     r12, r15
    mov     rax, r15
    shr     rax, 3
    add     r13, rax
    dec     r14
    jnz     .lp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul.
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm12, qword [rcx + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm13, qword [rcx + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm14, qword [rcx + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vpmovsxbd ymm15, qword [rcx + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s01_ok:
    vfmadd231ps ymm0, ymm8,  ymm9
    vfmadd231ps ymm1, ymm12, ymm13

    ; --- Interleaved Rows 2 & 3 ---
    vpmovsxbd ymm8,  qword [rdx + r13]
    vpmovsxbd ymm12, qword [rsi + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rdx + r13 + 8]
    vpmovsxbd ymm13, qword [rsi + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rdx + r13 + 16]
    vpmovsxbd ymm14, qword [rsi + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rdx + r13 + 24]
    vpmovsxbd ymm15, qword [rsi + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s23_ok:
    vfmadd231ps ymm2, ymm8,  ymm9
    vfmadd231ps ymm3, ymm12, ymm13

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    vfmadd231ps ymm8, ymm9,  [r11 + r12 + 32]
    vfmadd231ps ymm8, ymm10, [r11 + r12 + 64]
    vfmadd231ps ymm8, ymm11, [r11 + r12 + 96]
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
.s1_ok:
    vfmadd231ps ymm0, ymm8, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    vfmadd231ps ymm0, ymm4, [rsi + rax]
    vfmadd231ps ymm1, ymm5, [rsi + rax + 32]
    vfmadd231ps ymm2, ymm6, [rsi + rax + 64]
    vfmadd231ps ymm3, ymm7, [rsi + rax + 96]
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    vbroadcastss ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    vfmadd231ps ymm1, ymm0, [rsi + rax]
    vfmadd231ps ymm2, ymm0, [rsi + rax + 32]
    vfmadd231ps ymm3, ymm0, [rsi + rax + 64]
    vfmadd231ps ymm4, ymm0, [rsi + rax + 96]
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

%if FAST_Q8
section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:     dw 1
q8_min_i8:    db -127
q8_b80:       db 0x80                   ; ringzero
q4_m0f:       db 0x0F                   ; ringzero (M7)
q4_b8:        db 8                      ; ringzero (M7)
q4v_one:      db 1                      ; ringzero (M4.8a)
bz_x78:       db 0x78                   ; ringzero: Q4_0 nibble q -> (q - 8) + 128 (matmul_q8_0_batch_avx512)
align 64
q8r_iota:     dd 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15   ; upstream #137
q8r_plo:      dq 0, 1, 8, 9, 4, 5, 12, 13      ; matmul_q8_0_batch_avx512 transpose:
q8r_phi:      dq 2, 3, 10, 11, 6, 7, 14, 15    ; chunks of two registers
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
; ringzero: batched matmul job (written by the BSP before dispatch, read by every worker)
alignb 64
bmm_w:        resq 1
bmm_out:      resq 1
bmm_k:        resq 1
bmm_b:        resq 1
bmm_xq:       resq 1                    ; B x K int8 (prefill_init buffer, 64B aligned)
bmm_xs:       resq 1                    ; B x K/32 f32
bmm_xstride:  resq 1                    ; input row stride (bytes) for quantize_batch_q8_0
bmm_ostride:  resq 1                    ; output row stride (bytes)
bmm_xc:       resq 1                    ; B x K/32 int32: -128 * block code sums (bmm_vnni 2; prefill_init buffer)
bmm_vnni:     resd 1                    ; 0 AVX2, 1 AVX-VNNI, 2 AVX-512 VNNI batch kernel (prefill_init picks the best)
bmm_caps:     resd 1                    ; what the CPU allows: bit 0 AVX-VNNI, bit 1 AVX-512 VNNI (prefill_init)
; ringzero (M7): one Q8_0-layout row per SMP worker for the batch kernels' Q4_0 unpack (K + K/16 bytes, K <= Q8_MAX_K)
alignb 64
q4_rowbuf:    resb 64 * Q4_ROWBUF
alignb 64
q4v_xc:       resb Q4V_MAXB * Q8_MAX_K  ; ringzero (M4.8a): -8 * sum(x) per 4-byte group, int32, row b at b * K
%endif
