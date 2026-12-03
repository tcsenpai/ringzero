// matmul.S: AArch64 NEON + dotprod (sdot) port of engine/matmul.asm, the decode hot path.
// Same numbers as the x86 kernels bit for bit (arm/README in docs/ARM_SPIKE.md): the integer block dots are exact,
// and the float sequence is the AVX2 one: per row 4 accumulators of 8 lanes (block b goes to accumulator b % 4,
// lane l holds bytes 4l..4l+3 of the block), one fused multiply-add per block with scale = fp32(w_scale) * x_scale,
// then (a0 + a1) + (a2 + a3) lane-wise and the vhaddps / vextractf128 reduction order.
// A 256-bit AVX2 accumulator is two 128-bit NEON registers here; the 32 NEON registers hold the accumulators of
// two rows at once, so each activation block is loaded once per row pair.
//
// void rz_quantize_q8_0(const float *x, uint64 K, int8 *xq, float *xs)            (quantize_x_q8_0_to)
// void rz_matmul_q8_0_range(const void *W, const int8 *xq, const float *xs, float *out,
//                           uint64 K, uint64 r0, uint64 r1)                         (matmul_q8_0_range)
//   W bit 0 set = Q4_0 split rows [K/2 nibble bytes][K/32 fp16], upstream nibble order (engine desc_tag_q4), else Q8_0 [K int8][K/32 fp16].
//   out[r] for r in [r0, r1). K must be a multiple of 128 (every K of the Qwen3.5 2B and 4B files is).
#include "asm.h"

    .text

// ---------------------------------------------------------------------------------------------------------------
FUNC rz_quantize_q8_0
    lsr     x1, x1, #5                  // blocks
    cbz     x1, 9f
    mov     w4, #0x0204
    movk    w4, #0x3c01, lsl #16        // 0.007874015748031496f = 1/127 (q8_inv_127)
    fmov    s30, w4
    mov     w4, #0x42fe0000         // 127.0f
    fmov    s31, w4
    movi    v29.16b, #0x81              // int8 -127 (q8_min_i8)
    movi    v28.4s, #0
1:  ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    fabs    v16.4s, v0.4s
    fabs    v17.4s, v1.4s
    fabs    v18.4s, v2.4s
    fabs    v19.4s, v3.4s
    fabs    v20.4s, v4.4s
    fabs    v21.4s, v5.4s
    fabs    v22.4s, v6.4s
    fabs    v23.4s, v7.4s
    fmax    v16.4s, v16.4s, v17.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmax    v20.4s, v20.4s, v21.4s
    fmax    v22.4s, v22.4s, v23.4s
    fmax    v16.4s, v16.4s, v18.4s
    fmax    v20.4s, v20.4s, v22.4s
    fmax    v16.4s, v16.4s, v20.4s
    fmaxv   s16, v16.4s                 // amax
    fmul    s17, s16, s30               // scale = amax * (1/127)
    str     s17, [x3], #4
    fdiv    s18, s31, s16               // 127 / amax
    fcmp    s16, #0.0
    fcsel   s18, s18, s28, gt           // 0 when amax <= 0 or NaN (x86 vucomiss / jbe)
    fmul    v0.4s, v0.4s, v18.s[0]
    fmul    v1.4s, v1.4s, v18.s[0]
    fmul    v2.4s, v2.4s, v18.s[0]
    fmul    v3.4s, v3.4s, v18.s[0]
    fmul    v4.4s, v4.4s, v18.s[0]
    fmul    v5.4s, v5.4s, v18.s[0]
    fmul    v6.4s, v6.4s, v18.s[0]
    fmul    v7.4s, v7.4s, v18.s[0]
    fcvtns  v0.4s, v0.4s                // round to nearest even (vcvtps2dq, MXCSR default)
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s
    sqxtn   v0.4h, v0.4s                // saturating packs (vpackssdw / vpacksswb)
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h
    sqxtn   v1.8b, v4.8h
    sqxtn2  v1.16b, v6.8h
    smax    v0.16b, v0.16b, v29.16b     // clamp >= -127
    smax    v1.16b, v1.16b, v29.16b
    st1     {v0.16b, v1.16b}, [x2], #32
    subs    x1, x1, #1
    b.ne    1b
9:  ret

// ---------------------------------------------------------------------------------------------------------------
// one block (32 elements) for rows A and B. In: v0/v1 activations, v2/v3 row A int8, v4/v5 row B int8,
// v10 / v11 = 4 block scales of rows A / B for the current 4-block chunk.
#ifdef RZ_NODOT
// cores without FEAT_DotProd (NVIDIA Carmel, Cortex-A53/A57/A72): the same int32 lanes from smull + saddlp + addp.
// Products fit int16 (|w| <= 128, |x| <= 127) and so do sums of two (<= 32512); integer sums are exact in any
// order, so every lane is the sdot lane and the float sequence after it is unchanged.
.macro SDOT_EMU d, w, x
    smull   \d\().8h, \w\().8b, \x\().8b
    smull2  v13.8h, \w\().16b, \x\().16b
    addp    \d\().8h, \d\().8h, v13.8h  // pairs: bytes 0-1, 2-3, .. 14-15
    saddlp  \d\().4s, \d\().8h          // lanes: bytes 0-3, 4-7, 8-11, 12-15
.endm
#endif
.macro DOT2 aLo, aHi, bLo, bHi, j
#ifdef RZ_NODOT
    SDOT_EMU v6, v2, v0
    SDOT_EMU v7, v3, v1
    SDOT_EMU v8, v4, v0
    SDOT_EMU v9, v5, v1
#else
    movi    v6.4s, #0
    movi    v7.4s, #0
    movi    v8.4s, #0
    movi    v9.4s, #0
    sdot    v6.4s, v2.16b, v0.16b       // lane l = sum of bytes 4l..4l+3 (= vpmaddubsw + vpmaddwd lanes)
    sdot    v7.4s, v3.16b, v1.16b
    sdot    v8.4s, v4.16b, v0.16b
    sdot    v9.4s, v5.16b, v1.16b
#endif
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    scvtf   v8.4s, v8.4s
    scvtf   v9.4s, v9.4s
    fmla    \aLo\().4s, v6.4s, v10.s[\j]
    fmla    \aHi\().4s, v7.4s, v10.s[\j]
    fmla    \bLo\().4s, v8.4s, v11.s[\j]
    fmla    \bHi\().4s, v9.4s, v11.s[\j]
.endm

.macro LOAD_Q8 hi
    ld1     {v0.16b, v1.16b}, [x14], #32
    ld1     {v2.16b, v3.16b}, [x16], #32
    ld1     {v4.16b, v5.16b}, [x17], #32
.endm

// Q4_0, upstream llm.asm order: a 32-byte group holds 2 blocks, low nibbles = the first (hi = 0), high nibbles = the
// second (hi = 1, which reloads the group from L1 and steps past it), stored q + 8 (v14 = 0x0f, v15 = 8)
.macro LOAD_Q4 hi
    ld1     {v0.16b, v1.16b}, [x14], #32
.if \hi
    ld1     {v2.16b, v3.16b}, [x16], #32
    ld1     {v4.16b, v5.16b}, [x17], #32
    ushr    v2.16b, v2.16b, #4
    ushr    v3.16b, v3.16b, #4
    ushr    v4.16b, v4.16b, #4
    ushr    v5.16b, v5.16b, #4
.else
    ld1     {v2.16b, v3.16b}, [x16]
    ld1     {v4.16b, v5.16b}, [x17]
    and     v2.16b, v2.16b, v14.16b
    and     v3.16b, v3.16b, v14.16b
    and     v4.16b, v4.16b, v14.16b
    and     v5.16b, v5.16b, v14.16b
.endif
    sub     v2.16b, v2.16b, v15.16b
    sub     v3.16b, v3.16b, v15.16b
    sub     v4.16b, v4.16b, v15.16b
    sub     v5.16b, v5.16b, v15.16b
.endm

// (a0 + a1) + (a2 + a3) per lane, then ((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7)) into s\lo
.macro REDUCE lo, hi, a1lo, a1hi, a2lo, a2hi, a3lo, a3hi
    fadd    v\lo\().4s, v\lo\().4s, \a1lo\().4s
    fadd    \a2lo\().4s, \a2lo\().4s, \a3lo\().4s
    fadd    v\lo\().4s, v\lo\().4s, \a2lo\().4s
    fadd    v\hi\().4s, v\hi\().4s, \a1hi\().4s
    fadd    \a2hi\().4s, \a2hi\().4s, \a3hi\().4s
    fadd    v\hi\().4s, v\hi\().4s, \a2hi\().4s
    faddp   v\lo\().4s, v\lo\().4s, v\lo\().4s
    faddp   v\hi\().4s, v\hi\().4s, v\hi\().4s
    faddp   s\lo, v\lo\().2s
    faddp   s\hi, v\hi\().2s
    fadd    s\lo, s\lo, s\hi
.endm

.macro NOP_SETUP
.endm
.macro Q4_CONST
    movi    v14.16b, #0x0f
    movi    v15.16b, #8
.endm

// row-pair loop. x7 = row stride, x12/x13 scale offset (bytes from row start), x10 = 4-block chunks per row
.macro ROWLOOP load, setup
    SAVE_D8_D15
    \setup
1:  add     x11, x8, x7                 // row B
    cmp     x9, #1
    csel    x11, x8, x11, eq            // last odd row: B = A, its result is not stored
    add     x12, x8, x15                // scales A
    add     x13, x11, x15               // scales B
    mov     x14, x1
    mov     x6, x2                      // x scales
    mov     x16, x8
    mov     x17, x11
    mov     x5, x10
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
2:  ld1     {v12.4s}, [x6], #16
    ldr     d10, [x12], #8
    ldr     d11, [x13], #8
    fcvtl   v10.4s, v10.4h              // exact fp16 -> fp32 (vcvtph2ps)
    fcvtl   v11.4s, v11.4h
    fmul    v10.4s, v10.4s, v12.4s      // w_scale * x_scale per block
    fmul    v11.4s, v11.4s, v12.4s
    prfm    pldl1strm, [x16, #512]
    prfm    pldl1strm, [x17, #512]
    \load   0
    DOT2    v16, v17, v24, v25, 0
    \load   1
    DOT2    v18, v19, v26, v27, 1
    \load   0
    DOT2    v20, v21, v28, v29, 2
    \load   1
    DOT2    v22, v23, v30, v31, 3
    subs    x5, x5, #1
    b.ne    2b
    REDUCE  16, 17, v18, v19, v20, v21, v22, v23
    str     s16, [x3], #4
    cmp     x9, #1
    b.eq    3f
    REDUCE  24, 25, v26, v27, v28, v29, v30, v31
    str     s24, [x3], #4
    add     x8, x11, x7
    subs    x9, x9, #2
    b.ne    1b
3:  RESTORE_D8_D15
    ret
.endm

FUNC rz_matmul_q8_0_range
    subs    x9, x6, x5                  // rows
    b.le    9f
    add     x3, x3, x5, lsl #2          // out + r0
    lsr     x10, x4, #7                 // chunks of 4 blocks
    tbnz    x0, #0, 5f
    add     x7, x4, x4, lsr #4          // Q8 stride = K + K/16
    mov     x15, x4                     // scales at row + K
    madd    x8, x5, x7, x0
    ROWLOOP LOAD_Q8, NOP_SETUP
5:  bic     x0, x0, #1
    lsr     x15, x4, #1                 // scales at row + K/2
    add     x7, x15, x4, lsr #4         // Q4 stride = K/2 + K/16
    madd    x8, x5, x7, x0
    ROWLOOP LOAD_Q4, Q4_CONST
9:  ret
