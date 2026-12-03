// ref.c: scalar C reference of the x86 engine's Q8_0 / Q4_0 kernels (engine/matmul.asm), operation for operation:
// quantize_x_q8_0_to and the FAST_Q8 v2 (fp16 scale) row kernel with its 4 accumulators x 8 lanes and reduction.
// Build with -ffp-contract=off: every fused multiply-add below is explicit (fmaf), everything else is rounded alone.
#include <math.h>
#include <string.h>
#include "rz.h"

float rz_f16(uint16_t h) {  // exact, as vcvtph2ps / fcvtl
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (!m) u = s;
        else { float f = ldexpf((float)m, -24); memcpy(&u, &f, 4); u |= s; }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

static int32_t cvtps2dq(float v) {  // MXCSR round to nearest even; NaN / out of range -> 0x80000000
    if (!(v >= -2147483648.0f && v < 2147483648.0f)) return INT32_MIN;
    return (int32_t)nearbyintf(v);
}

void ref_quantize_q8_0(const float *x, uint64_t K, int8_t *xq, float *xs) {
    const float inv127 = 0.007874015748031496f;
    for (uint64_t b = 0; b < K / 32; b++) {
        const float *p = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(p[i]); if (a > amax) amax = a; }
        xs[b] = amax * inv127;
        float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; i++) {
            int32_t q = cvtps2dq(p[i] * inv);
            if (q > 32767) q = 32767; if (q < -32768) q = -32768;   // vpackssdw
            if (q > 127) q = 127; if (q < -128) q = -128;           // vpacksswb
            if (q < -127) q = -127;                                 // vpmaxsb -127
            xq[b * 32 + i] = (int8_t)q;
        }
    }
}

void ref_matmul_q8_0_range(const void *W, const int8_t *xq, const float *xs, float *out, uint64_t K, uint64_t r0,
                           uint64_t r1) {
    int q4 = (uintptr_t)W & 1;
    const uint8_t *base = (const uint8_t *)((uintptr_t)W & ~(uintptr_t)1);
    uint64_t wbytes = q4 ? K / 2 : K, stride = wbytes + K / 16;
    for (uint64_t r = r0; r < r1; r++) {
        const uint8_t *row = base + r * stride;
        const uint16_t *sc = (const uint16_t *)(row + wbytes);
        float acc[4][8] = {{0}};
        for (uint64_t b = 0; b < K / 32; b++) {
            int8_t w[32];
            if (q4) for (int j = 0; j < 32; j++) {  // upstream llm.asm order: byte j of group b/2, block b odd = high nibble
                uint8_t v = row[b / 2 * 32 + j];
                w[j] = (int8_t)(((b & 1 ? v >> 4 : v) & 15) - 8);
            } else memcpy(w, row + b * 32, 32);
            float s = rz_f16(sc[b]) * xs[b];
            int a = (b * 32 < (K & ~(uint64_t)127)) ? (int)(b & 3) : 0;  // tail blocks go to accumulator 0
            for (int l = 0; l < 8; l++) {
                int32_t isum = 0;
                for (int j = 0; j < 4; j++) isum += (int32_t)w[4 * l + j] * xq[b * 32 + 4 * l + j];
                acc[a][l] = fmaf((float)isum, s, acc[a][l]);
            }
        }
        float t[8];
        for (int l = 0; l < 8; l++) t[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
        out[r] = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    }
}
