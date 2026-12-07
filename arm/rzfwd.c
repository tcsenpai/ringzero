// rzfwd.c: Qwen3.5 forward pass on AArch64 from an unchanged .asmbin (v3 Q8_0 or v4 with Q4_0 slots), T79 spike.
// Follows engine/transformer.asm (docs/qwen35-2b/FORMAT_V3.md layout, the mirror's op order): token embedding
// row dequant, per layer RMSNorm -> full attention (QK norm, partial RoPE, FP16 KV cache, sigmoid output gate) or
// Gated DeltaNet (conv4 + SiLU, l2norm, decay / beta, recurrent state, gated RMSNorm), residual, RMSNorm, SwiGLU MLP;
// final norm and the tied (or untied, header 112) lm_head. Every projection goes through arm/matmul.S (bit exact against the
// x86 kernel); the vector kernels of arm/math.S do the norms, SiLU and the attention dots.
// Usage: rzfwd MODEL.asmbin IDS.bin [-t THREADS (default: online CPUs - 1)] [-n MAXTOK] [-o OUT.logits] [-g NGEN]
//   IDS.bin = u32 token ids (arm/ref/x86_logits writes them with the engine's tokenizer).
//   -o: the logits of every prompt position (f32 x vocab each, same layout as x86_logits). -g: greedy decode after the
//   prompt, prints the ids, the text and tok/s.
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "rz.h"

#define RD32(o) (*(const uint32_t *)(F + (o)))
#define RD64(o) (*(const uint64_t *)(F + (o)))
#define RDF(o) (*(const float *)(F + (o)))

static const uint8_t *F;
static uint32_t dim, ffn, L, nh, nkv, hd, vocab, rot, lk, lv, ld, ck, amax_lim, ver, xquant;
static float eps, theta;
static uint64_t layer_tab, off_emb, off_fn, off_lmh;
static int maxseq = 4096;

// state
static float *x, *xn, *buf, *buf2, *logits, *att, *rope_c, *rope_s;
static int8_t *xq, *xq2;
static float *xs, *xs2;
static uint16_t **kc, **vc;       // per full layer [maxseq][nkv*hd] fp16
static float **dn_S, **dn_conv;   // per DeltaNet layer: state [lv][ld][ld], conv window [ck-1][ch]

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static const void *slot(uint32_t l, int i) {  // descriptor slot pointer, bit 0 set for a Q4_0 tensor (desc_tag_q4)
    uint64_t e = layer_tab + (uint64_t)l * 136, off = RD64(e + 8 + 8 * i);
    if (!off) return 0;
    uintptr_t p = (uintptr_t)(F + off);
    if (xquant && ((RD32(e + 4) >> (2 * i)) & 3) == 1) p |= 1;  // HDR3_F2_EXT_QUANT: slot type 1 = Q4_0
    return (const void *)p;
}
static const float *fslot(uint32_t l, int i) { return (const float *)slot(l, i); }

// ---- matmul on the pool ----
struct mm { const void *W; const int8_t *xq; const float *xs; float *out; uint64_t K, M; };
static void mm_job(int tid, int n, void *a) {
    struct mm *j = a;
    uint64_t r0 = (j->M * tid / n) & ~1ull, r1 = tid == n - 1 ? j->M : (j->M * (tid + 1) / n) & ~1ull;
    rz_matmul_q8_0_range(j->W, j->xq, j->xs, j->out, j->K, r0, r1);
}
static void matmul(const void *W, const int8_t *q, const float *s, float *out, uint64_t K, uint64_t M) {
    struct mm j = {W, q, s, out, K, M};
    rz_pool_run(mm_job, &j);
}

// ---- small helpers (arm/math.S does the vector work) ----
static float fast_expf(float v) { return rz_expf(v); }
static float sigmoidf(float g, float d) {  // sigmoid_mul_avx2 / silu_mul_avx2 branchless form: (d * num) / (1 + e)
    float e = fast_expf(-fabsf(g)), num = g < 0 ? e : 1.0f;
    return (d * num) / (e + 1.0f);
}

// ---- full attention ----
struct aj { uint32_t l, pos; const float *q; float *out; };
static void attn_job(int tid, int n, void *a) {
    struct aj *j = a; uint32_t rep = nh / nkv, T = j->pos + 1;
    float *sc = malloc(T * 4);
    for (uint32_t h = tid; h < nh; h += n) {
        const float *q = j->q + h * hd; uint32_t kh = h / rep;
        float scale = 1.0f / sqrtf((float)hd), mx = -INFINITY;
        for (uint32_t t = 0; t < T; t++) {
            sc[t] = rz_dot_f16(q, kc[j->l] + (uint64_t)t * nkv * hd + kh * hd, hd) * scale;
            if (sc[t] > mx) mx = sc[t];
        }
        float lane[8] = {0}, tot;  // softmax_avx2: 8 lane sums over the 8-wide body, lo + hi, 2 x hadd, scalar tail
        uint32_t t8 = T & ~7u;
        for (uint32_t t = 0; t < T; t++) { sc[t] = fast_expf(sc[t] - mx); if (t < t8) lane[t & 7] += sc[t]; }
        float s4[4]; for (int i = 0; i < 4; i++) s4[i] = lane[i] + lane[i + 4];
        tot = (s4[0] + s4[1]) + (s4[2] + s4[3]);
        for (uint32_t t = t8; t < T; t++) tot += sc[t];
        float inv = 1.0f / tot, *o = j->out + h * hd;
        memset(o, 0, hd * 4);
        for (uint32_t t = 0; t < T; t++) rz_saxpy_f16(o, vc[j->l] + (uint64_t)t * nkv * hd + kh * hd, hd, sc[t] * inv);
    }
    free(sc);
}

static void full_attn(uint32_t l, uint32_t fi, uint32_t pos) {
    uint32_t qd = nh * hd, kvd = nkv * hd;
    matmul(slot(l, 2), xq, xs, buf, dim, 2 * qd + 2 * kvd);  // [q | k | v | gate]
    float *q = buf, *k = buf + qd, *v = k + kvd, *gate = v + kvd;
    for (uint32_t h = 0; h < nh; h++) rz_rmsnorm(q + h * hd, q + h * hd, fslot(l, 6), hd, eps);
    for (uint32_t h = 0; h < nkv; h++) rz_rmsnorm(k + h * hd, k + h * hd, fslot(l, 7), hd, eps);
    uint32_t half = rot / 2;
    for (uint32_t h = 0; h < nh + nkv; h++) {
        float *p = h < nh ? q + h * hd : k + (h - nh) * hd;
        for (uint32_t i = 0; i < half; i++) {
            float x1 = p[i], x2 = p[i + half], c = rope_c[i], s = rope_s[i];
            p[i] = fmaf(-x2, s, x1 * c);
            p[i + half] = fmaf(x1, s, x2 * c);
        }
    }
    rz_f32_to_f16(kc[fi] + (uint64_t)pos * kvd, k, kvd);
    rz_f32_to_f16(vc[fi] + (uint64_t)pos * kvd, v, kvd);
    struct aj j = {fi, pos, q, att};
    rz_pool_run(attn_job, &j);
    for (uint32_t i = 0; i < qd; i++) att[i] = sigmoidf(gate[i], att[i]);
    rz_quantize_q8_0(att, qd, xq2, xs2);
    matmul(slot(l, 3), xq2, xs2, buf2, qd, dim);
    for (uint32_t i = 0; i < dim; i++) x[i] += buf2[i];
}

// ---- Gated DeltaNet ----
struct dj { uint32_t di; const float *q, *k, *v, *dec, *beta; float *o; };
static void dn_job(int tid, int n, void *a) {
    struct dj *j = a; uint32_t r = lv / lk;
    for (uint32_t h = tid; h < lv; h += n)
        rz_deltanet_head(dn_S[j->di] + (uint64_t)h * ld * ld, j->q + (h / r) * ld, j->k + (h / r) * ld, j->v + h * ld,
                         j->dec[h], j->beta[h], j->o + h * ld, ld);
}

static void deltanet(uint32_t l, uint32_t di) {
    uint32_t kd = lk * ld, ch = 2 * kd + lv * ld;
    matmul(slot(l, 2), xq, xs, buf, dim, ch + lv * ld);  // [q k v (conv channels) | z]
    float *mixed = buf, *z = buf + ch, bb[64], aa[64], dec[64], beta[64];
    const float *Wb = fslot(l, 10), *Wa = fslot(l, 11), *negA = fslot(l, 7), *dtb = fslot(l, 8);
    for (uint32_t h = 0; h < lv; h++) { bb[h] = rz_dot_f32(Wb + (uint64_t)h * dim, xn, dim); aa[h] = rz_dot_f32(Wa + (uint64_t)h * dim, xn, dim); }
    const float *cw = fslot(l, 6); float *win = dn_conv[di];  // window rows: oldest first, ck-1 saved
    for (uint32_t c = 0; c < ch; c++) {
        float y = ((win[c] * cw[c] + win[ch + c] * cw[ch + c]) + win[2 * ch + c] * cw[2 * ch + c]) + mixed[c] * cw[3 * ch + c];
        win[c] = win[ch + c]; win[ch + c] = win[2 * ch + c]; win[2 * ch + c] = mixed[c];
        mixed[c] = y;
    }
    rz_silu(mixed, mixed, ch);
    float *q = mixed, *k = mixed + kd, *v = mixed + 2 * kd, qs = (float)(1.0 / sqrt((double)ld));
    for (uint32_t h = 0; h < lk; h++) {
        float *qh = q + h * ld, *kh = k + h * ld;
        float iq = 1.0f / sqrtf(rz_dot_f32(qh, qh, ld) + 1e-6f), ik = 1.0f / sqrtf(rz_dot_f32(kh, kh, ld) + 1e-6f);
        for (uint32_t i = 0; i < ld; i++) { qh[i] = (qh[i] * iq) * qs; kh[i] = kh[i] * ik; }
    }
    for (uint32_t h = 0; h < lv; h++) {
        double sp = (double)aa[h] + dtb[h];
        double g = (double)negA[h] * (sp > 20 ? sp : rz_log_f64(rz_exp_f64(sp) + 1.0));
        dec[h] = (float)rz_exp_f64(g);
        beta[h] = (float)(1.0 / (rz_exp_f64(-(double)bb[h]) + 1.0));
    }
    struct dj j = {di, q, k, v, dec, beta, att};
    rz_pool_run(dn_job, &j);
    const float *gw = fslot(l, 9);
    for (uint32_t h = 0; h < lv; h++) {
        rz_rmsnorm(att + h * ld, att + h * ld, gw, ld, eps);
        rz_silu_mul(att + h * ld, z + h * ld, att + h * ld, ld);  // silu(z) * normed
    }
    rz_quantize_q8_0(att, lv * ld, xq2, xs2);
    matmul(slot(l, 3), xq2, xs2, buf2, lv * ld, dim);
    for (uint32_t i = 0; i < dim; i++) x[i] += buf2[i];
}

static void forward(uint32_t tok, uint32_t pos, int want_logits) {
    uint64_t est = dim + dim / 16;
    const uint8_t *er = F + off_emb + (uint64_t)tok * est;
    const uint16_t *es = (const uint16_t *)(er + dim);
    for (uint32_t i = 0; i < dim; i++) x[i] = (float)(int8_t)er[i] * rz_f16(es[i / 32]);
    uint32_t half = rot / 2;  // RoPE cos / sin of this position (init_rope_freqs + compute_rope_cs)
    double step = -(rz_log_f64((double)theta) / (double)rot);
    for (uint32_t i = 0; i < half; i++) {
        double s, c;
        rz_sincos_f64((double)pos * rz_exp_f64((double)(2 * i) * step), &s, &c);
        rope_c[i] = (float)c; rope_s[i] = (float)s;
    }
    uint64_t mask = RD64(136);
    for (uint32_t l = 0, fi = 0, di = 0; l < L; l++) {
        rz_rmsnorm(xn, x, fslot(l, 0), dim, eps);
        rz_quantize_q8_0(xn, dim, xq, xs);
        if ((mask >> l) & 1) deltanet(l, di++); else full_attn(l, fi++, pos);
        rz_rmsnorm(xn, x, fslot(l, 1), dim, eps);
        rz_quantize_q8_0(xn, dim, xq, xs);
        matmul(slot(l, 4), xq, xs, buf, dim, 2 * ffn);
        rz_silu_mul(buf, buf, buf + ffn, ffn);
        rz_quantize_q8_0(buf, ffn, xq2, xs2);
        matmul(slot(l, 5), xq2, xs2, buf2, ffn, dim);
        for (uint32_t i = 0; i < dim; i++) x[i] += buf2[i];
    }
    if (!want_logits) return;
    rz_rmsnorm(xn, x, (const float *)(F + off_fn), dim, eps);
    rz_quantize_q8_0(xn, dim, xq, xs);
    matmul(F + (off_lmh ? off_lmh : off_emb), xq, xs, logits, dim, vocab);
}

static void put_token(uint32_t t) {  // tokenizer blob: 64 B sub-header {off_b2t, off_offs, off_bytes, off_ht}
    uint64_t tb = RD64(64), offs = tb + RD64(tb + 8), bytes = tb + RD64(tb + 16);
    uint32_t a = RD32(offs + 4ull * t), b = RD32(offs + 4ull * t + 4);
    fwrite(F + bytes + a, 1, b - a, stdout);
}

static void *zalloc(size_t n) { void *p = calloc(1, n); if (!p) { perror("calloc"); exit(1); } return p; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL IDS [-t T] [-n MAXTOK] [-o OUT] [-g NGEN]\n", argv[0]); return 2; }
    int thr = rz_ncpu(), ngen = 0; long maxtok = 1 << 30; const char *outp = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-t")) thr = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-n")) maxtok = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "-o")) outp = argv[i + 1];
        else if (!strcmp(argv[i], "-g")) ngen = atoi(argv[i + 1]);
    }
    int fd = open(argv[1], O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 1; }
    F = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (F == MAP_FAILED || memcmp(F, "ASML", 4)) { fprintf(stderr, "not an .asmbin\n"); return 1; }
    ver = RD32(4); dim = RD32(8); ffn = RD32(12); L = RD32(16); nh = RD32(20); nkv = RD32(24); hd = RD32(28);
    vocab = RD32(32); eps = RDF(40); theta = RDF(44); off_emb = RD64(72); off_fn = RD64(96); layer_tab = RD64(128);
    lk = RD32(144); lv = RD32(148); ld = RD32(152); ck = RD32(160); rot = RD32(164); amax_lim = RD32(212);
    off_lmh = RD64(112); xquant = RD32(168) & 4;  // flags2 HDR3_F2_EXT_QUANT, as engine/transformer.asm model_init
    if (ver == 4 || (ver == 3 && ((RD32(60) & 8) || RD64(216)))) {  // old Q4 marker or lm_head at the old offset 216
        fprintf(stderr, "old ringzero format: convert it with tools/asmbin_v4_to_v3.py\n"); return 1;
    }
    if (ver != 3 || (RD32(60) & 48) || (RD32(168) & ~7u) || ck != 4 || !(RD32(60) & 4) || lv > 64) {
        fprintf(stderr, "need a Qwen3.5 v3 file (fp16 scales, conv 4, known flags)\n"); return 1;
    }
    fprintf(stderr, "v%u dim %u ffn %u layers %u heads %u/%u x %u, DeltaNet %u/%u x %u, vocab %u, %s lm_head\n", ver, dim,
            ffn, L, nh, nkv, hd, lk, lv, ld, vocab, off_lmh ? "untied" : "tied");

    FILE *fi = fopen(argv[2], "rb"); if (!fi) { perror(argv[2]); return 1; }
    uint32_t *ids = zalloc((maxseq + 1) * 4); long n = fread(ids, 4, maxseq, fi); fclose(fi);
    if (n > maxtok) n = maxtok;
    if (n + ngen > maxseq) ngen = maxseq - n;

    uint32_t big = 2 * ffn > 2 * nh * hd + 2 * nkv * hd ? 2 * ffn : 2 * nh * hd + 2 * nkv * hd;
    uint32_t dnw = 2 * lk * ld + 2 * lv * ld; if (dnw > big) big = dnw;
    x = zalloc(dim * 4); xn = zalloc(dim * 4); buf = zalloc(big * 4); buf2 = zalloc(dim * 4);
    att = zalloc((nh * hd > lv * ld ? nh * hd : lv * ld) * 4); logits = zalloc((uint64_t)vocab * 4);
    rope_c = zalloc(rot * 2); rope_s = zalloc(rot * 2);
    uint32_t kmax = ffn > dim ? ffn : dim; if (lv * ld > kmax) kmax = lv * ld;
    xq = rz_alloc64(kmax); xq2 = rz_alloc64(kmax); xs = zalloc(kmax / 8); xs2 = zalloc(kmax / 8);
    kc = zalloc(L * sizeof *kc); vc = zalloc(L * sizeof *vc); dn_S = zalloc(L * sizeof *dn_S); dn_conv = zalloc(L * sizeof *dn_conv);
    uint64_t mask = RD64(136), ch = 2 * lk * ld + lv * ld, mem = 0;
    for (uint32_t l = 0, fi2 = 0, di = 0; l < L; l++) {
        if ((mask >> l) & 1) { dn_S[di] = zalloc((uint64_t)lv * ld * ld * 4); dn_conv[di++] = zalloc(3 * ch * 4); mem += (uint64_t)lv * ld * ld * 4; }
        else { kc[fi2] = zalloc((uint64_t)maxseq * nkv * hd * 2); vc[fi2++] = zalloc((uint64_t)maxseq * nkv * hd * 2); mem += 4ull * maxseq * nkv * hd; }
    }
    fprintf(stderr, "state %.1f MiB (KV FP16 x %d positions + DeltaNet), %d threads, %ld prompt tokens\n", mem / 1048576.0,
            maxseq, thr, n);
    rz_pool_init(thr);

    FILE *fo = outp ? fopen(outp, "wb") : 0;
    double t0 = now();
    for (long p = 0; p < n; p++) {
        forward(ids[p], p, fo || p == n - 1);
        if (fo) fwrite(logits, 4, vocab, fo);
    }
    double t1 = now();
    if (fo) fclose(fo);
    fprintf(stderr, "prompt: %ld tokens in %.2f s = %.2f tok/s (token by token%s)\n", n, t1 - t0, n / (t1 - t0),
            fo ? ", logits every position" : "");
    if (ngen > 0) {
        uint32_t lim = amax_lim ? amax_lim : vocab, pos = n;
        double g0 = now(); int done = 0;
        for (int s = 0; s < ngen; s++) {
            uint32_t best = 0;
            for (uint32_t i = 1; i < lim; i++) if (logits[i] > logits[best]) best = i;
            printf("%u%s", best, s + 1 < ngen ? "," : "\n");
            ids[pos] = best;
            if (s + 1 < ngen) { forward(best, pos++, 1); done++; }
        }
        double g1 = now();
        for (long p = n; p < (long)pos + 1; p++) put_token(ids[p]);
        printf("\n");
        fprintf(stderr, "decode: %d forwards in %.2f s = %.2f tok/s\n", done, g1 - g0, done / (g1 - g0));
    }
    rz_pool_stop();
    return 0;
}
