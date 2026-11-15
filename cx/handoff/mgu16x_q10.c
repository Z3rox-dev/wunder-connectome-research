/* mgu16x: mgu16h + optional slow context (SX taus): per raw column EMA_tau of x and |dx| (s_t = (1-a)s_{t-1} + a v_t, s0 = first row x / 0),
   features [x - ex (112), ea (112)] per tau -> GELU(Linear(2*SX*112 -> 16)) appended after the extras in the HI path. Header per model: d,H,L,nb,U,E,S,SS,HI,SX.
   Wf: dscale | sxa[SX] | unmix | SS block | bh[HI] | bsx[16] | bin ...;  Wh: Ws | Wh_hier | Wsx[16, 2*SX*112] | Win[d, 2*HI+32] ...
   State: prev | first | sprev[44] | h[L*H] | sxs[2*SX*112] | scratch;  scratch adds sxf[2*SX*112] after hin.
   (from mgu16h) mgu16h: mgu16g + optional hierarchical encoder (HI: side encoder SS -> shared instrument encoder HI). Header per model: d,H,L,nb,U,E,S,SS,HI.
   HI block: Wf += bh[HI] after the SS block; Wh += Wh_hier[HI, 2*SS+16] after Ws.
   (from mgu16g) mgu16g: mgu16e + optional side-shared book encoder (SS) + NaN/clip guard on the output.
   SS block in Wf (after unmix): sc[2*88] sb[2*88] be[SS] rest[48] (indices as floats); in Wh: Ws[SS,88] (before Win).
   (from mgu16e) mgu16e: mgu16 + optional shared instrument encoder (E) and head skip (S).
   Wf (float) = dscale[112] | unmix | [be[E]] | bin[d] | per layer bA[2H] bo[d] bM[2d] | bout[2nb] | m1[2nb] m0[2nb]
   Wh (half)  = [We[E,192]] | Win[d,NIr] | per layer A[2H,d] Wo[d,H] M[2d,d] | Wout[2nb, d(+NIr)]
   Same as mg.c but the big matrices are stored as IEEE half (_Float16), biases/vectors stay float32.
   Per model: Wf (float) = dscale[112] | bin[d] | per layer bA[2H] bo[d] bM[2d] | bout[2nb] | m1[2nb] m0[2nb]
              Wh (half)  = Win[d,224] | per layer A[2H,d] Wo[d,H] M[2d,d] | Wout[2nb,d] */
#include <math.h>
#define NF 112
static inline float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
/* int8 matvec (2026-11-06): weights quantized per row to int8 on first use (cache keyed by the fp16 pointer),
   activations quantized per call to 7 bits (u8 with zero point 64) so vpmaddubsw pairs never saturate int16. */
typedef struct { const _Float16 *key; int rows, cols, cp; uint16_t smp[8]; int8_t *w; float *rs; int *rsum; } Q8;
static Q8 q8tab[256]; static int nq8 = 0;
static void q8samples(const _Float16 *W, long n, uint16_t *o) { const uint16_t *u = (const uint16_t *)W; for (int k = 0; k < 8; k++) o[k] = u[(n - 1) * k / 7]; }
void mg_q8_reset(void) { for (int i = 0; i < nq8; i++) { free(q8tab[i].w); free(q8tab[i].rs); free(q8tab[i].rsum); } nq8 = 0; }
static Q8 *q8get(const _Float16 *W, int rows, int cols) {
    uint16_t sm[8]; q8samples(W, (long)rows * cols, sm);
    for (int i = 0; i < nq8; i++) if (q8tab[i].key == W && q8tab[i].rows == rows && q8tab[i].cols == cols && !memcmp(q8tab[i].smp, sm, 16)) return &q8tab[i];
    if (nq8 >= 256) return 0;
    Q8 *q = &q8tab[nq8++]; q->key = W; q->rows = rows; q->cols = cols; q->cp = (cols + 31) / 32 * 32; memcpy(q->smp, sm, 16);
    int R4 = (rows + 3) / 4 * 4;
    q->w = aligned_alloc(64, (size_t)R4 * q->cp); memset(q->w, 0, (size_t)R4 * q->cp);
    q->rs = calloc(R4, 4); q->rsum = calloc(R4, 4);
    for (int r = 0; r < rows; r++) {
        float m = 1e-12f; for (int c = 0; c < cols; c++) { float a = fabsf((float)W[(long)r * cols + c]); if (a > m) m = a; }
        float sc = m / 127.f; q->rs[r] = sc; int su = 0;
        for (int c = 0; c < cols; c++) { int v = (int)lrintf((float)W[(long)r * cols + c] / sc); if (v > 127) v = 127; if (v < -127) v = -127; q->w[(long)r * q->cp + c] = (int8_t)v; su += v; }
        q->rsum[r] = su;
    }
    return q;
}
static int16_t q16x[8192] __attribute__((aligned(64)));
/* int8 weights x 12-bit activations (int16), _mm256_madd_epi16: 16 MACs per instruction, no saturation (127*2047*2*cols/16 << 2^31) */
static void matvec16(const _Float16 *W, const float *b, const float *x, float *y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const _Float16 *w = W + (long)r * cols; __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0; int c = 0;
        for (; c + 32 <= cols; c += 32) {
            s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0); s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 8))), _mm256_loadu_ps(x + c + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 16))), _mm256_loadu_ps(x + c + 16), s2); s3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 24))), _mm256_loadu_ps(x + c + 24), s3);
        }
        for (; c + 8 <= cols; c += 8) s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0);
        __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)); __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        q = _mm_hadd_ps(q, q); q = _mm_hadd_ps(q, q); float t = _mm_cvtss_f32(q);
        for (; c < cols; c++) t += (float)w[c] * x[c];
        y[r] = t + b[r];
    }
}
static const int keepmask = 9;      /* fp16 for the readout head (rows 2*nb = 30/50) and the small encoder matrices; int8 for the input and recurrent-layer matrices */
static int cat_of(int rows, int cols) { if (rows == 30 || rows == 50) return 3; if (cols == 192 && (rows == 384 || rows == 192)) return 2; if (cols > 300) return 1; return 0; }
static void matvec(const _Float16 *W, const float *b, const float *x, float *y, int rows, int cols) {
    if (keepmask & (1 << cat_of(rows, cols))) { matvec16(W, b, x, y, rows, cols); return; }
    Q8 *q = q8get(W, rows, cols); if (!q || cols > 8192) { matvec16(W, b, x, y, rows, cols); return; }
    int cp = q->cp;
    float m = 1e-12f; for (int c = 0; c < cols; c++) { float a = fabsf(x[c]); if (a > m) m = a; }
    float s = 32767.f / m, sx = m / 32767.f;
    for (int c = 0; c < cols; c++) q16x[c] = (int16_t)lrintf(x[c] * s);
    for (int c = cols; c < cp; c++) q16x[c] = 0;
    for (int r = 0; r < rows; r += 4) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0; const int8_t *w = q->w + (long)r * cp;
        for (int c = 0; c < cp; c += 16) {
            __m256i xv = _mm256_load_si256((const __m256i *)(q16x + c));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + c))), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + cp + c))), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 2 * cp + c))), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 3 * cp + c))), xv));
        }
        __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
        __m128i t = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)); int o[4]; _mm_storeu_si128((__m128i *)o, t);
        for (int k = 0; k < 4 && r + k < rows; k++) y[r + k] = (float)o[k] * q->rs[r + k] * sx + b[r + k];
    }
}
static void lnorm(const float *z, float *o, int d) {
    float m = 0.f, v = 0.f; for (int i = 0; i < d; i++) m += z[i]; m /= d;
    for (int i = 0; i < d; i++) { float c = z[i] - m; v += c * c; } float r = 1.0f / sqrtf(v / d + 1e-5f);
    for (int i = 0; i < d; i++) o[i] = (z[i] - m) * r;
}

/* Post-nonlinear unmixing of 4 volume blocks (11 columns each). Per block in F: lo, K, a, b, cum[11*(K+1)], sl[11*K], W[11*11], mu[11], sd[11], dsd[11].
   Writes 44 features per block: clamp((s-mu)/sd), clamp(ds/dsd), signed one-hot of the dominant |ds|, one-hot * dominance. */
static const float *unmix(const float *F, const float *x, int first, float *sprev, float *o) {
    for (int bk = 0; bk < 4; bk++) {
        int lo = (int)F[0], K = (int)F[1]; float a = F[2], b = F[3]; F += 4;
        const float *cum = F, *sl = F + 11 * (K + 1), *W = sl + 11 * K, *mu = W + 121, *sd = mu + 11, *dsd = sd + 11; F = dsd + 11;
        float gz[11], s[11], ds[11], e2[11], mx = 0.f, se = 0.f; int am = 0;
        for (int c = 0; c < 11; c++) {
            float u = (x[lo + c] - a) / (b - a) * K; if (u < 0.f) u = 0.f; if (u > K - 1e-4f) u = K - 1e-4f;
            int j = (int)u; float fr = u - j; gz[c] = cum[c * (K + 1) + j] + fr * sl[c * K + j] * (b - a) / K;
        }
        for (int r = 0; r < 11; r++) { float t = 0.f; for (int c = 0; c < 11; c++) t += W[r * 11 + c] * gz[c]; s[r] = t; }
        float *sp = sprev + 11 * bk;
        for (int r = 0; r < 11; r++) { ds[r] = first ? 0.f : s[r] - sp[r]; sp[r] = s[r]; float e = fabsf(ds[r]); e2[r] = e * e; se += e2[r]; if (e > mx) { mx = e; am = r; } }
        float dom = (mx * mx) / (se + 1e-12f);
        float *ob = o + 44 * bk;
        for (int r = 0; r < 11; r++) {
            float v = (s[r] - mu[r]) / sd[r]; ob[r] = v > 5.f ? 5.f : (v < -5.f ? -5.f : v);
            float w = ds[r] / dsd[r]; ob[11 + r] = w > 5.f ? 5.f : (w < -5.f ? -5.f : w);
            float oh = (r == am && mx > 1e-4f) ? (ds[r] > 0.f ? 1.f : (ds[r] < 0.f ? -1.f : 0.f)) : 0.f; ob[22 + r] = oh; ob[33 + r] = oh * dom;
        }
    }
    return F;
}

#include <string.h>
#include <stdint.h>
static inline double zfin(float v) { uint32_t b; memcpy(&b, &v, 4); return ((b & 0x7f800000u) == 0x7f800000u) ? 0.0 : (double)v; }      /* inf / nan input -> 0 (bit test: safe under -ffast-math) */
/* EXACT decode of the 4 volume blocks (2026-11-10).  Data model: z = Phi^-1(Q_r(u)), u = A n: one quantile map per regime (u piecewise linear in p = Phi(z), 99 bins),
   A orthogonal per side.  Per block in F: lo, 0, -, -, cum[100], sl[99], A[11*11] (n_r = sum_c u_c A[c*11+r]), med[11], sc[11], dsc[11]; the regime-dependent parts
   (cum, sl, med, sc, dsc) are overwritten by the caller when the regime is known.  State: previous row's 44 raw values.
   Writes per block: asinh((n-med)/sc) clamped to +-8, asinh(dn/dsc) clamped to +-6, signed one-hot of the dominant |dn/dsc|, one-hot * dominance. */
static const float *unmixq(const float *F, const float *x, int first, float *zprev, float *o) {
    for (int bk = 0; bk < 4; bk++) {
        int lo = (int)F[0]; F += 4;
        const float *cum = F, *sl = F + 100, *A = sl + 99, *med = A + 121, *sc = med + 11, *dsc = sc + 11; F = dsc + 11;
        double u[11], up[11], dd[11], e2[11], mx = 0.0, se = 0.0; int am = 0; float *zp = zprev + 11 * bk;
        for (int c = 0; c < 11; c++) {
            double z = zfin(x[lo + c]), pc = 49.5 * erfc(-z * 0.70710678118654752440); int j = (int)pc; if (j > 98) j = 98; if (j < 0) j = 0;
            u[c] = (double)cum[j] + (pc - j) * (double)sl[j];
            if (first) up[c] = u[c];
            else { double zq = zfin(zp[c]), pq = 49.5 * erfc(-zq * 0.70710678118654752440); int jq = (int)pq; if (jq > 98) jq = 98; if (jq < 0) jq = 0; up[c] = (double)cum[jq] + (pq - jq) * (double)sl[jq]; }
            zp[c] = x[lo + c];
        }
        float *ob = o + 44 * bk;
        for (int r = 0; r < 11; r++) {
            double n = 0.0, np_ = 0.0; for (int c = 0; c < 11; c++) { n += u[c] * (double)A[c * 11 + r]; np_ += up[c] * (double)A[c * 11 + r]; }
            dd[r] = (n - np_) / (double)dsc[r]; double e = fabs(dd[r]); e2[r] = e * e; se += e2[r]; if (e > mx) { mx = e; am = r; }
            double v = asinh((n - (double)med[r]) / (double)sc[r]); ob[r] = (float)(v > 8.0 ? 8.0 : (v < -8.0 ? -8.0 : v));
        }
        double dom = (mx * mx) / (se + 1e-18);
        for (int r = 0; r < 11; r++) {
            double w = asinh(dd[r]); ob[11 + r] = (float)(w > 6.0 ? 6.0 : (w < -6.0 ? -6.0 : w));
            float oh = (r == am && mx > 1e-3) ? (dd[r] > 0.0 ? 1.f : (dd[r] < 0.0 ? -1.f : 0.f)) : 0.f; ob[22 + r] = oh; ob[33 + r] = oh * (float)dom;
        }
    }
    return F;
}



#include <string.h>
#include <stdint.h>
static inline float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678f)); }
static inline float guard(float p) { uint32_t b; memcpy(&b, &p, 4); if ((b & 0x7f800000u) == 0x7f800000u) return 0.f; return p > 2.f ? 2.f : (p < -2.f ? -2.f : p); }

/* q10 (2026-11-10): exact decode of the PRICE block (px: knots q[100] of the regime, rotations A0/A1 [11x11, rows = sources: echo, 10 level distances in rank order, already divided by |w|])
   and of the TRADE volumes (tr: knots G[100] of the regime, mixing Q[4x4]).  Outputs: px 4 groups x 11 = [log2 spread, asinh echo, 9 log2 gaps] for (i0 bid, i0 ask, i1 bid, i1 ask); tr 2 x 5. */
static inline double kmap(const float *q, float xv) { double z = zfin(xv), pc = 49.5 * erfc(-z * 0.70710678118654752440); int j = (int)pc; if (j > 98) j = 98; if (j < 0) j = 0; return (double)q[j] + (pc - j) * ((double)q[j + 1] - (double)q[j]); }
static inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
static const float *qextra(const float *F, const float *x, int px, int tr, float *o) {
    if (px) {
        const float *q = F, *A0 = F + 100, *A1 = A0 + 121; F = A1 + 121;
        for (int s = 0; s < 2; s++) for (int sd = 0; sd < 2; sd++) {
            const float *A = sd ? A1 : A0; int lo = (s ? 52 : 0) + 11 * sd; double u[11], m[11]; float *ob = o + 11 * (2 * s + sd);
            for (int c = 0; c < 11; c++) u[c] = kmap(q, x[lo + c]);
            for (int r = 0; r < 11; r++) { double a = 0.0; for (int c = 0; c < 11; c++) a += u[c] * (double)A[r * 11 + c]; m[r] = a; }
            ob[0] = (float)log2(clampd(-m[1], 1.0, 64.0)); ob[1] = (float)clampd(asinh(m[0]), -4.0, 4.0);
            for (int k = 1; k < 10; k++) ob[1 + k] = (float)log2(clampd(m[k] - m[k + 1], 2.0, 128.0) * 0.5);
        }
        o += 44;
    }
    if (tr) {
        const float *G = F, *Qm = F + 100; F = Qm + 16;
        for (int s = 0; s < 2; s++) {
            int lo = s ? 100 : 48; double u[4], w[4]; float *ob = o + 5 * s;
            for (int c = 0; c < 4; c++) u[c] = kmap(G, x[lo + c]);
            for (int r = 0; r < 4; r++) { double a = 0.0; for (int c = 0; c < 4; c++) a += u[c] * (double)Qm[c * 4 + r]; w[r] = a; }
            double v[5] = {w[0], w[2], w[0] + w[1], w[2] + w[3], w[0] - w[2]};
            for (int i = 0; i < 5; i++) ob[i] = (float)clampd(asinh(v[i]), -10.0, 10.0);
        }
    }
    return F;
}

void mg_step(int nm, const int *hdr, const float **Wfp, const _Float16 **Whp, float **Sp, const float *x, float *out) {
    float acc0 = 0.f, acc1 = 0.f;
    static const int PX[4] = {0, 11, 52, 63}, VO[4] = {22, 33, 74, 85};
    for (int m = 0; m < nm; m++) {
        int d = hdr[10 * m], H = hdr[10 * m + 1], L = hdr[10 * m + 2], nb = hdr[10 * m + 3], U = hdr[10 * m + 4], E = hdr[10 * m + 5], SK = hdr[10 * m + 6], SS = hdr[10 * m + 7], HI = hdr[10 * m + 8], SX = hdr[10 * m + 9];
        int PXQ = (U == 4 || U == 5) ? 44 : 0, TRQ = (U == 5 || U == 6) ? 10 : 0, QX = PXQ + TRQ, GS = PXQ ? 99 : 88, TU = TRQ ? 21 : 16, NR = 48 + TRQ;      /* q10: decoded price / trade extras */
        int NI = 2 * NF + (U ? 176 + QX : 0); int NIr = E ? 2 * E + 16 : (HI ? 2 * HI + 16 + (SX ? 16 : 0) : (SS ? 4 * SS + 48 : NI));
        int encsz = 2 * E + 16; if (4 * SS + 48 > encsz) encsz = 4 * SS + 48; if (6 * SS + 16 + 2 * HI + 32 > encsz) encsz = 6 * SS + 16 + 2 * HI + 32; if (QX) encsz += 16;
        const float *F = Wfp[m]; const _Float16 *W = Whp[m]; float *S = Sp[m]; float *prev = S, *first = S + NF, *sprev = S + NF + 1, *h = sprev + 44, *sxs = h + L * H, *sc = sxs + 2 * SX * NF;
        float *in = sc, *z = in + 2 * NF + 176 + QX, *nz = z + d, *a = nz + d, *lg = a + 2 * (d > H ? d : H), *enc = lg + 2 * nb, *hin = enc + encsz, *sxf = hin + d + 400;
        const float *ds = F; F += NF; const float *sxa = F; F += SX;
        for (int i = 0; i < NF; i++) {
            in[i] = x[i]; float dr = first[0] > 0.5f ? 0.f : (x[i] - prev[i]); float df = dr * ds[i]; in[NF + i] = df > 5.f ? 5.f : (df < -5.f ? -5.f : df); prev[i] = x[i];
            for (int j = 0; j < SX; j++) {
                float *ex = sxs + 2 * NF * j, *ea = ex + NF; float aj = sxa[j];
                if (first[0] > 0.5f) { ex[i] = x[i]; ea[i] = 0.f; }
                ex[i] += aj * (x[i] - ex[i]); ea[i] += aj * (fabsf(dr) - ea[i]);
                sxf[2 * NF * j + i] = x[i] - ex[i]; sxf[2 * NF * j + NF + i] = ea[i];
            }
        }
        if (U) F = ((int)F[1] == 0) ? unmixq(F, x, first[0] > 0.5f, sprev, in + 2 * NF) : unmix(F, x, first[0] > 0.5f, sprev, in + 2 * NF);
        if (QX) F = qextra(F, x, PXQ, TRQ, in + 2 * NF + 176);
        first[0] = 0.f;
        const float *rin = in;
        if (E) {   /* shared instrument encoder: [x52, d52, unmix88] of each instrument -> E (Linear + exact GELU); extras pass through */
            float g[192]; const float *be = F; F += E;
            for (int s = 0; s < 2; s++) {
                int o = 52 * s; for (int i = 0; i < 52; i++) { g[i] = in[o + i]; g[52 + i] = in[NF + o + i]; }
                for (int i = 0; i < 88; i++) g[104 + i] = in[2 * NF + 88 * s + i];
                matvec(W, be, g, enc + s * E, E, 192); for (int i = 0; i < E; i++) enc[s * E + i] = gelu(enc[s * E + i]);
            }
            for (int i = 0; i < 8; i++) { enc[2 * E + i] = in[104 + i]; enc[2 * E + 8 + i] = in[NF + 104 + i]; }
            W += E * 192; rin = enc;
        } else if (SS) {   /* side-shared encoder: one Linear+GELU for (i0 bid, i0 ask, i1 bid, i1 ask) groups [px11, dpx11, vol11, dvol11, unmix44] with per-side scale/bias */
            const float *ssc = F, *ssb = F + 2 * GS, *be = F + 4 * GS, *rest = F + 4 * GS + SS; F += 4 * GS + SS + NR; float g[99];
            for (int k = 0; k < 4; k++) {
                int px = PX[k], vo = VO[k], sd = (k & 1) * GS;
                for (int i = 0; i < 11; i++) { g[i] = in[px + i]; g[11 + i] = in[NF + px + i]; g[22 + i] = in[vo + i]; g[33 + i] = in[NF + vo + i]; }
                for (int i = 0; i < 44; i++) g[44 + i] = in[2 * NF + 44 * k + i];
                if (PXQ) for (int i = 0; i < 11; i++) g[88 + i] = in[2 * NF + 176 + 11 * k + i];
                for (int j = 0; j < GS; j++) g[j] = g[j] * ssc[sd + j] + ssb[sd + j];
                matvec(W, be, g, enc + k * SS, SS, GS); for (int i = 0; i < SS; i++) enc[k * SS + i] = gelu(enc[k * SS + i]);
            }
            W += SS * GS;
            if (HI) {   /* hierarchical: per instrument [side bid, side ask, trades x8 + d8] -> shared Linear+GELU (HI); then [enc_i0, enc_i1, extras16] */
                const float *bh = F; F += HI; float *u = enc + 4 * SS, *o = u + 2 * SS + TU;
                for (int s2 = 0; s2 < 2; s2++) {
                    for (int i = 0; i < 2 * SS; i++) u[i] = enc[2 * SS * s2 + i];
                    int tb = s2 ? 96 : 44; for (int i = 0; i < 8; i++) { u[2 * SS + i] = in[tb + i]; u[2 * SS + 8 + i] = in[NF + tb + i]; }
                    if (TRQ) for (int i = 0; i < 5; i++) u[2 * SS + 16 + i] = in[2 * NF + 176 + PXQ + 5 * s2 + i];
                    matvec(W, bh, u, o + s2 * HI, HI, 2 * SS + TU); for (int i = 0; i < HI; i++) o[s2 * HI + i] = gelu(o[s2 * HI + i]);
                }
                for (int i = 0; i < 8; i++) { o[2 * HI + i] = in[104 + i]; o[2 * HI + 8 + i] = in[NF + 104 + i]; }
                W += HI * (2 * SS + TU); rin = o;
                if (SX) {   /* slow context -> 16 (Linear + exact GELU) after the extras */
                    const float *bsx = F; F += 16; matvec(W, bsx, sxf, o + 2 * HI + 16, 16, 2 * SX * NF); W += 16 * 2 * SX * NF;
                    for (int i = 0; i < 16; i++) o[2 * HI + 16 + i] = gelu(o[2 * HI + 16 + i]);
                }
            } else {
                for (int i = 0; i < NR; i++) enc[4 * SS + i] = in[(int)rest[i]];
                rin = enc;
            }
        }
        matvec(W, F, rin, z, d, NIr); W += d * NIr; F += d;
        for (int l = 0; l < L; l++) {
            float *hl = h + l * H;
            lnorm(z, nz, d); matvec(W, F, nz, a, 2 * H, d); W += 2 * H * d; F += 2 * H;
            for (int j = 0; j < H; j++) { float hx = a[H + j]; float g = hx >= 0.f ? hx + 0.5f : sigm(hx); hl[j] += sigm(a[j]) * (g - hl[j]); }
            matvec(W, F, hl, a, d, H); W += d * H; F += d; for (int i = 0; i < d; i++) z[i] += a[i];
            lnorm(z, nz, d); matvec(W, F, nz, a, 2 * d, d); W += 2 * d * d; F += 2 * d;
            for (int i = 0; i < d; i++) z[i] += a[i] * sigm(a[d + i]);
        }
        if (SK) { for (int i = 0; i < d; i++) hin[i] = z[i]; for (int i = 0; i < NIr; i++) hin[d + i] = rin[i]; matvec(W, F, hin, lg, 2 * nb, d + NIr); }
        else matvec(W, F, z, lg, 2 * nb, d);
        F += 2 * nb;
        const float *m1 = F, *m0 = F + 2 * nb;
        for (int t = 0; t < 2; t++) {
            float p;
            if (nb == 40) {
                const float *lt = lg + t * 40, *m1t = m1 + t * 40, *m0t = m0 + t * 40;
                float mx1 = -1e30f; for (int c = 0; c < 15; c++) if (lt[c] > mx1) mx1 = lt[c];
                float se1 = 0.f, s11 = 0.f, s01 = 0.f;
                for (int c = 0; c < 15; c++) { float e = expf(lt[c] - mx1); se1 += e; s11 += e * m1t[c]; s01 += e * m0t[c]; }
                float mx2 = -1e30f; for (int c = 15; c < 40; c++) if (lt[c] > mx2) mx2 = lt[c];
                float se2 = 0.f, s12 = 0.f, s02 = 0.f;
                for (int c = 15; c < 40; c++) { float e = expf(lt[c] - mx2); se2 += e; s12 += e * m1t[c]; s02 += e * m0t[c]; }
                p = (s11 / se1) / (s01 / se1 + 1e-4f) + (s12 / se2) / (s02 / se2 + 1e-4f);
            } else {
                float mx = -1e30f; for (int c = 0; c < nb; c++) if (lg[t * nb + c] > mx) mx = lg[t * nb + c];
                float se = 0.f, s1 = 0.f, s0 = 0.f;
                for (int c = 0; c < nb; c++) { float e = expf(lg[t * nb + c] - mx); se += e; s1 += e * m1[t * nb + c]; s0 += e * m0[t * nb + c]; }
                p = (s1 / se) / (s0 / se + 1e-4f);
            }
            if (t == 0) acc0 += p; else acc1 += p;
        }
    }
    out[0] = guard(acc0 / nm); out[1] = guard(acc1 / nm);
}
