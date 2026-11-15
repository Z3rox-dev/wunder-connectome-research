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
static void matvec(const _Float16 *W, const float *b, const float *x, float *y, int rows, int cols) {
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
static inline float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678f)); }
static inline float guard(float p) { uint32_t b; memcpy(&b, &p, 4); if ((b & 0x7f800000u) == 0x7f800000u) return 0.f; return p > 2.f ? 2.f : (p < -2.f ? -2.f : p); }

void mg_step(int nm, const int *hdr, const float **Wfp, const _Float16 **Whp, float **Sp, const float *x, float *out) {
    float acc0 = 0.f, acc1 = 0.f;
    static const int PX[4] = {0, 11, 52, 63}, VO[4] = {22, 33, 74, 85};
    for (int m = 0; m < nm; m++) {
        int d = hdr[10 * m], H = hdr[10 * m + 1], L = hdr[10 * m + 2], nb = hdr[10 * m + 3], U = hdr[10 * m + 4], E = hdr[10 * m + 5], SK = hdr[10 * m + 6], SS = hdr[10 * m + 7], HI = hdr[10 * m + 8], SX = hdr[10 * m + 9];
        int NI = 2 * NF + (U ? 176 : 0); int NIr = E ? 2 * E + 16 : (HI ? 2 * HI + 16 + (SX ? 16 : 0) : (SS ? 4 * SS + 48 : NI));
        int encsz = 2 * E + 16; if (4 * SS + 48 > encsz) encsz = 4 * SS + 48; if (6 * SS + 16 + 2 * HI + 32 > encsz) encsz = 6 * SS + 16 + 2 * HI + 32;
        const float *F = Wfp[m]; const _Float16 *W = Whp[m]; float *S = Sp[m]; float *prev = S, *first = S + NF, *sprev = S + NF + 1, *h = sprev + 44, *sxs = h + L * H, *sc = sxs + 2 * SX * NF;
        float *in = sc, *z = in + 2 * NF + 176, *nz = z + d, *a = nz + d, *lg = a + 2 * (d > H ? d : H), *enc = lg + 2 * nb, *hin = enc + encsz, *sxf = hin + d + 400;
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
        if (U) F = unmix(F, x, first[0] > 0.5f, sprev, in + 2 * NF);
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
            const float *ssc = F, *ssb = F + 176, *be = F + 352, *rest = F + 352 + SS; F += 352 + SS + 48; float g[88];
            for (int k = 0; k < 4; k++) {
                int px = PX[k], vo = VO[k], sd = (k & 1) * 88;
                for (int i = 0; i < 11; i++) { g[i] = in[px + i]; g[11 + i] = in[NF + px + i]; g[22 + i] = in[vo + i]; g[33 + i] = in[NF + vo + i]; }
                for (int i = 0; i < 44; i++) g[44 + i] = in[2 * NF + 44 * k + i];
                for (int j = 0; j < 88; j++) g[j] = g[j] * ssc[sd + j] + ssb[sd + j];
                matvec(W, be, g, enc + k * SS, SS, 88); for (int i = 0; i < SS; i++) enc[k * SS + i] = gelu(enc[k * SS + i]);
            }
            W += SS * 88;
            if (HI) {   /* hierarchical: per instrument [side bid, side ask, trades x8 + d8] -> shared Linear+GELU (HI); then [enc_i0, enc_i1, extras16] */
                const float *bh = F; F += HI; float *u = enc + 4 * SS, *o = u + 2 * SS + 16;
                for (int s2 = 0; s2 < 2; s2++) {
                    for (int i = 0; i < 2 * SS; i++) u[i] = enc[2 * SS * s2 + i];
                    int tb = s2 ? 96 : 44; for (int i = 0; i < 8; i++) { u[2 * SS + i] = in[tb + i]; u[2 * SS + 8 + i] = in[NF + tb + i]; }
                    matvec(W, bh, u, o + s2 * HI, HI, 2 * SS + 16); for (int i = 0; i < HI; i++) o[s2 * HI + i] = gelu(o[s2 * HI + i]);
                }
                for (int i = 0; i < 8; i++) { o[2 * HI + i] = in[104 + i]; o[2 * HI + 8 + i] = in[NF + 104 + i]; }
                W += HI * (2 * SS + 16); rin = o;
                if (SX) {   /* slow context -> 16 (Linear + exact GELU) after the extras */
                    const float *bsx = F; F += 16; matvec(W, bsx, sxf, o + 2 * HI + 16, 16, 2 * SX * NF); W += 16 * 2 * SX * NF;
                    for (int i = 0; i < 16; i++) o[2 * HI + 16 + i] = gelu(o[2 * HI + 16 + i]);
                }
            } else {
                for (int i = 0; i < 48; i++) enc[4 * SS + i] = in[(int)rest[i]];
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
            float mx = -1e30f; for (int c = 0; c < nb; c++) if (lg[t * nb + c] > mx) mx = lg[t * nb + c];
            float se = 0.f, s1 = 0.f, s0 = 0.f;
            for (int c = 0; c < nb; c++) { float e = expf(lg[t * nb + c] - mx); se += e; s1 += e * m1[t * nb + c]; s0 += e * m0[t * nb + c]; }
            float p = (s1 / se) / (s0 / se + 1e-4f); if (t == 0) acc0 += p; else acc1 += p;
        }
    }
    out[0] = guard(acc0 / nm); out[1] = guard(acc1 / nm);
}

/* ===== mgu16k: batched step over k buffered rows (exact reordering of mg_step; only the last row's head is evaluated).
   minGRU gates depend only on the current input, so every matrix product of k consecutive rows can run as one blocked GEMM
   (weights converted from half once per 2 rows x 4 inputs); the recurrence itself stays a sequential elementwise scan.
   Returns 0 on success, -1 if a model exceeds the static scratch limits (caller then falls back to mg_step row by row). */
#define KT 32
static inline float hsum8(__m256 s) {
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)); q = _mm_hadd_ps(q, q); q = _mm_hadd_ps(q, q); return _mm_cvtss_f32(q);
}
static inline float dot16(const _Float16 *w, const float *x, int cols) {
    __m256 s = _mm256_setzero_ps(); int c = 0;
    for (; c + 8 <= cols; c += 8) s = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s);
    float t = hsum8(s); for (; c < cols; c++) t += (float)w[c] * x[c]; return t;
}
/* Y[i*ldy + r] = b[r] + sum_c W[r*cols + c] * X[i*ldx + c],  r < rows, i < n.  Micro-kernel: 3 weight rows x 4 inputs (12 accumulators). */
static void gemm16(const _Float16 *W, const float *b, const float *X, int ldx, float *Y, int ldy, int rows, int cols, int n) {
    int r = 0;
    for (; r + 3 <= rows; r += 3) {
        const _Float16 *w0 = W + (long)r * cols; const _Float16 *w1 = w0 + cols; const _Float16 *w2 = w1 + cols; int i = 0;
        for (; i + 4 <= n; i += 4) {
            const float *x0 = X + (long)i * ldx; const float *x1 = x0 + ldx; const float *x2 = x1 + ldx; const float *x3 = x2 + ldx;
            __m256 a0_0 = _mm256_setzero_ps(); __m256 a0_1 = _mm256_setzero_ps(); __m256 a0_2 = _mm256_setzero_ps(); __m256 a0_3 = _mm256_setzero_ps(); __m256 a1_0 = _mm256_setzero_ps(); __m256 a1_1 = _mm256_setzero_ps(); __m256 a1_2 = _mm256_setzero_ps(); __m256 a1_3 = _mm256_setzero_ps(); __m256 a2_0 = _mm256_setzero_ps(); __m256 a2_1 = _mm256_setzero_ps(); __m256 a2_2 = _mm256_setzero_ps(); __m256 a2_3 = _mm256_setzero_ps(); int c = 0;
            for (; c + 8 <= cols; c += 8) {
                __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c))); __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c))); __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c))); __m256 u;
                u = _mm256_loadu_ps(x0 + c); a0_0 = _mm256_fmadd_ps(v0, u, a0_0); a1_0 = _mm256_fmadd_ps(v1, u, a1_0); a2_0 = _mm256_fmadd_ps(v2, u, a2_0);
                u = _mm256_loadu_ps(x1 + c); a0_1 = _mm256_fmadd_ps(v0, u, a0_1); a1_1 = _mm256_fmadd_ps(v1, u, a1_1); a2_1 = _mm256_fmadd_ps(v2, u, a2_1);
                u = _mm256_loadu_ps(x2 + c); a0_2 = _mm256_fmadd_ps(v0, u, a0_2); a1_2 = _mm256_fmadd_ps(v1, u, a1_2); a2_2 = _mm256_fmadd_ps(v2, u, a2_2);
                u = _mm256_loadu_ps(x3 + c); a0_3 = _mm256_fmadd_ps(v0, u, a0_3); a1_3 = _mm256_fmadd_ps(v1, u, a1_3); a2_3 = _mm256_fmadd_ps(v2, u, a2_3);
            }
            float t[3][4]; t[0][0] = hsum8(a0_0); t[0][1] = hsum8(a0_1); t[0][2] = hsum8(a0_2); t[0][3] = hsum8(a0_3); t[1][0] = hsum8(a1_0); t[1][1] = hsum8(a1_1); t[1][2] = hsum8(a1_2); t[1][3] = hsum8(a1_3); t[2][0] = hsum8(a2_0); t[2][1] = hsum8(a2_1); t[2][2] = hsum8(a2_2); t[2][3] = hsum8(a2_3);
            for (; c < cols; c++) for (int j = 0; j < 3; j++) { float p = (float)W[(long)(r + j) * cols + c]; for (int q = 0; q < 4; q++) t[j][q] += p * X[(long)(i + q) * ldx + c]; }
            for (int q = 0; q < 4; q++) { float *y = Y + (long)(i + q) * ldy + r; for (int j = 0; j < 3; j++) y[j] = t[j][q] + b[r + j]; }
        }
        for (; i < n; i++) { const float *x = X + (long)i * ldx; float *y = Y + (long)i * ldy + r; for (int j = 0; j < 3; j++) y[j] = dot16(W + (long)(r + j) * cols, x, cols) + b[r + j]; }
    }
    for (; r < rows; r++) for (int i = 0; i < n; i++) Y[(long)i * ldy + r] = dot16(W + (long)r * cols, X + (long)i * ldx, cols) + b[r];
}
#define MXD 512
#define MXIN (2 * NF + 176)
#define MXSXF (2 * 4 * NF)
#define MXRIN 1024
static float kin[KT * MXIN], ksxf[KT * MXSXF], kg[KT * 4 * 192], kenc[KT * 4 * 256], ku[KT * 2 * 528], ko[KT * 2 * 256], krin[KT * MXRIN];
static float kz[KT * MXD], knz[KT * MXD], ka[KT * 2 * MXD], khr[KT * MXD];

int mg_stepk(int nm, const int *hdr, const float **Wfp, const _Float16 **Whp, float **Sp, const float *X, int k, int head, float *out) {
    static const int PX[4] = {0, 11, 52, 63}, VO[4] = {22, 33, 74, 85};
    float acc0 = 0.f, acc1 = 0.f;
    for (int m = 0; m < nm; m++) {
        int d = hdr[10 * m], H = hdr[10 * m + 1], L = hdr[10 * m + 2], nb = hdr[10 * m + 3], U = hdr[10 * m + 4], E = hdr[10 * m + 5], SK = hdr[10 * m + 6], SS = hdr[10 * m + 7], HI = hdr[10 * m + 8], SX = hdr[10 * m + 9];
        int NI = 2 * NF + (U ? 176 : 0); int NIr = E ? 2 * E + 16 : (HI ? 2 * HI + 16 + (SX ? 16 : 0) : (SS ? 4 * SS + 48 : NI));
        if (d > MXD || H > MXD || SX > 4 || E > 256 || SS > 128 || HI > 256 || NIr > MXRIN || 2 * nb > 2 * MXD) return -1;
        float *S = Sp[m]; float *prev = S, *first = S + NF, *sprev = S + NF + 1, *h = sprev + 44, *sxs = h + L * H;
        for (int t0 = 0; t0 < k; t0 += KT) {
            int n = k - t0 < KT ? k - t0 : KT; int last = (t0 + n == k);
            const float *F = Wfp[m]; const _Float16 *W = Whp[m];
            const float *ds = F; F += NF; const float *sxa = F; F += SX; const float *F_after_unmix = F;
            for (int j = 0; j < n; j++) {      /* sequential front-end: diffs, slow EMAs, unmixing (all carry per-row state) */
                const float *x = X + (long)(t0 + j) * NF; float *in = kin + j * MXIN, *sxf = ksxf + j * MXSXF;
                for (int i = 0; i < NF; i++) {
                    in[i] = x[i]; float dr = first[0] > 0.5f ? 0.f : (x[i] - prev[i]); float df = dr * ds[i]; in[NF + i] = df > 5.f ? 5.f : (df < -5.f ? -5.f : df); prev[i] = x[i];
                    for (int jj = 0; jj < SX; jj++) {
                        float *ex = sxs + 2 * NF * jj, *ea = ex + NF; float aj = sxa[jj];
                        if (first[0] > 0.5f) { ex[i] = x[i]; ea[i] = 0.f; }
                        ex[i] += aj * (x[i] - ex[i]); ea[i] += aj * (fabsf(dr) - ea[i]);
                        sxf[2 * NF * jj + i] = x[i] - ex[i]; sxf[2 * NF * jj + NF + i] = ea[i];
                    }
                }
                F_after_unmix = U ? unmix(F, x, first[0] > 0.5f, sprev, in + 2 * NF) : F;
                first[0] = 0.f;
            }
            F = F_after_unmix;
            const float *rin = kin; int ldr = MXIN;
            if (E) {
                const float *be = F; F += E;
                for (int j = 0; j < n; j++) for (int s = 0; s < 2; s++) {
                    const float *in = kin + j * MXIN; float *g = kg + (2 * j + s) * 192; int o = 52 * s;
                    for (int i = 0; i < 52; i++) { g[i] = in[o + i]; g[52 + i] = in[NF + o + i]; }
                    for (int i = 0; i < 88; i++) g[104 + i] = in[2 * NF + 88 * s + i];
                }
                gemm16(W, be, kg, 192, kenc, E, E, 192, 2 * n); W += E * 192;
                for (int j = 0; j < n; j++) {
                    const float *in = kin + j * MXIN; float *r = krin + j * MXRIN;
                    for (int i = 0; i < 2 * E; i++) r[i] = gelu(kenc[2 * j * E + i]);
                    for (int i = 0; i < 8; i++) { r[2 * E + i] = in[104 + i]; r[2 * E + 8 + i] = in[NF + 104 + i]; }
                }
                rin = krin; ldr = MXRIN;
            } else if (SS) {
                const float *ssc = F, *ssb = F + 176, *be = F + 352, *rest = F + 352 + SS; F += 352 + SS + 48;
                for (int j = 0; j < n; j++) for (int q = 0; q < 4; q++) {
                    const float *in = kin + j * MXIN; float *g = kg + (4 * j + q) * 88; int px = PX[q], vo = VO[q], sd = (q & 1) * 88;
                    for (int i = 0; i < 11; i++) { g[i] = in[px + i]; g[11 + i] = in[NF + px + i]; g[22 + i] = in[vo + i]; g[33 + i] = in[NF + vo + i]; }
                    for (int i = 0; i < 44; i++) g[44 + i] = in[2 * NF + 44 * q + i];
                    for (int jj = 0; jj < 88; jj++) g[jj] = g[jj] * ssc[sd + jj] + ssb[sd + jj];
                }
                gemm16(W, be, kg, 88, kenc, SS, SS, 88, 4 * n); W += SS * 88;
                for (int i = 0; i < 4 * n * SS; i++) kenc[i] = gelu(kenc[i]);        /* row j: kenc[4*j*SS .. 4*j*SS + 4*SS) = [i0 bid, i0 ask, i1 bid, i1 ask] */
                if (HI) {
                    const float *bh = F; F += HI; int UW = 2 * SS + 16;
                    for (int j = 0; j < n; j++) for (int s2 = 0; s2 < 2; s2++) {
                        const float *in = kin + j * MXIN; float *u = ku + (2 * j + s2) * UW; const float *e = kenc + 4 * j * SS + 2 * SS * s2;
                        for (int i = 0; i < 2 * SS; i++) u[i] = e[i];
                        int tb = s2 ? 96 : 44; for (int i = 0; i < 8; i++) { u[2 * SS + i] = in[tb + i]; u[2 * SS + 8 + i] = in[NF + tb + i]; }
                    }
                    gemm16(W, bh, ku, UW, ko, HI, HI, UW, 2 * n); W += HI * UW;
                    for (int j = 0; j < n; j++) {
                        const float *in = kin + j * MXIN; float *r = krin + j * MXRIN;
                        for (int i = 0; i < 2 * HI; i++) r[i] = gelu(ko[2 * j * HI + i]);
                        for (int i = 0; i < 8; i++) { r[2 * HI + i] = in[104 + i]; r[2 * HI + 8 + i] = in[NF + 104 + i]; }
                    }
                    if (SX) {
                        const float *bsx = F; F += 16;
                        gemm16(W, bsx, ksxf, MXSXF, krin + 2 * HI + 16, MXRIN, 16, 2 * SX * NF, n); W += 16 * 2 * SX * NF;
                        for (int j = 0; j < n; j++) { float *r = krin + j * MXRIN + 2 * HI + 16; for (int i = 0; i < 16; i++) r[i] = gelu(r[i]); }
                    }
                } else {
                    for (int j = 0; j < n; j++) {
                        const float *in = kin + j * MXIN; float *r = krin + j * MXRIN;
                        for (int i = 0; i < 4 * SS; i++) r[i] = kenc[4 * j * SS + i];
                        for (int i = 0; i < 48; i++) r[4 * SS + i] = in[(int)rest[i]];
                    }
                }
                rin = krin; ldr = MXRIN;
            }
            gemm16(W, F, rin, ldr, kz, MXD, d, NIr, n); W += d * NIr; F += d;
            for (int l = 0; l < L; l++) {
                float *hl = h + l * H;
                for (int j = 0; j < n; j++) lnorm(kz + j * MXD, knz + j * MXD, d);
                gemm16(W, F, knz, MXD, ka, 2 * MXD, 2 * H, d, n); W += 2 * H * d; F += 2 * H;
                for (int j = 0; j < n; j++) {     /* sequential elementwise scan */
                    const float *a = ka + j * 2 * MXD; float *hr = khr + j * MXD;
                    for (int jj = 0; jj < H; jj++) { float hx = a[H + jj]; float g = hx >= 0.f ? hx + 0.5f : sigm(hx); hl[jj] += sigm(a[jj]) * (g - hl[jj]); hr[jj] = hl[jj]; }
                }
                gemm16(W, F, khr, MXD, ka, 2 * MXD, d, H, n); W += d * H; F += d;
                for (int j = 0; j < n; j++) { float *z = kz + j * MXD; const float *a = ka + j * 2 * MXD; for (int i = 0; i < d; i++) z[i] += a[i]; lnorm(z, knz + j * MXD, d); }
                gemm16(W, F, knz, MXD, ka, 2 * MXD, 2 * d, d, n); W += 2 * d * d; F += 2 * d;
                for (int j = 0; j < n; j++) { float *z = kz + j * MXD; const float *a = ka + j * 2 * MXD; for (int i = 0; i < d; i++) z[i] += a[i] * sigm(a[d + i]); }
            }
            if (last && head) {
                const float *z = kz + (n - 1) * MXD; float lg[2 * MXD];
                if (SK) { float hin[MXD + MXRIN]; for (int i = 0; i < d; i++) hin[i] = z[i]; for (int i = 0; i < NIr; i++) hin[d + i] = rin[(long)(n - 1) * ldr + i]; matvec(W, F, hin, lg, 2 * nb, d + NIr); }
                else matvec(W, F, z, lg, 2 * nb, d);
                F += 2 * nb;
                const float *m1 = F, *m0 = F + 2 * nb;
                for (int t = 0; t < 2; t++) {
                    float mx = -1e30f; for (int c = 0; c < nb; c++) if (lg[t * nb + c] > mx) mx = lg[t * nb + c];
                    float se = 0.f, s1 = 0.f, s0 = 0.f;
                    for (int c = 0; c < nb; c++) { float e = expf(lg[t * nb + c] - mx); se += e; s1 += e * m1[t * nb + c]; s0 += e * m0[t * nb + c]; }
                    float p = (s1 / se) / (s0 / se + 1e-4f); if (t == 0) acc0 += p; else acc1 += p;
                }
            }
        }
    }
    if (head) { out[0] = guard(acc0 / nm); out[1] = guard(acc1 / nm); }
    return 0;
}
