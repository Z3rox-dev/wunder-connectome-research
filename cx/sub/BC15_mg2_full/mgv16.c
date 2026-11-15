/* Same as mg.c but the big matrices are stored as IEEE half (_Float16), biases/vectors stay float32.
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
void mg_step(int nm, const int *hdr, const float **Wfp, const _Float16 **Whp, float **Sp, const float *x, float *out) {
    float acc0 = 0.f, acc1 = 0.f;
    for (int m = 0; m < nm; m++) {
        int d = hdr[4 * m], H = hdr[4 * m + 1], L = hdr[4 * m + 2], nb = hdr[4 * m + 3];
        const float *F = Wfp[m]; const _Float16 *W = Whp[m]; float *S = Sp[m]; float *prev = S, *first = S + NF, *h = S + NF + 1, *sc = h + L * H;
        float *in = sc, *z = in + 2 * NF, *nz = z + d, *a = nz + d, *lg = a + 2 * (d > H ? d : H);
        const float *ds = F; F += NF;
        for (int i = 0; i < NF; i++) { in[i] = x[i]; float df = first[0] > 0.5f ? 0.f : (x[i] - prev[i]) * ds[i]; in[NF + i] = df > 5.f ? 5.f : (df < -5.f ? -5.f : df); prev[i] = x[i]; }
        first[0] = 0.f;
        matvec(W, F, in, z, d, 2 * NF); W += d * 2 * NF; F += d;
        for (int l = 0; l < L; l++) {
            float *hl = h + l * H;
            lnorm(z, nz, d); matvec(W, F, nz, a, 2 * H, d); W += 2 * H * d; F += 2 * H;
            for (int j = 0; j < H; j++) { float hx = a[H + j]; float g = hx >= 0.f ? hx + 0.5f : sigm(hx); hl[j] += sigm(a[j]) * (g - hl[j]); }
            matvec(W, F, hl, a, d, H); W += d * H; F += d; for (int i = 0; i < d; i++) z[i] += a[i];
            lnorm(z, nz, d); matvec(W, F, nz, a, 2 * d, d); W += 2 * d * d; F += 2 * d;
            for (int i = 0; i < d; i++) z[i] += a[i] * sigm(a[d + i]);
        }
        matvec(W, F, z, lg, 2 * nb, d); F += 2 * nb;
        const float *m1 = F, *m0 = F + 2 * nb;
        for (int t = 0; t < 2; t++) {
            float mx = -1e30f; for (int c = 0; c < nb; c++) if (lg[t * nb + c] > mx) mx = lg[t * nb + c];
            float se = 0.f, s1 = 0.f, s0 = 0.f;
            for (int c = 0; c < nb; c++) { float e = expf(lg[t * nb + c] - mx); se += e; s1 += e * m1[t * nb + c]; s0 += e * m0[t * nb + c]; }
            float p = (s1 / se) / (s0 / se + 1e-4f); if (t == 0) acc0 += p; else acc1 += p;
        }
    }
    out[0] = acc0 / nm; out[1] = acc1 / nm;
}
