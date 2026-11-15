/* mgu16x_fast.c: Accelerated AVX-512 VNNI + AVX2 C inference kernel for mgu16x.
   Drop-in ABI-compatible replacement for mgu16x.c:
   - Cache-line contiguous blocked Q8 layout (no strided row pointers) + O(1) hash q8get
   - Transpose-add hsum8x8_epi32 (zero slow cross-lane vphaddd)
   - 4-row blocked matvec16 sharing x loads across 4 output rows (keepmask=9 preserved)
   - Fast ndtr99_fast / fast_asinhf in unmixq + model-1 dedup when unmixq tables match
   - AVX2 vectorized gelu / lnorm0 / sigm / exp256_ps softmax
   - mg_step_ex(..., int need_out) skips Wout matvec + softmax when need_out == 0
*/
/* (original mgu16x layout notes)
   mgu16x: mgu16h + optional slow context (SX taus): per raw column EMA_tau of x and |dx|. Header per model: d,H,L,nb,U,E,S,SS,HI,SX.
   Wf: dscale | sxa[SX] | unmix | SS block | bh[HI] | bsx[16] | bin ...;  Wh: Ws | Wh_hier | Wsx[16, 2*SX*112] | Win[d, 2*HI+32] ...
   State: prev | first | sprev[44] | h[L*H] | sxs[2*SX*112] | scratch;  scratch adds sxf[2*SX*112] after hin. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MG_NF 112

static inline float mg_clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline float mg_f16_to_f32(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }

static inline double mg_zfin(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    return ((b & 0x7f800000u) == 0x7f800000u) ? 0.0 : (double)v;
}

static inline float mg_guard(float p) {
    uint32_t b;
    memcpy(&b, &p, 4);
    if ((b & 0x7f800000u) == 0x7f800000u) return 0.0f;
    return p > 2.0f ? 2.0f : (p < -2.0f ? -2.0f : p);
}

static inline float mg_fast_lnf_pos(float x) {
    uint32_t ux;
    memcpy(&ux, &x, 4);
    int e = (int)(ux >> 23) - 127;
    ux = (ux & 0x007fffffu) | 0x3f800000u;
    float m;
    memcpy(&m, &ux, 4);
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float poly = 1.0f + t2 * (0.33333333f + t2 * (0.20000000f + t2 * 0.14285714f));
    return (float)e * 0.69314718056f + 2.0f * t * poly;
}

static inline float mg_fast_asinhf(float x) {
    uint32_t ux;
    memcpy(&ux, &x, 4);
    uint32_t sign = ux & 0x80000000u;
    uint32_t aux = ux & 0x7fffffffu;
    float ax;
    memcpy(&ax, &aux, 4);
    float y;
    if (ax < 0.05f) {
        float x2 = ax * ax;
        y = ax * (1.0f - x2 * (0.16666667f - 0.075f * x2));
    } else if (ax > 1e8f) {
        y = mg_fast_lnf_pos(ax) + 0.69314718056f;
    } else {
        y = mg_fast_lnf_pos(ax + sqrtf(ax * ax + 1.0f));
    }
    uint32_t uy;
    memcpy(&uy, &y, 4);
    uy |= sign;
    memcpy(&y, &uy, 4);
    return y;
}

static inline double mg_fast_exp_neg_d(double u) {
    if (u >= 42.0) return 0.0;
    double x = -u;
    double fx = floor(x * 1.4426950408889634074 + 0.5);
    double r = (x - fx * 0.69314718055994530942);
    double r2 = r * r;
    double p = 1.0 + r + r2 * (0.5 + r * (0.16666666666666666 + r * (0.041666666666666664 +
               r * (0.008333333333333333 + r * (0.001388888888888889 + r * 0.0001984126984126984)))));
    int64_t ei = ((int64_t)fx + 1023LL) << 52;
    double sc;
    memcpy(&sc, &ei, 8);
    return p * sc;
}

static inline double mg_ndtr99_fast(double z) {
    if (z <= -6.2) return 0.0;
    if (z >= 6.2) return 99.0;
    double x = -z * 0.70710678118654752440;
    double ax = fabs(x);
    double t = 1.0 / (1.0 + 0.5 * ax);
    double poly = 1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
                  t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                  t * (-0.82215223 + t * 0.17087277)))))));
    double erfc_ax = t * mg_fast_exp_neg_d(ax * ax + 1.26551223 - t * poly);
    double erfc_x = (x >= 0.0) ? erfc_ax : (2.0 - erfc_ax);
    return 49.5 * erfc_x;
}

static inline __m256 mg_exp256_ps(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(87.3f)), _mm256_set1_ps(-87.3f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201E-1f));
    __m256 r2 = _mm256_mul_ps(r, r);
    y = _mm256_fmadd_ps(y, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline float mg_fast_expf(float x) {
    if (x <= -87.3f) return 0.0f;
    if (x >= 87.3f) x = 87.3f;
    float fx = nearbyintf(x * 1.44269504088896341f);
    float r = x - fx * 0.693359375f - fx * (-2.12194440e-4f);
    float y = 1.98756915e-4f;
    y = y * r + 1.39819995e-3f;
    y = y * r + 8.33345191e-3f;
    y = y * r + 4.16657959e-2f;
    y = y * r + 1.66666655e-1f;
    y = y * r + 5.00000012e-1f;
    y = y * (r * r) + (r + 1.0f);
    uint32_t emm = ((uint32_t)((int)fx + 127)) << 23;
    float sc;
    memcpy(&sc, &emm, 4);
    return y * sc;
}

static inline __m256 mg_rcp_nr256_ps(__m256 d) {
    __m256 r = _mm256_rcp_ps(d);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}

static inline __m256 mg_sigm256_ps(__m256 v) {
    __m256 nv = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), v), _mm256_set1_ps(20.0f)), _mm256_set1_ps(-20.0f));
    return mg_rcp_nr256_ps(_mm256_add_ps(_mm256_set1_ps(1.0f), mg_exp256_ps(nv)));
}

static inline __m256 mg_gelu256_ps(__m256 v) {
    __m256 x = _mm256_mul_ps(v, _mm256_set1_ps(0.70710678f));
    __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    __m256 t = mg_rcp_nr256_ps(_mm256_fmadd_ps(ax, _mm256_set1_ps(0.3275911f), _mm256_set1_ps(1.0f)));
    __m256 p = _mm256_set1_ps(1.061405429f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);
    __m256 erf_ax = _mm256_fnmadd_ps(p, mg_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(ax, ax))), _mm256_set1_ps(1.0f));
    __m256 erf_x = _mm256_xor_ps(erf_ax, sign);
    return _mm256_mul_ps(_mm256_mul_ps(v, _mm256_set1_ps(0.5f)), _mm256_add_ps(_mm256_set1_ps(1.0f), erf_x));
}

static inline float sigm(float v) { return 1.0f / (1.0f + mg_fast_expf(-mg_clampf(v, -20.0f, 20.0f))); }

static inline float gelu(float v) {
    float x = v * 0.70710678f;
    float ax = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erf_ax = 1.0f - p * mg_fast_expf(-ax * ax);
    float erf_x = (x >= 0.0f) ? erf_ax : -erf_ax;
    return 0.5f * v * (1.0f + erf_x);
}

static inline float mg_hsum256_ps(__m256 v) {
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    return _mm_cvtss_f32(l);
}

static inline __m256i mg_hsum8x8_epi32(
    __m256i a0, __m256i a1, __m256i a2, __m256i a3,
    __m256i a4, __m256i a5, __m256i a6, __m256i a7
) {
    __m256i p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    __m256i p23 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
    __m256i p45 = _mm256_add_epi32(_mm256_unpacklo_epi32(a4, a5), _mm256_unpackhi_epi32(a4, a5));
    __m256i p67 = _mm256_add_epi32(_mm256_unpacklo_epi32(a6, a7), _mm256_unpackhi_epi32(a6, a7));
    __m256i q03 = _mm256_add_epi32(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23));
    __m256i q47 = _mm256_add_epi32(_mm256_unpacklo_epi64(p45, p67), _mm256_unpackhi_epi64(p45, p67));
    __m256i lo = _mm256_permute2x128_si256(q03, q47, 0x20);
    __m256i hi = _mm256_permute2x128_si256(q03, q47, 0x31);
    return _mm256_add_epi32(lo, hi);
}

typedef struct {
    const uint16_t *key;
    int rows, cols, cp, vnni;
    int8_t *w;
    float *rs;
} MGQ8;

static MGQ8 q8tab[256];
static int mgq8_hash[1024];
static int mgq8_hash_init = 0;
static int nq8 = 0;
static int mg_vnni_mode = -1;

static inline int mg_has_vnni_int(void) {
    if (mg_vnni_mode >= 0) return mg_vnni_mode;
#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
    const char *force = getenv("WLOB_NO_VNNI");
    if (force && force[0] == '1') { mg_vnni_mode = 0; return 0; }
    __builtin_cpu_init();
    mg_vnni_mode = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                    __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni")) ? 1 : 0;
#else
    mg_vnni_mode = 0;
#endif
    return mg_vnni_mode;
}

int mg_has_vnni(void) { return mg_has_vnni_int(); }

void mg_q8_reset(void) {
    for (int i = 0; i < nq8; i++) {
        free(q8tab[i].w);
        free(q8tab[i].rs);
    }
    nq8 = 0;
    for (int i = 0; i < 1024; i++) mgq8_hash[i] = -1;
    mgq8_hash_init = 1;
    mg_vnni_mode = -1;
}

static MGQ8 *q8get(const uint16_t *W, int rows, int cols, int vnni) {
    if (!mgq8_hash_init) {
        for (int i = 0; i < 1024; i++) mgq8_hash[i] = -1;
        mgq8_hash_init = 1;
    }
    uint32_t h = (uint32_t)(((uintptr_t)W >> 4) * 2654435761ULL) ^ (uint32_t)(rows * 4099 + cols * 17 + vnni);
    for (uint32_t probe = 0; probe < 1024; probe++) {
        uint32_t slot = (h + probe) & 1023u;
        int idx = mgq8_hash[slot];
        if (idx < 0) {
            if (nq8 >= 256) return 0;
            idx = nq8++;
            mgq8_hash[slot] = idx;
            MGQ8 *q = &q8tab[idx];
            int blk = vnni ? 32 : 16;
            q->key = W;
            q->rows = rows;
            q->cols = cols;
            q->vnni = vnni;
            q->cp = (cols + blk - 1) / blk * blk;
            int R8 = (rows + 7) / 8 * 8;
            size_t nbytes = ((size_t)R8 * (size_t)q->cp + 63u) & ~(size_t)63u;
            q->w = aligned_alloc(64, nbytes);
            memset(q->w, 0, nbytes);
            q->rs = calloc(R8, sizeof(float));
            size_t row_blk_stride = (size_t)q->cp << 3;
            int k_shift = vnni ? 5 : 4;
            int k_mask = blk - 1;
            int k_blk_bytes = 8 * blk;
            for (int r = 0; r < rows; r++) {
                const uint16_t *Wr = W + (long)r * cols;
                float m = 1e-12f;
                for (int c = 0; c < cols; c++) {
                    float a = fabsf(mg_f16_to_f32(Wr[c]));
                    if (a > m) m = a;
                }
                float sc = m / 127.0f;
                q->rs[r] = sc;
                size_t rb = (size_t)(r >> 3) * row_blk_stride + (size_t)(r & 7) * (size_t)blk;
                for (int c = 0; c < cols; c++) {
                    int v = (int)lrintf(mg_f16_to_f32(Wr[c]) / sc);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    size_t off = rb + (size_t)(c >> k_shift) * (size_t)k_blk_bytes + (size_t)(c & k_mask);
                    q->w[off] = (int8_t)v;
                }
            }
            return q;
        }
        MGQ8 *e = &q8tab[idx];
        if (e->key == W && e->rows == rows && e->cols == cols && e->vnni == vnni)
            return e;
    }
    return 0;
}

static int16_t mg_q16x[8192] __attribute__((aligned(64)));

static void matvec16(const uint16_t *W, const float *b, const float *x, float *y, int rows, int cols) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint16_t *w0 = W + (long)r * cols;
        const uint16_t *w1 = w0 + cols;
        const uint16_t *w2 = w1 + cols;
        const uint16_t *w3 = w2 + cols;
        __m256 s00 = _mm256_setzero_ps(), s01 = s00;
        __m256 s10 = s00, s11 = s00;
        __m256 s20 = s00, s21 = s00;
        __m256 s30 = s00, s31 = s00;
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            __m256 x0 = _mm256_loadu_ps(x + c);
            __m256 x1 = _mm256_loadu_ps(x + c + 8);
            s00 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c))), x0, s00);
            s01 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c + 8))), x1, s01);
            s10 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c))), x0, s10);
            s11 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c + 8))), x1, s11);
            s20 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c))), x0, s20);
            s21 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c + 8))), x1, s21);
            s30 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c))), x0, s30);
            s31 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c + 8))), x1, s31);
        }
        for (; c + 8 <= cols; c += 8) {
            __m256 x0 = _mm256_loadu_ps(x + c);
            s00 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c))), x0, s00);
            s10 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c))), x0, s10);
            s20 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c))), x0, s20);
            s30 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c))), x0, s30);
        }
        float t0 = mg_hsum256_ps(_mm256_add_ps(s00, s01));
        float t1 = mg_hsum256_ps(_mm256_add_ps(s10, s11));
        float t2 = mg_hsum256_ps(_mm256_add_ps(s20, s21));
        float t3 = mg_hsum256_ps(_mm256_add_ps(s30, s31));
        for (; c < cols; c++) {
            float xc = x[c];
            t0 += mg_f16_to_f32(w0[c]) * xc;
            t1 += mg_f16_to_f32(w1[c]) * xc;
            t2 += mg_f16_to_f32(w2[c]) * xc;
            t3 += mg_f16_to_f32(w3[c]) * xc;
        }
        y[r]     = t0 + b[r];
        y[r + 1] = t1 + b[r + 1];
        y[r + 2] = t2 + b[r + 2];
        y[r + 3] = t3 + b[r + 3];
    }
    for (; r < rows; r++) {
        const uint16_t *w = W + (long)r * cols;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 8))), _mm256_loadu_ps(x + c + 8), s1);
        }
        for (; c + 8 <= cols; c += 8)
            s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0);
        float t = mg_hsum256_ps(_mm256_add_ps(s0, s1));
        for (; c < cols; c++) t += mg_f16_to_f32(w[c]) * x[c];
        y[r] = t + b[r];
    }
}

static void matvec16_2x(
    const uint16_t *W, const float *b,
    const float *x0, const float *x1,
    float *y0, float *y1,
    int rows, int cols
) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint16_t *w0 = W + (long)r * cols;
        const uint16_t *w1 = w0 + cols;
        const uint16_t *w2 = w1 + cols;
        const uint16_t *w3 = w2 + cols;
        __m256 s0a = _mm256_setzero_ps(), s0b = s0a;
        __m256 s1a = s0a, s1b = s0a;
        __m256 s2a = s0a, s2b = s0a;
        __m256 s3a = s0a, s3b = s0a;
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 xv0 = _mm256_loadu_ps(x0 + c);
            __m256 xv1 = _mm256_loadu_ps(x1 + c);
            __m256 wv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c)));
            s0a = _mm256_fmadd_ps(wv0, xv0, s0a);
            s0b = _mm256_fmadd_ps(wv0, xv1, s0b);
            __m256 wv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c)));
            s1a = _mm256_fmadd_ps(wv1, xv0, s1a);
            s1b = _mm256_fmadd_ps(wv1, xv1, s1b);
            __m256 wv2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c)));
            s2a = _mm256_fmadd_ps(wv2, xv0, s2a);
            s2b = _mm256_fmadd_ps(wv2, xv1, s2b);
            __m256 wv3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c)));
            s3a = _mm256_fmadd_ps(wv3, xv0, s3a);
            s3b = _mm256_fmadd_ps(wv3, xv1, s3b);
        }
        float t0a = mg_hsum256_ps(s0a), t0b = mg_hsum256_ps(s0b);
        float t1a = mg_hsum256_ps(s1a), t1b = mg_hsum256_ps(s1b);
        float t2a = mg_hsum256_ps(s2a), t2b = mg_hsum256_ps(s2b);
        float t3a = mg_hsum256_ps(s3a), t3b = mg_hsum256_ps(s3b);
        for (; c < cols; c++) {
            float xa = x0[c], xb = x1[c];
            float wf0 = mg_f16_to_f32(w0[c]); t0a += wf0 * xa; t0b += wf0 * xb;
            float wf1 = mg_f16_to_f32(w1[c]); t1a += wf1 * xa; t1b += wf1 * xb;
            float wf2 = mg_f16_to_f32(w2[c]); t2a += wf2 * xa; t2b += wf2 * xb;
            float wf3 = mg_f16_to_f32(w3[c]); t3a += wf3 * xa; t3b += wf3 * xb;
        }
        y0[r]     = t0a + b[r];     y1[r]     = t0b + b[r];
        y0[r + 1] = t1a + b[r + 1]; y1[r + 1] = t1b + b[r + 1];
        y0[r + 2] = t2a + b[r + 2]; y1[r + 2] = t2b + b[r + 2];
        y0[r + 3] = t3a + b[r + 3]; y1[r + 3] = t3b + b[r + 3];
    }
    for (; r < rows; r++) {
        const uint16_t *w = W + (long)r * cols;
        __m256 sa = _mm256_setzero_ps(), sb = sa;
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c)));
            sa = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), sa);
            sb = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), sb);
        }
        float ta = mg_hsum256_ps(sa), tb = mg_hsum256_ps(sb);
        for (; c < cols; c++) {
            float wf = mg_f16_to_f32(w[c]);
            ta += wf * x0[c];
            tb += wf * x1[c];
        }
        y0[r] = ta + b[r];
        y1[r] = tb + b[r];
    }
}

static void matvec16_4x(
    const uint16_t *W, const float *b,
    const float *x0, const float *x1, const float *x2, const float *x3,
    float *y0, float *y1, float *y2, float *y3,
    int rows, int cols
) {
    int r = 0;
    for (; r + 2 <= rows; r += 2) {
        const uint16_t *w0 = W + (long)r * cols;
        const uint16_t *w1 = w0 + cols;
        __m256 s00 = _mm256_setzero_ps(), s01 = s00, s02 = s00, s03 = s00;
        __m256 s10 = s00, s11 = s00, s12 = s00, s13 = s00;
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 xv0 = _mm256_loadu_ps(x0 + c);
            __m256 xv1 = _mm256_loadu_ps(x1 + c);
            __m256 xv2 = _mm256_loadu_ps(x2 + c);
            __m256 xv3 = _mm256_loadu_ps(x3 + c);
            __m256 wv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c)));
            s00 = _mm256_fmadd_ps(wv0, xv0, s00);
            s01 = _mm256_fmadd_ps(wv0, xv1, s01);
            s02 = _mm256_fmadd_ps(wv0, xv2, s02);
            s03 = _mm256_fmadd_ps(wv0, xv3, s03);
            __m256 wv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c)));
            s10 = _mm256_fmadd_ps(wv1, xv0, s10);
            s11 = _mm256_fmadd_ps(wv1, xv1, s11);
            s12 = _mm256_fmadd_ps(wv1, xv2, s12);
            s13 = _mm256_fmadd_ps(wv1, xv3, s13);
        }
        float t00 = mg_hsum256_ps(s00), t01 = mg_hsum256_ps(s01), t02 = mg_hsum256_ps(s02), t03 = mg_hsum256_ps(s03);
        float t10 = mg_hsum256_ps(s10), t11 = mg_hsum256_ps(s11), t12 = mg_hsum256_ps(s12), t13 = mg_hsum256_ps(s13);
        for (; c < cols; c++) {
            float xa = x0[c], xb = x1[c], xc = x2[c], xd = x3[c];
            float wf0 = mg_f16_to_f32(w0[c]);
            t00 += wf0 * xa; t01 += wf0 * xb; t02 += wf0 * xc; t03 += wf0 * xd;
            float wf1 = mg_f16_to_f32(w1[c]);
            t10 += wf1 * xa; t11 += wf1 * xb; t12 += wf1 * xc; t13 += wf1 * xd;
        }
        float b0 = b[r], b1 = b[r + 1];
        y0[r] = t00 + b0; y1[r] = t01 + b0; y2[r] = t02 + b0; y3[r] = t03 + b0;
        y0[r + 1] = t10 + b1; y1[r + 1] = t11 + b1; y2[r + 1] = t12 + b1; y3[r + 1] = t13 + b1;
    }
    for (; r < rows; r++) {
        const uint16_t *w = W + (long)r * cols;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c)));
            s0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), s0);
            s1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), s1);
            s2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + c), s2);
            s3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + c), s3);
        }
        float t0 = mg_hsum256_ps(s0), t1 = mg_hsum256_ps(s1), t2 = mg_hsum256_ps(s2), t3 = mg_hsum256_ps(s3);
        for (; c < cols; c++) {
            float wf = mg_f16_to_f32(w[c]);
            t0 += wf * x0[c]; t1 += wf * x1[c]; t2 += wf * x2[c]; t3 += wf * x3[c];
        }
        float br = b[r];
        y0[r] = t0 + br; y1[r] = t1 + br; y2[r] = t2 + br; y3[r] = t3 + br;
    }
}

#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static inline __m256i mg_hsum8x8_epi32_512(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3,
    __m512i a4, __m512i a5, __m512i a6, __m512i a7
) {
    return mg_hsum8x8_epi32(
        _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1)),
        _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1)),
        _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1)),
        _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1)),
        _mm256_add_epi32(_mm512_castsi512_si256(a4), _mm512_extracti64x4_epi64(a4, 1)),
        _mm256_add_epi32(_mm512_castsi512_si256(a5), _mm512_extracti64x4_epi64(a5, 1)),
        _mm256_add_epi32(_mm512_castsi512_si256(a6), _mm512_extracti64x4_epi64(a6, 1)),
        _mm256_add_epi32(_mm512_castsi512_si256(a7), _mm512_extracti64x4_epi64(a7, 1))
    );
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void mg_q8_dot_vnni(const MGQ8 *q, const float *b, float *y, int rows, float sx) {
    int cp = q->cp;
    size_t row_blk_stride = (size_t)cp << 3;
    __m256 vsx = _mm256_set1_ps(sx);
    for (int r = 0; r < rows; r += 8) {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        __m512i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *wp = q->w + (size_t)(r >> 3) * row_blk_stride;
        for (int c = 0; c < cp; c += 32, wp += 256) {
            __m512i xv = _mm512_load_si512((const void *)(mg_q16x + c));
            a0 = _mm512_dpwssd_epi32(a0, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)wp)), xv);
            a1 = _mm512_dpwssd_epi32(a1, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 32))), xv);
            a2 = _mm512_dpwssd_epi32(a2, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 64))), xv);
            a3 = _mm512_dpwssd_epi32(a3, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 96))), xv);
            a4 = _mm512_dpwssd_epi32(a4, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 128))), xv);
            a5 = _mm512_dpwssd_epi32(a5, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 160))), xv);
            a6 = _mm512_dpwssd_epi32(a6, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 192))), xv);
            a7 = _mm512_dpwssd_epi32(a7, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 224))), xv);
        }
        __m256i sum32 = mg_hsum8x8_epi32_512(a0, a1, a2, a3, a4, a5, a6, a7);
        __m256 fv = _mm256_cvtepi32_ps(sum32);
        if (r + 8 <= rows) {
            __m256 rsv = _mm256_mul_ps(_mm256_loadu_ps(q->rs + r), vsx);
            _mm256_storeu_ps(y + r, _mm256_fmadd_ps(fv, rsv, _mm256_loadu_ps(b + r)));
        } else {
            float of[8];
            _mm256_storeu_ps(of, fv);
            for (int k = 0; r + k < rows; k++) y[r + k] = of[k] * q->rs[r + k] * sx + b[r + k];
        }
    }
}
#endif

static const int keepmask = 9;
static int cat_of(int rows, int cols) {
    if (rows == 30 || rows == 50) return 3;
    if (cols == 192 && (rows == 384 || rows == 192)) return 2;
    if (cols > 300) return 1;
    return 0;
}

static void matvec(const uint16_t *W, const float *b, const float *x, float *y, int rows, int cols) {
    if (keepmask & (1 << cat_of(rows, cols))) { matvec16(W, b, x, y, rows, cols); return; }
    int vnni = mg_has_vnni_int();
    MGQ8 *q = q8get(W, rows, cols, vnni);
    if (!q || cols <= 0 || cols > 8192 || q->cp > 8192) { matvec16(W, b, x, y, rows, cols); return; }
    int cp = q->cp;
    __m256 vmax = _mm256_set1_ps(1e-12f), smask = _mm256_set1_ps(-0.0f);
    int c = 0;
    for (; c + 8 <= cols; c += 8) vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(smask, _mm256_loadu_ps(x + c)));
    __m128 vm128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
    vm128 = _mm_max_ss(vm128, _mm_shuffle_ps(vm128, vm128, 1));
    float m = _mm_cvtss_f32(vm128);
    for (; c < cols; c++) { float a = fabsf(x[c]); if (a > m) m = a; }
    float s = 32767.0f / m, sx = m / 32767.0f;
    __m256 vs = _mm256_set1_ps(s);
    c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), vs));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8), vs));
        _mm256_store_si256((__m256i *)(mg_q16x + c), _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8));
    }
    for (int k = 0; c < cols && k < 16; c++, k++) mg_q16x[c] = (int16_t)lrintf(x[c] * s);
    for (int k = 0; c < cp && k < 32; c++, k++) mg_q16x[c] = 0;
#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
    if (vnni) { mg_q8_dot_vnni(q, b, y, rows, sx); return; }
#endif
    size_t row_blk_stride = (size_t)cp << 3;
    __m256 vsx = _mm256_set1_ps(sx);
    for (int r = 0; r < rows; r += 8) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *wp = q->w + (size_t)(r >> 3) * row_blk_stride;
        int k = 0;
        for (; k + 32 <= cp; k += 32, wp += 256) {
            __m256i xv0 = _mm256_load_si256((const __m256i *)(mg_q16x + k));
            __m256i xv1 = _mm256_load_si256((const __m256i *)(mg_q16x + k + 16));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)wp)), xv0));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 16))), xv0));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 32))), xv0));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 48))), xv0));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 64))), xv0));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 80))), xv0));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 96))), xv0));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 112))), xv0));

            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 128))), xv1));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 144))), xv1));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 160))), xv1));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 176))), xv1));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 192))), xv1));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 208))), xv1));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 224))), xv1));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 240))), xv1));
        }
        if (k < cp) {
            __m256i xv = _mm256_load_si256((const __m256i *)(mg_q16x + k));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)wp)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 16))), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 32))), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 48))), xv));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 64))), xv));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 80))), xv));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 96))), xv));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 112))), xv));
        }
        __m256i sum32 = mg_hsum8x8_epi32(a0, a1, a2, a3, a4, a5, a6, a7);
        __m256 fv = _mm256_cvtepi32_ps(sum32);
        if (r + 8 <= rows) {
            __m256 rsv = _mm256_mul_ps(_mm256_loadu_ps(q->rs + r), vsx);
            _mm256_storeu_ps(y + r, _mm256_fmadd_ps(fv, rsv, _mm256_loadu_ps(b + r)));
        } else {
            float of[8];
            _mm256_storeu_ps(of, fv);
            for (int kk = 0; r + kk < rows; kk++) y[r + kk] = of[kk] * q->rs[r + kk] * sx + b[r + kk];
        }
    }
}

static void lnorm(const float *z, float *o, int d) {
    __m256 sm = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= d; i += 8) sm = _mm256_add_ps(sm, _mm256_loadu_ps(z + i));
    float m = mg_hsum256_ps(sm);
    for (; i < d; i++) m += z[i];
    m /= (float)d;
    __m256 vm = _mm256_set1_ps(m), sv = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 c = _mm256_sub_ps(_mm256_loadu_ps(z + i), vm);
        sv = _mm256_fmadd_ps(c, c, sv);
    }
    float v = mg_hsum256_ps(sv);
    for (; i < d; i++) { float c = z[i] - m; v += c * c; }
    float r = 1.0f / sqrtf(v / (float)d + 1e-5f);
    __m256 vr = _mm256_set1_ps(r);
    i = 0;
    for (; i + 8 <= d; i += 8)
        _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(z + i), vm), vr));
    for (; i < d; i++) o[i] = (z[i] - m) * r;
}

static const float *unmix(const float *F, const float *x, int first, float *sprev, float *o) {
    for (int bk = 0; bk < 4; bk++) {
        int lo = (int)F[0], K = (int)F[1]; float a = F[2], b = F[3]; F += 4;
        const float *cum = F, *sl = F + 11 * (K + 1), *W = sl + 11 * K, *mu = W + 121, *sd = mu + 11, *dsd = sd + 11; F = dsd + 11;
        float gz[11], s[11], ds[11], e2[11], mx = 0.0f, se = 0.0f; int am = 0;
        for (int c = 0; c < 11; c++) {
            float u = (x[lo + c] - a) / (b - a) * K; if (u < 0.0f) u = 0.0f; if (u > K - 1e-4f) u = K - 1e-4f;
            int j = (int)u; float fr = u - j; gz[c] = cum[c * (K + 1) + j] + fr * sl[c * K + j] * (b - a) / K;
        }
        for (int r = 0; r < 11; r++) { float t = 0.0f; for (int c = 0; c < 11; c++) t += W[r * 11 + c] * gz[c]; s[r] = t; }
        float *sp = sprev + 11 * bk;
        for (int r = 0; r < 11; r++) { ds[r] = first ? 0.0f : s[r] - sp[r]; sp[r] = s[r]; float e = fabsf(ds[r]); e2[r] = e * e; se += e2[r]; if (e > mx) { mx = e; am = r; } }
        float dom = (mx * mx) / (se + 1e-12f);
        float *ob = o + 44 * bk;
        for (int r = 0; r < 11; r++) {
            float v = (s[r] - mu[r]) / sd[r]; ob[r] = v > 5.0f ? 5.0f : (v < -5.0f ? -5.0f : v);
            float w = ds[r] / dsd[r]; ob[11 + r] = w > 5.0f ? 5.0f : (w < -5.0f ? -5.0f : w);
            float oh = (r == am && mx > 1e-4f) ? (ds[r] > 0.0f ? 1.0f : (ds[r] < 0.0f ? -1.0f : 0.0f)) : 0.0f; ob[22 + r] = oh; ob[33 + r] = oh * dom;
        }
    }
    return F;
}

static const float *unmixq(const float *F, const float *x, int first, float *zprev, float *o) {
    for (int bk = 0; bk < 4; bk++) {
        int lo = (int)F[0]; F += 4;
        const float *cum = F, *sl = F + 100, *A = sl + 99, *med = A + 121, *sc = med + 11, *dsc = sc + 11; F = dsc + 11;
        double u[11], up[11], dd[11], e2[11], mx = 0.0, se = 0.0; int am = 0; float *zp = zprev + 11 * bk;
        for (int c = 0; c < 11; c++) {
            double z = mg_zfin(x[lo + c]), pc = mg_ndtr99_fast(z); int j = (int)pc; if (j > 98) j = 98; if (j < 0) j = 0;
            u[c] = (double)cum[j] + (pc - j) * (double)sl[j];
            if (first) up[c] = u[c];
            else {
                double zq = mg_zfin(zp[c]), pq = mg_ndtr99_fast(zq); int jq = (int)pq; if (jq > 98) jq = 98; if (jq < 0) jq = 0;
                up[c] = (double)cum[jq] + (pq - jq) * (double)sl[jq];
            }
            zp[c] = x[lo + c];
        }
        float *ob = o + 44 * bk;
        for (int r = 0; r < 11; r++) {
            double n = 0.0, np_ = 0.0;
            for (int c = 0; c < 11; c++) { double a_cr = (double)A[c * 11 + r]; n += u[c] * a_cr; np_ += up[c] * a_cr; }
            dd[r] = (n - np_) / (double)dsc[r]; double e = fabs(dd[r]); e2[r] = e * e; se += e2[r]; if (e > mx) { mx = e; am = r; }
            ob[r] = mg_clampf(mg_fast_asinhf((float)((n - (double)med[r]) / (double)sc[r])), -8.0f, 8.0f);
        }
        double dom = (mx * mx) / (se + 1e-18);
        for (int r = 0; r < 11; r++) {
            ob[11 + r] = mg_clampf(mg_fast_asinhf((float)dd[r]), -6.0f, 6.0f);
            float oh = (r == am && mx > 1e-3) ? (dd[r] > 0.0 ? 1.0f : (dd[r] < 0.0 ? -1.0f : 0.0f)) : 0.0f;
            ob[22 + r] = oh;
            ob[33 + r] = oh * (float)dom;
        }
    }
    return F;
}

static inline float mg_head_ratio(const float *lt, const float *m1t, const float *m0t, int len) {
    float mx = lt[0];
    for (int c = 1; c < len; c++) if (lt[c] > mx) mx = lt[c];
    __m256 vmx = _mm256_set1_ps(mx);
    __m256 vse = _mm256_setzero_ps(), vs1 = vse, vs0 = vse;
    int c = 0;
    for (; c + 8 <= len; c += 8) {
        __m256 ve = mg_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(lt + c), vmx));
        vse = _mm256_add_ps(vse, ve);
        vs1 = _mm256_fmadd_ps(ve, _mm256_loadu_ps(m1t + c), vs1);
        vs0 = _mm256_fmadd_ps(ve, _mm256_loadu_ps(m0t + c), vs0);
    }
    float se = mg_hsum256_ps(vse), s1 = mg_hsum256_ps(vs1), s0 = mg_hsum256_ps(vs0);
    if (c < len) {
        float lt_t[8] = {0}, m1_t[8] = {0}, m0_t[8] = {0}, eb[8];
        int rem = len - c;
        for (int k = 0; k < rem; k++) {
            lt_t[k] = lt[c + k] - mx;
            m1_t[k] = m1t[c + k];
            m0_t[k] = m0t[c + k];
        }
        _mm256_storeu_ps(eb, mg_exp256_ps(_mm256_loadu_ps(lt_t)));
        for (int k = 0; k < rem; k++) {
            float e = eb[k];
            se += e;
            s1 += e * m1_t[k];
            s0 += e * m0_t[k];
        }
    }
    return (s1 / se) / (s0 / se + 1e-4f);
}

void mg_step_ex(int nm, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp, const float *x, float *out, int need_out) {
    float acc0 = 0.0f, acc1 = 0.0f;
    static const int PX[4] = {0, 11, 52, 63}, VO[4] = {22, 33, 74, 85};
    const float *u0_F = 0;
    const float *ds0_F = 0;
    float u0_buf[176];
    float in0_buf[2 * MG_NF];
    for (int m = 0; m < nm; m++) {
        int d = hdr[10 * m], H = hdr[10 * m + 1], L = hdr[10 * m + 2], nb = hdr[10 * m + 3], U = hdr[10 * m + 4];
        int E = hdr[10 * m + 5], SK = hdr[10 * m + 6], SS = hdr[10 * m + 7], HI = hdr[10 * m + 8], SX = hdr[10 * m + 9];
        int NI = 2 * MG_NF + (U ? 176 : 0);
        int NIr = E ? 2 * E + 16 : (HI ? 2 * HI + 16 + (SX ? 16 : 0) : (SS ? 4 * SS + 48 : NI));
        int encsz = 2 * E + 16; if (4 * SS + 48 > encsz) encsz = 4 * SS + 48; if (6 * SS + 16 + 2 * HI + 32 > encsz) encsz = 6 * SS + 16 + 2 * HI + 32;
        const float *F = Wfp[m]; const uint16_t *W = Whp[m]; float *S = Sp[m];
        float *prev = S, *first = S + MG_NF, *sprev = S + MG_NF + 1, *h = sprev + 44, *sxs = h + L * H, *sc = sxs + 2 * SX * MG_NF;
        float *in = sc, *z = in + 2 * MG_NF + 176, *nz = z + d, *a = nz + d, *lg = a + 2 * (d > H ? d : H);
        float *enc = lg + 2 * nb, *hin = enc + encsz, *sxf = hin + d + 400;
        const float *ds = F; F += MG_NF; const float *sxa = F; F += SX;
        int is_first = (first[0] > 0.5f);
        if (SX == 0) {
            if (is_first) {
                memcpy(in, x, MG_NF * sizeof(float));
                memset(in + MG_NF, 0, MG_NF * sizeof(float));
                memcpy(prev, x, MG_NF * sizeof(float));
            } else if (ds0_F != 0 && memcmp(ds, ds0_F, MG_NF * sizeof(float)) == 0) {
                memcpy(in, in0_buf, (size_t)(2 * MG_NF) * sizeof(float));
                memcpy(prev, x, MG_NF * sizeof(float));
            } else {
                __m256 vlo = _mm256_set1_ps(-5.0f), vhi = _mm256_set1_ps(5.0f);
                for (int i = 0; i < MG_NF; i += 8) {
                    __m256 vx = _mm256_loadu_ps(x + i);
                    __m256 vp = _mm256_loadu_ps(prev + i);
                    __m256 vds = _mm256_loadu_ps(ds + i);
                    __m256 df = _mm256_mul_ps(_mm256_sub_ps(vx, vp), vds);
                    _mm256_storeu_ps(in + i, vx);
                    _mm256_storeu_ps(in + MG_NF + i, _mm256_max_ps(vlo, _mm256_min_ps(vhi, df)));
                    _mm256_storeu_ps(prev + i, vx);
                }
                if (ds0_F == 0) {
                    ds0_F = ds;
                    memcpy(in0_buf, in, (size_t)(2 * MG_NF) * sizeof(float));
                }
            }
        } else {
            for (int i = 0; i < MG_NF; i++) {
                in[i] = x[i];
                float dr = is_first ? 0.0f : (x[i] - prev[i]);
                float df = dr * ds[i];
                in[MG_NF + i] = df > 5.0f ? 5.0f : (df < -5.0f ? -5.0f : df);
                prev[i] = x[i];
                for (int j = 0; j < SX; j++) {
                    float *ex = sxs + 2 * MG_NF * j, *ea = ex + MG_NF; float aj = sxa[j];
                    if (is_first) { ex[i] = x[i]; ea[i] = 0.0f; }
                    ex[i] += aj * (x[i] - ex[i]); ea[i] += aj * (fabsf(dr) - ea[i]);
                    sxf[2 * MG_NF * j + i] = x[i] - ex[i]; sxf[2 * MG_NF * j + MG_NF + i] = ea[i];
                }
            }
        }
        if (U) {
            if ((int)F[1] == 0) {
                if (u0_F != 0 && memcmp(F, u0_F, 4 * 357 * sizeof(float)) == 0) {
                    memcpy(in + 2 * MG_NF, u0_buf, 176 * sizeof(float));
                    for (int bk = 0; bk < 4; bk++) {
                        int lo = (int)F[bk * 357];
                        memcpy(sprev + 11 * bk, x + lo, 11 * sizeof(float));
                    }
                    F += 4 * 357;
                } else {
                    const float *f_start = F;
                    F = unmixq(F, x, is_first, sprev, in + 2 * MG_NF);
                    if (u0_F == 0) {
                        u0_F = f_start;
                        memcpy(u0_buf, in + 2 * MG_NF, 176 * sizeof(float));
                    }
                }
            } else {
                F = unmix(F, x, is_first, sprev, in + 2 * MG_NF);
            }
        }
        first[0] = 0.0f;
        const float *rin = in;
        if (E) {
            float g[192]; const float *be = F; F += E;
            for (int s = 0; s < 2; s++) {
                int o = 52 * s;
                memcpy(g, in + o, 52 * sizeof(float));
                memcpy(g + 52, in + MG_NF + o, 52 * sizeof(float));
                memcpy(g + 104, in + 2 * MG_NF + 88 * s, 88 * sizeof(float));
                matvec(W, be, g, enc + s * E, E, 192);
                int i = 0;
                for (; i + 8 <= E; i += 8)
                    _mm256_storeu_ps(enc + s * E + i, mg_gelu256_ps(_mm256_loadu_ps(enc + s * E + i)));
                for (; i < E; i++) enc[s * E + i] = gelu(enc[s * E + i]);
            }
            for (int i = 0; i < 8; i++) { enc[2 * E + i] = in[104 + i]; enc[2 * E + 8 + i] = in[MG_NF + 104 + i]; }
            W += (long)E * 192; rin = enc;
        } else if (SS) {
            const float *ssc = F, *ssb = F + 176, *be = F + 352, *rest = F + 352 + SS; F += 352 + SS + 48;
            float g4[4][88];
            for (int k = 0; k < 4; k++) {
                int px = PX[k], vo = VO[k], sd = (k & 1) * 88;
                float *gk = g4[k];
                for (int i = 0; i < 11; i++) {
                    gk[i] = in[px + i]; gk[11 + i] = in[MG_NF + px + i];
                    gk[22 + i] = in[vo + i]; gk[33 + i] = in[MG_NF + vo + i];
                }
                memcpy(gk + 44, in + 2 * MG_NF + 44 * k, 44 * sizeof(float));
                for (int j = 0; j < 88; j += 8)
                    _mm256_storeu_ps(gk + j, _mm256_fmadd_ps(_mm256_loadu_ps(gk + j), _mm256_loadu_ps(ssc + sd + j), _mm256_loadu_ps(ssb + sd + j)));
            }
            if (keepmask & (1 << cat_of(SS, 88))) {
                matvec16_4x(W, be, g4[0], g4[1], g4[2], g4[3], enc, enc + SS, enc + 2 * SS, enc + 3 * SS, SS, 88);
            } else {
                for (int k = 0; k < 4; k++) matvec(W, be, g4[k], enc + k * SS, SS, 88);
            }
            {
                int nss = 4 * SS, i = 0;
                for (; i + 8 <= nss; i += 8)
                    _mm256_storeu_ps(enc + i, mg_gelu256_ps(_mm256_loadu_ps(enc + i)));
                for (; i < nss; i++) enc[i] = gelu(enc[i]);
            }
            W += (long)SS * 88;
            if (HI) {
                const float *bh = F; F += HI; float *u = enc + 4 * SS, *o = u + 2 * SS + 16;
                int hcols = 2 * SS + 16;
                if (hcols <= 256 && (keepmask & (1 << cat_of(HI, hcols)))) {
                    float u2[2][256];
                    for (int s2 = 0; s2 < 2; s2++) {
                        memcpy(u2[s2], enc + 2 * SS * s2, (size_t)(2 * SS) * sizeof(float));
                        int tb = s2 ? 96 : 44;
                        for (int i = 0; i < 8; i++) { u2[s2][2 * SS + i] = in[tb + i]; u2[s2][2 * SS + 8 + i] = in[MG_NF + tb + i]; }
                    }
                    matvec16_2x(W, bh, u2[0], u2[1], o, o + HI, HI, hcols);
                    int nhi = 2 * HI, i = 0;
                    for (; i + 8 <= nhi; i += 8)
                        _mm256_storeu_ps(o + i, mg_gelu256_ps(_mm256_loadu_ps(o + i)));
                    for (; i < nhi; i++) o[i] = gelu(o[i]);
                } else {
                    for (int s2 = 0; s2 < 2; s2++) {
                        memcpy(u, enc + 2 * SS * s2, (size_t)(2 * SS) * sizeof(float));
                        int tb = s2 ? 96 : 44;
                        for (int i = 0; i < 8; i++) { u[2 * SS + i] = in[tb + i]; u[2 * SS + 8 + i] = in[MG_NF + tb + i]; }
                        matvec(W, bh, u, o + s2 * HI, HI, hcols);
                        int i = 0;
                        for (; i + 8 <= HI; i += 8)
                            _mm256_storeu_ps(o + s2 * HI + i, mg_gelu256_ps(_mm256_loadu_ps(o + s2 * HI + i)));
                        for (; i < HI; i++) o[s2 * HI + i] = gelu(o[s2 * HI + i]);
                    }
                }
                for (int i = 0; i < 8; i++) { o[2 * HI + i] = in[104 + i]; o[2 * HI + 8 + i] = in[MG_NF + 104 + i]; }
                W += (long)HI * (2 * SS + 16); rin = o;
                if (SX) {
                    const float *bsx = F; F += 16;
                    matvec(W, bsx, sxf, o + 2 * HI + 16, 16, 2 * SX * MG_NF);
                    W += (long)16 * 2 * SX * MG_NF;
                    for (int i = 0; i < 16; i += 8)
                        _mm256_storeu_ps(o + 2 * HI + 16 + i, mg_gelu256_ps(_mm256_loadu_ps(o + 2 * HI + 16 + i)));
                }
            } else {
                for (int i = 0; i < 48; i++) enc[4 * SS + i] = in[(int)rest[i]];
                rin = enc;
            }
        }
        matvec(W, F, rin, z, d, NIr); W += (long)d * NIr; F += d;
        __m256 zero = _mm256_setzero_ps(), half = _mm256_set1_ps(0.5f);
        for (int l = 0; l < L; l++) {
            float *hl = h + l * H;
            lnorm(z, nz, d); matvec(W, F, nz, a, 2 * H, d); W += (long)(2 * H) * d; F += 2 * H;
            int j = 0;
            for (; j + 8 <= H; j += 8) {
                __m256 hx = _mm256_loadu_ps(a + H + j);
                __m256 g = _mm256_blendv_ps(mg_sigm256_ps(hx), _mm256_add_ps(hx, half), _mm256_cmp_ps(hx, zero, _CMP_GE_OQ));
                __m256 hp = _mm256_loadu_ps(hl + j);
                __m256 hn = _mm256_fmadd_ps(mg_sigm256_ps(_mm256_loadu_ps(a + j)), _mm256_sub_ps(g, hp), hp);
                _mm256_storeu_ps(hl + j, hn);
            }
            for (; j < H; j++) {
                float hx = a[H + j];
                float g = hx >= 0.0f ? hx + 0.5f : sigm(hx);
                hl[j] += sigm(a[j]) * (g - hl[j]);
            }
            matvec(W, F, hl, a, d, H); W += (long)d * H; F += d;
            {
                int i = 0;
                for (; i + 8 <= d; i += 8)
                    _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_loadu_ps(z + i), _mm256_loadu_ps(a + i)));
                for (; i < d; i++) z[i] += a[i];
            }
            lnorm(z, nz, d); matvec(W, F, nz, a, 2 * d, d); W += (long)(2 * d) * d; F += 2 * d;
            {
                int i = 0;
                for (; i + 8 <= d; i += 8)
                    _mm256_storeu_ps(z + i, _mm256_fmadd_ps(_mm256_loadu_ps(a + i), mg_sigm256_ps(_mm256_loadu_ps(a + d + i)), _mm256_loadu_ps(z + i)));
                for (; i < d; i++) z[i] += a[i] * sigm(a[d + i]);
            }
        }
        if (!need_out) continue;
        if (SK) {
            memcpy(hin, z, (size_t)d * sizeof(float));
            memcpy(hin + d, rin, (size_t)NIr * sizeof(float));
            matvec(W, F, hin, lg, 2 * nb, d + NIr);
        } else {
            matvec(W, F, z, lg, 2 * nb, d);
        }
        F += 2 * nb;
        const float *m1 = F, *m0 = F + 2 * nb;
        for (int t = 0; t < 2; t++) {
            const float *lt = lg + t * nb, *m1t = m1 + t * nb, *m0t = m0 + t * nb;
            float p = (nb == 40)
                ? (mg_head_ratio(lt, m1t, m0t, 15) + mg_head_ratio(lt + 15, m1t + 15, m0t + 15, 25))
                : mg_head_ratio(lt, m1t, m0t, nb);
            if (t == 0) acc0 += p; else acc1 += p;
        }
    }
    if (!need_out) { out[0] = 0.0f; out[1] = 0.0f; return; }
    out[0] = mg_guard(acc0 / nm);
    out[1] = mg_guard(acc1 / nm);
}

void mg_step(int nm, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp, const float *x, float *out) {
    mg_step_ex(nm, hdr, Wfp, Whp, Sp, x, out, 1);
}
