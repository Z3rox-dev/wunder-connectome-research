/* wlob2_c.c: Shared WorldLOB2Frontend + CrossBookSpatialEncoderV2 + (MinGRU | RGLRU) + Dual-Grid (15+32=47) AVX2 C inference engine.
 * Computes the exact zero-barcode physical-price LOB v2 frontend ONCE per row across all models in an engine,
 * then executes AVX2 int8 x int16 matrix-vector multiplies for Spatial + RNN layers and exact fp16 Dual-Grid readout.
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NF 112
#define W_RING 64
#define N_OFF 19
#define N_STALE 7
#define SIDE_DIM 141
#define PAIR0_DIM 76
#define PAIR1_DIM 57
#define GLOB_DIM 24
#define NB_Y 15
#define NB_Z 32
#define NB_TOT 47

static inline float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
static inline float siluf(float v) { return v / (1.0f + expf(-v)); }
static inline float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678f)); }
static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Exact Cephes AVX2 exp256_ps (<= 2 ULP over [-87.3, 87.3]) + sigm / silu / tanh */
static inline __m256 exp256_ps(__m256 x) {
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

static inline __m256 rcp_nr256_ps(__m256 d) {
    __m256 r = _mm256_rcp_ps(d);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}

static inline __m256 sigm256_ps(__m256 v) {
    __m256 nv = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), v), _mm256_set1_ps(20.0f)), _mm256_set1_ps(-20.0f));
    return rcp_nr256_ps(_mm256_add_ps(_mm256_set1_ps(1.0f), exp256_ps(nv)));
}

static inline __m256 silu256_ps(__m256 v) {
    return _mm256_mul_ps(v, sigm256_ps(v));
}

static inline __m256 tanh256_ps(__m256 v) {
    return _mm256_fmsub_ps(_mm256_set1_ps(2.0f), sigm256_ps(_mm256_add_ps(v, v)), _mm256_set1_ps(1.0f));
}

static inline __m256 gelu256_ps(__m256 v) {
    __m256 x = _mm256_mul_ps(v, _mm256_set1_ps(0.70710678f));
    __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    __m256 t = rcp_nr256_ps(_mm256_fmadd_ps(ax, _mm256_set1_ps(0.3275911f), _mm256_set1_ps(1.0f)));
    __m256 p = _mm256_set1_ps(1.061405429f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);
    __m256 erf_ax = _mm256_fnmadd_ps(p, exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(ax, ax))), _mm256_set1_ps(1.0f));
    __m256 erf_x = _mm256_xor_ps(erf_ax, sign);
    return _mm256_mul_ps(_mm256_mul_ps(v, _mm256_set1_ps(0.5f)), _mm256_add_ps(_mm256_set1_ps(1.0f), erf_x));
}
static inline double zfin(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    return ((b & 0x7f800000u) == 0x7f800000u) ? 0.0 : (double)v;
}
static inline float guard(float p) {
    uint32_t b;
    memcpy(&b, &p, 4);
    if ((b & 0x7f800000u) == 0x7f800000u) return 0.0f;
    return p > 2.0f ? 2.0f : (p < -2.0f ? -2.0f : p);
}

/* Per-matrix int8 weight cache (O(1) pointer+dims hash table; row-major int8 weights) */
typedef struct {
    const uint16_t *key;
    int rows, cols, cp;
    int8_t *w;
    float *rs;
    int32_t *rsum;
} Q8;

static Q8 q8tab[512];
static int q8hash[2048];
static int q8hash_init = 0;
static int nq8 = 0;

void wlob2_q8_reset(void) {
    for (int i = 0; i < nq8; i++) {
        free(q8tab[i].w);
        free(q8tab[i].rs);
        free(q8tab[i].rsum);
    }
    nq8 = 0;
    for (int i = 0; i < 2048; i++) q8hash[i] = -1;
    q8hash_init = 1;
}

static Q8 *q8get(const uint16_t *W, int rows, int cols) {
    if (!q8hash_init) {
        for (int i = 0; i < 2048; i++) q8hash[i] = -1;
        q8hash_init = 1;
    }
    uint32_t h = (uint32_t)(((uintptr_t)W >> 4) * 2654435761ULL) ^ (uint32_t)(rows * 4099 + cols);
    for (uint32_t probe = 0; probe < 2048; probe++) {
        uint32_t slot = (h + probe) & 2047u;
        int idx = q8hash[slot];
        if (idx < 0) {
            if (nq8 >= 512) return 0;
            idx = nq8++;
            q8hash[slot] = idx;
            Q8 *q = &q8tab[idx];
            q->key = W;
            q->rows = rows;
            q->cols = cols;
            q->cp = (cols + 31) / 32 * 32;
            int R8 = (rows + 7) / 8 * 8;
            q->w = aligned_alloc(64, (size_t)R8 * q->cp);
            memset(q->w, 0, (size_t)R8 * q->cp);
            q->rs = calloc(R8, sizeof(float));
            q->rsum = calloc(R8, sizeof(int32_t));
            for (int r = 0; r < rows; r++) {
                float m = 1e-12f;
                for (int c = 0; c < cols; c++) {
                    float a = fabsf(_cvtsh_ss(W[(long)r * cols + c]));
                    if (a > m) m = a;
                }
                float sc = m / 127.0f;
                q->rs[r] = sc;
                int32_t su = 0;
                for (int c = 0; c < cols; c++) {
                    int v = (int)lrintf(_cvtsh_ss(W[(long)r * cols + c]) / sc);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    q->w[(long)r * q->cp + c] = (int8_t)v;
                    su += v;
                }
                q->rsum[r] = su;
            }
            return q;
        }
        if (q8tab[idx].key == W && q8tab[idx].rows == rows && q8tab[idx].cols == cols)
            return &q8tab[idx];
    }
    return 0;
}

static uint8_t q8x_u8[4096] __attribute__((aligned(64)));
static int16_t q16x[4096] __attribute__((aligned(64)));

/* 32 MACs/instruction AVX2 vpmaddubsw for LayerNorm-normalized wide recurrent/MLP matrices (W_cell, W_mlp) */
static void matvec_q8_ln(const uint16_t *W, const float *b, const float *x, float *y, int rows, int cols) {
    Q8 *q = q8get(W, rows, cols);
    if (!q || cols > 4096) {
        for (int r = 0; r < rows; r++) {
            float t = 0.0f;
            for (int c = 0; c < cols; c++) t += _cvtsh_ss(W[(long)r * cols + c]) * x[c];
            y[r] = t + b[r];
        }
        return;
    }
    int cp = q->cp;
    __m256 vmax = _mm256_set1_ps(1e-12f), sign_mask = _mm256_set1_ps(-0.0f);
    int c = 0;
    for (; c + 8 <= cols; c += 8)
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + c)));
    __m128 vm128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
    vm128 = _mm_max_ss(vm128, _mm_shuffle_ps(vm128, vm128, 1));
    float m = _mm_cvtss_f32(vm128);
    for (; c < cols; c++) { float a = fabsf(x[c]); if (a > m) m = a; }

    float s = 63.5f / m, sx = m / 63.5f;
    __m256 vs = _mm256_set1_ps(s);
    __m256i zp16 = _mm256_set1_epi16(64);
    c = 0;
    for (; c + 32 <= cols; c += 32) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), vs));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8), vs));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 16), vs));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 24), vs));
        __m256i p01 = _mm256_add_epi16(_mm256_packs_epi32(i0, i1), zp16);
        __m256i p23 = _mm256_add_epi16(_mm256_packs_epi32(i2, i3), zp16);
        __m256i ub = _mm256_packus_epi16(p01, p23);
        ub = _mm256_permutevar8x32_epi32(ub, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_store_si256((__m256i *)(q8x_u8 + c), ub);
    }
    for (; c < cols; c++) {
        int v = (int)lrintf(x[c] * s) + 64;
        q8x_u8[c] = (uint8_t)(v < 0 ? 0 : (v > 128 ? 128 : v));
    }
    for (; c < cp; c++) q8x_u8[c] = 64;

    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = 0; r < rows; r += 8) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *w = q->w + (long)r * cp;
        for (int k = 0; k < cp; k += 32) {
            __m256i xv = _mm256_load_si256((const __m256i *)(q8x_u8 + k));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + k))), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + cp + k))), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + 2 * cp + k))), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + 3 * cp + k))), ones16));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + 4 * cp + k))), ones16));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + 5 * cp + k))), ones16));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + 6 * cp + k))), ones16));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i *)(w + 7 * cp + k))), ones16));
        }
        __m256i h01 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
        __m256i h45 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
        __m128i t0 = _mm_add_epi32(_mm256_castsi256_si128(h01), _mm256_extracti128_si256(h01, 1));
        __m128i t1 = _mm_add_epi32(_mm256_castsi256_si128(h45), _mm256_extracti128_si256(h45, 1));
        __m256i sum32 = _mm256_set_m128i(t1, t0);
        __m256i corr32 = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(q->rsum + r)), 6);
        __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(sum32, corr32));
        if (r + 8 <= rows) {
            __m256 rsv = _mm256_mul_ps(_mm256_loadu_ps(q->rs + r), _mm256_set1_ps(sx));
            _mm256_storeu_ps(y + r, _mm256_fmadd_ps(fv, rsv, _mm256_loadu_ps(b + r)));
        } else {
            float of[8];
            _mm256_storeu_ps(of, fv);
            for (int k = 0; r + k < rows; k++) y[r + k] = of[k] * q->rs[r + k] * sx + b[r + k];
        }
    }
}

static void matvec16(const uint16_t *W, const float *b, const float *x, float *y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const uint16_t *w = W + (long)r * cols;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        int c = 0;
        for (; c + 32 <= cols; c += 32) {
            s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 8))), _mm256_loadu_ps(x + c + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 16))), _mm256_loadu_ps(x + c + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 24))), _mm256_loadu_ps(x + c + 24), s3);
        }
        for (; c + 8 <= cols; c += 8)
            s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0);
        __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        q = _mm_hadd_ps(q, q);
        q = _mm_hadd_ps(q, q);
        float t = _mm_cvtss_f32(q);
        for (; c < cols; c++) t += _cvtsh_ss(w[c]) * x[c];
        y[r] = t + b[r];
    }
}

static void matvec_q8(const uint16_t *W, const float *b, const float *x, float *y, int rows, int cols, int force_fp16) {
    if (force_fp16) {
        matvec16(W, b, x, y, rows, cols);
        return;
    }
    Q8 *q = q8get(W, rows, cols);
    if (!q || cols > 4096) {
        matvec16(W, b, x, y, rows, cols);
        return;
    }
    int cp = q->cp;
    __m256 vmax = _mm256_set1_ps(1e-12f);
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m256 xv = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + c));
        vmax = _mm256_max_ps(vmax, xv);
    }
    __m128 vm128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
    vm128 = _mm_max_ss(vm128, _mm_shuffle_ps(vm128, vm128, 1));
    float m = _mm_cvtss_f32(vm128);
    for (; c < cols; c++) {
        float a = fabsf(x[c]);
        if (a > m) m = a;
    }
    float s = 32767.0f / m, sx = m / 32767.0f;
    __m256 vs = _mm256_set1_ps(s);
    c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), vs));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8), vs));
        __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        _mm256_store_si256((__m256i *)(q16x + c), pk);
    }
    for (; c < cols; c++) q16x[c] = (int16_t)lrintf(x[c] * s);
    for (; c < cp; c++) q16x[c] = 0;

    for (int r = 0; r < rows; r += 8) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *w = q->w + (long)r * cp;
        for (int k = 0; k < cp; k += 16) {
            __m256i xv = _mm256_load_si256((const __m256i *)(q16x + k));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + k))), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + cp + k))), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 2 * cp + k))), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 3 * cp + k))), xv));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 4 * cp + k))), xv));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 5 * cp + k))), xv));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 6 * cp + k))), xv));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 7 * cp + k))), xv));
        }
        __m256i h01 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
        __m256i h45 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
        __m128i t0 = _mm_add_epi32(_mm256_castsi256_si128(h01), _mm256_extracti128_si256(h01, 1));
        __m128i t1 = _mm_add_epi32(_mm256_castsi256_si128(h45), _mm256_extracti128_si256(h45, 1));
        __m256 fv = _mm256_cvtepi32_ps(_mm256_set_m128i(t1, t0));
        if (r + 8 <= rows) {
            __m256 rsv = _mm256_mul_ps(_mm256_loadu_ps(q->rs + r), _mm256_set1_ps(sx));
            _mm256_storeu_ps(y + r, _mm256_fmadd_ps(fv, rsv, _mm256_loadu_ps(b + r)));
        } else {
            float of[8];
            _mm256_storeu_ps(of, fv);
            for (int k = 0; r + k < rows; k++) y[r + k] = of[k] * q->rs[r + k] * sx + b[r + k];
        }
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    return _mm_cvtss_f32(l);
}

static void lnorm0(const float *z, float *o, int d) {
    __m256 sm = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= d; i += 8) sm = _mm256_add_ps(sm, _mm256_loadu_ps(z + i));
    float m = hsum256_ps(sm);
    for (; i < d; i++) m += z[i];
    m /= (float)d;
    __m256 vm = _mm256_set1_ps(m), sv = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 c = _mm256_sub_ps(_mm256_loadu_ps(z + i), vm);
        sv = _mm256_fmadd_ps(c, c, sv);
    }
    float v = hsum256_ps(sv);
    for (; i < d; i++) { float c = z[i] - m; v += c * c; }
    float r = 1.0f / sqrtf(v / (float)d + 1e-5f);
    __m256 vr = _mm256_set1_ps(r);
    i = 0;
    for (; i + 8 <= d; i += 8)
        _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(z + i), vm), vr));
    for (; i < d; i++) o[i] = (z[i] - m) * r;
}

static void lnorm_wb(const float *z, const float *nw, const float *nb, float *o, int d) {
    __m256 sm = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= d; i += 8) sm = _mm256_add_ps(sm, _mm256_loadu_ps(z + i));
    float m = hsum256_ps(sm);
    for (; i < d; i++) m += z[i];
    m /= (float)d;
    __m256 vm = _mm256_set1_ps(m), sv = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 c = _mm256_sub_ps(_mm256_loadu_ps(z + i), vm);
        sv = _mm256_fmadd_ps(c, c, sv);
    }
    float v = hsum256_ps(sv);
    for (; i < d; i++) { float c = z[i] - m; v += c * c; }
    float r = 1.0f / sqrtf(v / (float)d + 1e-5f);
    __m256 vr = _mm256_set1_ps(r);
    i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 c = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(z + i), vm), vr);
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(c, _mm256_loadu_ps(nw + i), _mm256_loadu_ps(nb + i)));
    }
    for (; i < d; i++) o[i] = (z[i] - m) * r * nw[i] + nb[i];
}

/* Shared WorldLOB2Frontend lookup tables:
 * FT_d (double, 3458 doubles):
 *   pq[4*100] (400)
 *   pA0[121], pA1[121] (242)
 *   tG[4*100] (400), tQ[16] (16)
 *   dG[4*100] (400), dQ[16] (16)
 *   v_sl[4*99] (396), v_cum[4*99] (396), c0[4] (4)
 *   vA[4*121] (484)               <-- from qtd_v4_sym.pt: already ordered [echo, rank 1..10] with exact signs!
 *   off[4*4*11] (176), med[4*4*11] (176), sc[4*4*11] (176), dsc[4*4*11] (176)
 *
 * FT_pnl (float, 4092 floats, used when um_var == 3):
 *   pnl_cum[4 * 11 * 81] (3564)
 *   pnl_Wnorm[4 * 11 * 11] (484)
 *   pnl_bnorm[4 * 11] (44)
 *
 * Frontend state FE_S (double, 384 doubles):
 *   [0]        is_first (1.0 at reset, 0.0 after step 0)
 *   [1..112]   prev_x[112]
 *   [113..156] n0_prev[4*11]
 *   [157..176] db_prev[2*10]
 *   [177..196] da_prev[2*10]
 *   [197..216] vb_prev[2*10]
 *   [217..236] va_prev[2*10]
 *   [237..243] stale_h[7]
 *   [244]      m0_prev
 *   [245..372] world_h[128]
 */
static const int OFFSETS[N_OFF] = {-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12};
static const double GRID_D[8] = {1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0};
static const float Z32_V2_GRID[NB_Z] = {
    -28.f, -22.f, -18.f, -16.f, -14.f, -12.f, -10.f, -8.f, -6.f, -4.f, -2.f,
    0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f,
    18.f, 20.f, 24.f, 30.f
};
static const float Z_UNITS[4] = {0.125f, 0.241f, 0.469f, 0.657f};

static inline double gk_eval(double z, const double *tab) {
    double pc = 49.5 * erfc(-z * 0.70710678118654752440);
    int j = (int)floor(pc);
    if (j < 0) j = 0;
    if (j > 98) j = 98;
    return tab[j] + (pc - (double)j) * (tab[j + 1] - tab[j]);
}

static void wlob2_fe_compute(
    int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const float *x_raw,
    float sb[2][SIDE_DIM], float sa[2][SIDE_DIM],
    float *pair0, float *pair1, float *glob, float *spr_i0_out
) {
    const double *pq = FT_d + reg * 100;
    const double *pA0 = FT_d + 400;
    const double *pA1 = pA0 + 121;
    const double *tG = pA1 + 121 + reg * 100;
    const double *tQ = pA1 + 121 + 400;
    const double *dG = tQ + 16 + reg * 100;
    const double *dQ = tQ + 16 + 400;
    const double *v_sl = dQ + 16 + reg * 99;
    const double *v_cum = dQ + 16 + 396 + reg * 99;
    double c0 = (dQ + 16 + 792)[reg];
    const double *vA_all = dQ + 16 + 796;
    const double *off_r = vA_all + 484 + reg * 44;
    const double *med_r = vA_all + 484 + 176 + reg * 44;
    const double *sc_r = vA_all + 484 + 352 + reg * 44;
    const double *dsc_r = vA_all + 484 + 528 + reg * 44;

    const float *pnl_cum = FT_pnl;
    const float *pnl_Wnorm = FT_pnl + 3564;
    const float *pnl_bnorm = pnl_Wnorm + 484;

    int is_first = (FE_S[0] > 0.5);
    double *prev_x = FE_S + 1;
    double *n0_prev = FE_S + 113;
    double *db_prev = FE_S + 157;
    double *da_prev = FE_S + 177;
    double *vb_prev_st = FE_S + 197;
    double *va_prev_st = FE_S + 217;
    double *stale_h = FE_S + 237;
    double *m_prev = FE_S + 244;
    double *world_h = FE_S + 245;

    float base[400];
    double xd[112];
    for (int i = 0; i < NF; i++) {
        double xc = zfin(x_raw[i]);
        xd[i] = xc;
        base[i] = (float)xc;
        double xp = is_first ? xc : prev_x[i];
        float dx = clampf((float)(xc - xp) * dscale[i], -5.0f, 5.0f);
        base[NF + i] = dx;
        prev_x[i] = xc;
    }

    /* Decode all 4 volume blocks: fills base[224..399] (UnmixQ qtd_v4_sym variant=3) AND exact [echo, rank 1..10] n_abs[4][11] */
    static const int VLO[4] = {22, 33, 74, 85};
    double n_abs[4][11];
    float tail_flag[4];
    for (int bi = 0; bi < 4; bi++) {
        int lo = VLO[bi];
        const double *A = vA_all + bi * 121;
        const double *off = off_r + bi * 11;
        const double *med = med_r + bi * 11;
        const double *sc = sc_r + bi * 11;
        const double *dsc = dsc_r + bi * 11;
        double gq[11];
        float g_pnl[11];
        int any_tail = 0;
        for (int c = 0; c < 11; c++) {
            double pc = 49.5 * erfc(-xd[lo + c] * 0.70710678118654752440);
            if (pc < 1.0 || pc > 98.0) any_tail = 1;
            int j = (int)floor(pc);
            if (j < 0) j = 0;
            if (j > 98) j = 98;
            gq[c] = v_cum[j] + (pc - (double)j) * v_sl[j];

            if (um_var == 3) {
                float u = ((float)xd[lo + c] + 2.7f) * (80.0f / 5.4f);
                if (u < 0.0f) u = 0.0f;
                if (u > 80.0f - 1e-4f) u = 80.0f - 1e-4f;
                int jp = (int)floorf(u);
                float fr = u - (float)jp;
                const float *pcum = pnl_cum + (bi * 11 + c) * 81;
                g_pnl[c] = pcum[jp] + fr * (pcum[jp + 1] - pcum[jp]);
            }
        }
        tail_flag[bi] = any_tail ? 1.0f : 0.0f;

        double n0[11], dd[11];
        double mx = 0.0, se = 0.0;
        for (int s = 0; s < 11; s++) {
            double acc0 = 0.0, acc_a = 0.0;
            for (int c = 0; c < 11; c++) {
                double a_cs = A[c * 11 + s];
                acc0 += gq[c] * a_cs;
                acc_a += (gq[c] + c0) * a_cs;
            }
            n0[s] = acc0;
            n_abs[bi][s] = acc_a;
            double np = is_first ? acc0 : n0_prev[bi * 11 + s];
            n0_prev[bi * 11 + s] = acc0;
            dd[s] = (acc0 - np) / dsc[s];
            double e = fabs(dd[s]);
            se += e * e;
            if (e > mx) mx = e;
        }
        double dom = (mx * mx) / (se + 1e-18);
        int am = 0;
        for (int s = 0; s < 11; s++) {
            if (fabs(dd[s]) == mx) { am = s; break; }
        }
        float *ob = base + 224 + 44 * bi;
        for (int s = 0; s < 11; s++) {
            ob[s] = (float)clampd(asinh((n0[s] + off[s] - med[s]) / sc[s]), -8.0, 8.0);
            ob[11 + s] = (float)clampd(asinh(dd[s]), -6.0, 6.0);
            float oh = (s == am && mx > 1e-3) ? (dd[s] > 0.0 ? 1.0f : (dd[s] < 0.0 ? -1.0f : 0.0f)) : 0.0f;
            ob[22 + s] = oh;
            if (um_var == 3) {
                const float *pw = pnl_Wnorm + (bi * 11 + s) * 11;
                float acc_p = pnl_bnorm[bi * 11 + s];
                for (int c = 0; c < 11; c++) acc_p += g_pnl[c] * pw[c];
                ob[33 + s] = clampf(acc_p, -5.0f, 5.0f);
            } else {
                ob[33 + s] = oh * (float)dom;
            }
        }
    }

    /* Decode canonical books for ik = 0 (lo=0) and ik = 1 (lo=52) */
    float e_inst[2], ofi_1[2], ofi_w[2], spr_inst[2], asym_inst[2], micro_inst[2], tr_diff_inst[2];
    float lrel_b[2][10], lrel_a[2][10], qsh_b[2][3], qsh_a[2][3], l2_vac[2][2];
    float pgap_b[2][10], pgap_a[2][10], df_b[2][10], df_a[2][10], new_b[2][10], new_a[2][10];
    float eb_inst[2], ea_inst[2], fcum_b[2][8], fcum_a[2][8], limb_rk[2][10], p_imb[2][8], tr_feat[2][16];
    int db_int[2][10], da_int[2][10];

    for (int ik = 0; ik < 2; ik++) {
        int lo = ik ? 52 : 0;
        double gkb[11], gka[11];
        for (int c = 0; c < 11; c++) {
            gkb[c] = gk_eval(xd[lo + c], pq);
            gka[c] = gk_eval(xd[lo + 11 + c], pq);
        }
        double mb[11], ma[11];
        for (int j = 0; j < 11; j++) {
            double sb_ = 0.0, sa_ = 0.0;
            for (int c = 0; c < 11; c++) {
                sb_ += gkb[c] * pA0[j * 11 + c];
                sa_ += gka[c] * pA1[j * 11 + c];
            }
            mb[j] = sb_;
            ma[j] = sa_;
        }
        double e = is_first ? 0.0 : rint(mb[0]);
        e_inst[ik] = (float)e;

        double db[10], da[10], db_p[10], da_p[10];
        for (int k = 0; k < 10; k++) {
            db[k] = clampd(rint(-mb[k + 1]), 1.0, 256.0);
            da[k] = clampd(rint(-ma[k + 1]), 1.0, 256.0);
            db_p[k] = is_first ? db[k] : db_prev[ik * 10 + k];
            da_p[k] = is_first ? da[k] : da_prev[ik * 10 + k];
            db_prev[ik * 10 + k] = db[k];
            da_prev[ik * 10 + k] = da[k];
            db_int[ik][k] = (int)db[k];
            da_int[ik][k] = (int)da[k];
        }

        eb_inst[ik] = clampf((float)(asinh(n_abs[2 * ik][0]) * 0.5), -6.0f, 6.0f);
        ea_inst[ik] = clampf((float)(asinh(n_abs[2 * ik + 1][0]) * 0.5), -6.0f, 6.0f);

        double vb[10], va[10], vbp[10], vap[10];
        for (int k = 0; k < 10; k++) {
            vb[k] = n_abs[2 * ik][k + 1] > 0.0 ? n_abs[2 * ik][k + 1] : 0.0;
            va[k] = n_abs[2 * ik + 1][k + 1] > 0.0 ? n_abs[2 * ik + 1][k + 1] : 0.0;
            vbp[k] = is_first ? vb[k] : vb_prev_st[ik * 10 + k];
            vap[k] = is_first ? va[k] : va_prev_st[ik * 10 + k];
            vb_prev_st[ik * 10 + k] = vb[k];
            va_prev_st[ik * 10 + k] = va[k];
        }

        /* Exact 1-step World-Frame physical-price matching */
        double db_sh9 = db_p[9] + e, da_sh9 = da_p[9] - e;
        double sum_wb_dvb = 0.0, sum_wa_dva = 0.0, sum_w_v = 0.0, sum_vb = 0.0, sum_va = 0.0;
        double dvb0 = 0.0, dva0 = 0.0;
        float lb[10], la[10];
        float sum_lb_la = 0.0f;

        for (int k = 0; k < 10; k++) {
            double vbm = 0.0, vam = 0.0;
            int hb = 0, ha = 0;
            for (int j = 0; j < 10; j++) {
                if (db[k] == db_p[j] + e) { vbm += vbp[j]; hb = 1; }
                if (da[k] == da_p[j] - e) { vam += vap[j]; ha = 1; }
            }
            int by_b = (db[k] > db_sh9) || is_first;
            int by_a = (da[k] > da_sh9) || is_first;
            double vb_pp = (by_b && !hb) ? vb[k] : vbm;
            double va_pp = (by_a && !ha) ? va[k] : vam;

            df_b[ik][k] = (float)(clampd(log2((vb[k] + 1.0) / (vb_pp + 1.0)), -6.0, 6.0) / 3.0);
            df_a[ik][k] = (float)(clampd(log2((va[k] + 1.0) / (va_pp + 1.0)), -6.0, 6.0) / 3.0);
            new_b[ik][k] = (!hb && !by_b) ? 1.0f : 0.0f;
            new_a[ik][k] = (!ha && !by_a) ? 1.0f : 0.0f;

            double dvb = vb[k] - vb_pp, dva = va[k] - va_pp;
            if (k == 0) { dvb0 = dvb; dva0 = dva; }
            double wb = exp(-0.25 * (db[k] - 1.0)), wa = exp(-0.25 * (da[k] - 1.0));
            sum_wb_dvb += wb * dvb;
            sum_wa_dva += wa * dva;
            sum_w_v += wb * vb[k] + wa * va[k];
            sum_vb += vb[k];
            sum_va += va[k];

            lb[k] = (float)log2(vb[k] + 1.0);
            la[k] = (float)log2(va[k] + 1.0);
            sum_lb_la += lb[k] + la[k];
            limb_rk[ik][k] = clampf(lb[k] - la[k], -8.0f, 8.0f) * 0.25f;
        }
        ofi_1[ik] = (float)clampd(asinh((dvb0 - dva0) / (vb[0] + va[0] + 2.0)), -5.0, 5.0);
        ofi_w[ik] = (float)clampd(asinh((sum_wb_dvb - sum_wa_dva) / (sum_w_v + 4.0)), -5.0, 5.0);

        float book_mean = 0.05f * sum_lb_la;
        for (int k = 0; k < 10; k++) {
            lrel_b[ik][k] = clampf((lb[k] - book_mean) / 3.0f, -4.0f, 4.0f);
            lrel_a[ik][k] = clampf((la[k] - book_mean) / 3.0f, -4.0f, 4.0f);
        }

        double avg_lv_vol = 0.05 * (sum_vb + sum_va) + 1.0;
        for (int k = 0; k < 3; k++) {
            qsh_b[ik][k] = (float)clampd(vb[k] / avg_lv_vol, 0.0, 6.0) / 3.0f;
            qsh_a[ik][k] = (float)clampd(va[k] / avg_lv_vol, 0.0, 6.0) / 3.0f;
        }
        l2_vac[ik][0] = (float)(clampd(log2((vb[1] + vb[2] + 1.0) / (va[1] + va[2] + 1.0)), -6.0, 6.0) / 3.0);
        l2_vac[ik][1] = (float)(clampd((da[1] - da[0]) - (db[1] - db[0]), -8.0, 8.0) * 0.25);

        for (int g = 0; g < 8; g++) {
            double cb = 0.0, ca = 0.0;
            for (int k = 0; k < 10; k++) {
                cb += vb[k] * (1.0 - clampd(db[k] - GRID_D[g], 0.0, 1.0));
                ca += va[k] * (1.0 - clampd(da[k] - GRID_D[g], 0.0, 1.0));
            }
            p_imb[ik][g] = (float)((cb - ca) / (cb + ca + 2.0));
            fcum_b[ik][g] = (float)(2.0 * clampd(cb / (sum_vb + 1.0), 0.0, 1.0) - 1.0);
            fcum_a[ik][g] = (float)(2.0 * clampd(ca / (sum_va + 1.0), 0.0, 1.0) - 1.0);
        }

        float spr = (float)clampd(0.5 * (db[0] + da[0]), 1.0, 16.0);
        float asym = (float)clampd(0.5 * (da[0] - db[0]), -8.0, 8.0);
        spr_inst[ik] = spr;
        asym_inst[ik] = asym;
        micro_inst[ik] = (float)((vb[0] - va[0]) / (vb[0] + va[0] + 1.0)) * log2f(spr + 1.0f);

        pgap_b[ik][0] = (float)(log2(clampd(db[0], 1.0, 64.0)) - 1.0);
        pgap_a[ik][0] = (float)(log2(clampd(da[0], 1.0, 64.0)) - 1.0);
        for (int k = 1; k < 10; k++) {
            pgap_b[ik][k] = (float)log2(clampd(db[k] - db[k - 1], 1.0, 128.0) * 0.5);
            pgap_a[ik][k] = (float)log2(clampd(da[k] - da[k - 1], 1.0, 128.0) * 0.5);
        }

        /* Bug B fixed: exact decoded trades X1 (buy ask) & X2 (sell bid) + touch depletion + sweep-the-book */
        double gkd[4], gkt[4];
        for (int c = 0; c < 4; c++) {
            gkd[c] = gk_eval(xd[lo + 44 + c], dG);
            gkt[c] = gk_eval(xd[lo + 48 + c], tG);
        }
        double dp_raw[4], dv_raw[4];
        for (int j = 0; j < 4; j++) {
            double sd_ = 0.0, st_ = 0.0;
            for (int c = 0; c < 4; c++) {
                sd_ += gkd[c] * dQ[c * 4 + j];
                st_ += gkt[c] * tQ[c * 4 + j];
            }
            dp_raw[j] = clampd(sd_, -24.0, 24.0);
            dv_raw[j] = st_;
            tr_feat[ik][j] = (float)(dp_raw[j] * 0.25);
            tr_feat[ik][4 + j] = (float)clampd(asinh(st_) * 0.5, -6.0, 6.0);
        }
        double x1_buy = dv_raw[0] > 0.0 ? dv_raw[0] : 0.0;
        double x2_sell = dv_raw[2] > 0.0 ? dv_raw[2] : 0.0;
        float td = (float)clampd(asinh(x1_buy - x2_sell) * 0.5, -6.0, 6.0);
        tr_diff_inst[ik] = td;
        tr_feat[ik][8] = td;
        tr_feat[ik][9] = (float)clampd(asinh(x1_buy + x2_sell) * 0.5 - 1.0, -3.0, 5.0);
        tr_feat[ik][10] = (float)clampd(asinh(x2_sell / (vb[0] + 1.0)), 0.0, 5.0);
        tr_feat[ik][11] = (float)clampd(asinh(x1_buy / (va[0] + 1.0)), 0.0, 5.0);
        double sw_b = -dp_raw[2] - db[0];
        double sw_a = dp_raw[0] - da[0];
        tr_feat[ik][12] = (float)(clampd(sw_b > 0.0 ? sw_b : 0.0, 0.0, 16.0) * 0.25);
        tr_feat[ik][13] = (float)(clampd(sw_a > 0.0 ? sw_a : 0.0, 0.0, 16.0) * 0.25);
        tr_feat[ik][14] = ((x1_buy + x2_sell) > 0.5) ? 1.0f : 0.0f;
        tr_feat[ik][15] = (float)clampd(asinh(e), -4.0, 4.0);
    }

    /* Event-reset stale-quote accumulators (strictly reset to 0 on every i0 quote-change row a6 < -5!) */
    float ev_q0 = (base[110] < -5.0f) ? 1.0f : 0.0f;
    float a_st = (1.0f - ev_q0) * 0.99f;
    float b_st[N_STALE] = {
        1.0f - ev_q0,
        e_inst[1],
        ofi_w[0],
        ofi_w[1],
        tr_diff_inst[0],
        tr_diff_inst[1],
        fabsf(e_inst[1])
    };
    float st_raw[N_STALE], stale_feat[N_STALE];
    for (int s = 0; s < N_STALE; s++) {
        float h_now = a_st * (float)stale_h[s] + b_st[s];
        stale_h[s] = (double)h_now;
        st_raw[s] = h_now;
    }
    stale_feat[0] = log2f(1.0f + (st_raw[0] > 0.0f ? st_raw[0] : 0.0f)) * 0.25f;
    for (int s = 1; s < 6; s++) stale_feat[s] = clampf(asinhf(st_raw[s] * 0.5f), -5.0f, 5.0f);
    stale_feat[6] = log2f(1.0f + (st_raw[6] > 0.0f ? st_raw[6] : 0.0f)) / 3.0f;

    /* Zero-mean Differential Circular World-Frame Price-Tape Memory (W=64 half-ticks) for i0 */
    int m0 = ((int)m_prev[0] + (int)lrintf(e_inst[0])) & (W_RING - 1);
    m_prev[0] = (double)m0;

    float vis_b[W_RING] = {0}, vis_a[W_RING] = {0}, val_b[W_RING] = {0}, val_a[W_RING] = {0};
    for (int k = 0; k < 10; k++) {
        int pb = (m0 - db_int[0][k]) & (W_RING - 1);
        int pa = (m0 + da_int[0][k]) & (W_RING - 1);
        vis_b[pb] += 1.0f;
        vis_a[pa] += 1.0f;
        val_b[pb] += sigm(2.0f * lrel_b[0][k]);
        val_a[pa] += sigm(2.0f * lrel_a[0][k]);
    }
    for (int p = 0; p < W_RING; p++) {
        float vb_f = vis_b[p] > 1.0f ? 1.0f : vis_b[p];
        float va_f = vis_a[p] > 1.0f ? 1.0f : vis_a[p];
        world_h[p] = (double)((0.96f - 0.26f * vb_f) * (float)world_h[p] + 0.30f * val_b[p]);
        world_h[W_RING + p] = (double)((0.96f - 0.26f * va_f) * (float)world_h[W_RING + p] + 0.30f * val_a[p]);
    }
    float world_diff[N_OFF];
    for (int k = 0; k < N_OFF; k++) {
        int idx = (m0 + OFFSETS[k]) & (W_RING - 1);
        world_diff[k] = (float)world_h[idx] - (float)world_h[W_RING + idx];
    }

    /* Assemble side_feats[2] (141 dims per side) */
    for (int ik = 0; ik < 2; ik++) {
        int px0 = ik ? 52 : 0, vo0 = ik ? 74 : 22, ub0 = ik ? 2 : 0;
        for (int sd = 0; sd < 2; sd++) {
            float *dst = (sd == 0) ? sb[ik] : sa[ik];
            int px = px0 + 11 * sd, vo = vo0 + 11 * sd, ub = ub0 + sd;
            for (int c = 0; c < 11; c++) {
                dst[c] = base[px + c];
                dst[11 + c] = base[NF + px + c];
                dst[22 + c] = base[vo + c];
                dst[33 + c] = base[NF + vo + c];
            }
            for (int c = 0; c < 44; c++) dst[44 + c] = base[224 + 44 * ub + c];
            int p = 88;
            const float *pg = (sd == 0) ? pgap_b[ik] : pgap_a[ik];
            const float *lr = (sd == 0) ? lrel_b[ik] : lrel_a[ik];
            const float *qs = (sd == 0) ? qsh_b[ik] : qsh_a[ik];
            const float *df = (sd == 0) ? df_b[ik] : df_a[ik];
            const float *nw = (sd == 0) ? new_b[ik] : new_a[ik];
            const float *fc = (sd == 0) ? fcum_b[ik] : fcum_a[ik];
            for (int k = 0; k < 10; k++) dst[p++] = pg[k];
            for (int k = 0; k < 10; k++) dst[p++] = lr[k];
            for (int k = 0; k < 3; k++) dst[p++] = qs[k];
            dst[p++] = (sd == 0) ? eb_inst[ik] : ea_inst[ik];
            dst[p++] = tail_flag[2 * ik + sd];
            for (int k = 0; k < 10; k++) dst[p++] = df[k];
            for (int k = 0; k < 10; k++) dst[p++] = nw[k];
            for (int g = 0; g < 8; g++) dst[p++] = fc[g];
        }
    }

    /* Assemble pair0 (76) and pair1 (57) */
    {
        int p = 0;
        pair0[p++] = log2f(spr_inst[0]) - 1.0f;
        pair0[p++] = asym_inst[0] * 0.25f;
        for (int k = 0; k < 10; k++) pair0[p++] = limb_rk[0][k];
        for (int g = 0; g < 8; g++) pair0[p++] = p_imb[0][g];
        pair0[p++] = ofi_1[0];
        pair0[p++] = ofi_w[0];
        pair0[p++] = micro_inst[0];
        pair0[p++] = l2_vac[0][0];
        pair0[p++] = l2_vac[0][1];
        for (int j = 0; j < 16; j++) pair0[p++] = tr_feat[0][j];
        for (int j = 0; j < N_OFF; j++) pair0[p++] = world_diff[j];
        for (int j = 0; j < 8; j++) pair0[p++] = base[44 + j];
        for (int j = 0; j < 8; j++) pair0[p++] = base[156 + j];
    }
    {
        int p = 0;
        pair1[p++] = log2f(spr_inst[1]) - 1.0f;
        pair1[p++] = asym_inst[1] * 0.25f;
        for (int k = 0; k < 10; k++) pair1[p++] = limb_rk[1][k];
        for (int g = 0; g < 8; g++) pair1[p++] = p_imb[1][g];
        pair1[p++] = ofi_1[1];
        pair1[p++] = ofi_w[1];
        pair1[p++] = micro_inst[1];
        pair1[p++] = l2_vac[1][0];
        pair1[p++] = l2_vac[1][1];
        for (int j = 0; j < 16; j++) pair1[p++] = tr_feat[1][j];
        for (int j = 0; j < 8; j++) pair1[p++] = base[96 + j];
        for (int j = 0; j < 8; j++) pair1[p++] = base[208 + j];
    }

    /* Assemble glob (24) */
    {
        int p = 0;
        for (int j = 0; j < 8; j++) glob[p++] = base[104 + j];
        for (int j = 0; j < 8; j++) glob[p++] = base[216 + j];
        for (int s = 0; s < N_STALE; s++) glob[p++] = stale_feat[s];
        glob[p++] = clampf((e_inst[1] - e_inst[0]) * 0.5f, -4.0f, 4.0f);
    }

    *spr_i0_out = spr_inst[0];
    FE_S[0] = 0.0;
}

/* Per-model forward step for WorldLOB2Net (supports cell_type 0 = MinGRU and cell_type 1 = RGLRU).
 * Header per model (8 ints): d, H, L, K, s_hid, inst_hid, cell_type, fp16_spatial
 * Wf layout (float32):
 *   mw_by_reg[4]
 *   w15_by_reg[4]
 *   m1r[4 * 2 * 15]   (120)
 *   m0r[4 * 2 * 15]   (120)
 *   i0_Sc[2 * 141], i1_Sc[2 * 141]
 *   b_bid[s_hid], b_ask[s_hid]
 *   b_book0[2*inst_hid], b_book1[2*inst_hid]   (direct Linear bias — NO input LayerNorm in v2!)
 *   b_cproj[d], b_cglu_fused[2*d]              (cross_norm fused into cross_glu Linear!)
 *   b_rinp[d]
 *   per layer l = 0..L-1:
 *     n1_w[d], n1_b[d]
 *     if K > 0: cw[K * d], cb[d]   (stored as [K][d] time-major!)
 *     b_cell[(cell_type ? 4*H : 2*H)], b_out[d]
 *     b_mlp_fused[2*d]             (n2 fused into mlp Linear!)
 *   b_head_fused[94]               (head_norm fused into head Linear!)
 *
 * Wh layout (fp16):
 *   W_bid[s_hid, 141], W_ask[s_hid, 141]
 *   W_book0[2*inst_hid, 2*s_hid + 76], W_book1[2*inst_hid, 2*s_hid + 57]
 *   W_cproj[d, 2*inst_hid + 24], W_cglu_fused[2*d, d]
 *   W_rinp[d, d]
 *   per layer l = 0..L-1:
 *     W_cell[(cell_type ? 4*H : 2*H), d], W_out[d, H], W_mlp_fused[2*d, d]
 *   W_head_fused[94, d]
 */
void wlob2_step(
    int nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp,
    const float *x_raw, float *out
) {
    float sb[2][SIDE_DIM], sa[2][SIDE_DIM], pair0[PAIR0_DIM], pair1[PAIR1_DIM], glob[GLOB_DIM], spr_i0 = 1.0f;
    wlob2_fe_compute(reg, um_var, dscale, FT_d, FT_pnl, FE_S, x_raw, sb, sa, pair0, pair1, glob, &spr_i0);

    float acc0 = 0.0f, acc1 = 0.0f;
    float s_sc[SIDE_DIM], eb0[96], ea0[96], eb1[96], ea1[96];
    float bk0_in[192 + PAIR0_DIM], bk1_in[192 + PAIR1_DIM], bk_buf[512];
    float cr_in[512 + GLOB_DIM], f_sp[384], z[384], nz[384], u_conv[384], cell_buf[2048], h_tmp[512], head_nm[384], lg[2 * NB_TOT];

    for (int m = 0; m < nm; m++) {
        int d = hdr[8 * m + 0], H = hdr[8 * m + 1], L = hdr[8 * m + 2], K = hdr[8 * m + 3];
        int s_hid = hdr[8 * m + 4], inst_hid = hdr[8 * m + 5], ctype = hdr[8 * m + 6], fp16_sp = hdr[8 * m + 7];
        const float *F = Wfp[m];
        const uint16_t *W = Whp[m];
        float *S = Sp[m];

        float mw = F[reg]; F += 4;
        if (fabsf(mw) < 1e-8f) continue;
        float w15 = F[reg]; F += 4;
        const float *m1r_reg = F + reg * (2 * NB_Y); F += 4 * 2 * NB_Y;
        const float *m0r_reg = F + reg * (2 * NB_Y); F += 4 * 2 * NB_Y;

        const float *i0_Sc = F; F += 2 * SIDE_DIM;
        const float *i1_Sc = F; F += 2 * SIDE_DIM;
        const float *b_bid = F; F += s_hid;
        const float *b_ask = F; F += s_hid;
        const float *b_bk0 = F; F += 2 * inst_hid;
        const float *b_bk1 = F; F += 2 * inst_hid;
        const float *b_cproj = F; F += d;
        const float *b_cglu = F; F += 2 * d;
        const float *b_rinp = F; F += d;

        /* 1. Untied Bid/Ask encoders */
        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sb[0][i] * i0_Sc[i];
        matvec_q8(W, b_bid, s_sc, eb0, s_hid, SIDE_DIM, fp16_sp);
        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sb[1][i] * i1_Sc[i];
        matvec_q8(W, b_bid, s_sc, eb1, s_hid, SIDE_DIM, fp16_sp);
        W += s_hid * SIDE_DIM;

        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sa[0][i] * i0_Sc[SIDE_DIM + i];
        matvec_q8(W, b_ask, s_sc, ea0, s_hid, SIDE_DIM, fp16_sp);
        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sa[1][i] * i1_Sc[SIDE_DIM + i];
        matvec_q8(W, b_ask, s_sc, ea1, s_hid, SIDE_DIM, fp16_sp);
        W += s_hid * SIDE_DIM;

        {
            int i = 0;
            for (; i + 8 <= s_hid; i += 8) {
                _mm256_storeu_ps(bk0_in + i, gelu256_ps(_mm256_loadu_ps(eb0 + i)));
                _mm256_storeu_ps(bk0_in + s_hid + i, gelu256_ps(_mm256_loadu_ps(ea0 + i)));
                _mm256_storeu_ps(bk1_in + i, gelu256_ps(_mm256_loadu_ps(eb1 + i)));
                _mm256_storeu_ps(bk1_in + s_hid + i, gelu256_ps(_mm256_loadu_ps(ea1 + i)));
            }
            for (; i < s_hid; i++) {
                bk0_in[i] = gelu(eb0[i]);
                bk0_in[s_hid + i] = gelu(ea0[i]);
                bk1_in[i] = gelu(eb1[i]);
                bk1_in[s_hid + i] = gelu(ea1[i]);
            }
        }
        memcpy(bk0_in + 2 * s_hid, pair0, PAIR0_DIM * sizeof(float));
        memcpy(bk1_in + 2 * s_hid, pair1, PAIR1_DIM * sizeof(float));

        /* 2. Paired Book GLU blocks (NO input LayerNorm barcode amplification!) */
        int in0 = 2 * s_hid + PAIR0_DIM;
        int in1 = 2 * s_hid + PAIR1_DIM;
        matvec_q8(W, b_bk0, bk0_in, bk_buf, 2 * inst_hid, in0, fp16_sp);
        W += (2 * inst_hid) * in0;
        {
            int i = 0;
            for (; i + 8 <= inst_hid; i += 8)
                _mm256_storeu_ps(cr_in + i, _mm256_mul_ps(_mm256_loadu_ps(bk_buf + i), sigm256_ps(_mm256_loadu_ps(bk_buf + inst_hid + i))));
            for (; i < inst_hid; i++) cr_in[i] = bk_buf[i] * sigm(bk_buf[inst_hid + i]);
        }

        matvec_q8(W, b_bk1, bk1_in, bk_buf, 2 * inst_hid, in1, fp16_sp);
        W += (2 * inst_hid) * in1;
        {
            int i = 0;
            for (; i + 8 <= inst_hid; i += 8)
                _mm256_storeu_ps(cr_in + inst_hid + i, _mm256_mul_ps(_mm256_loadu_ps(bk_buf + i), sigm256_ps(_mm256_loadu_ps(bk_buf + inst_hid + i))));
            for (; i < inst_hid; i++) cr_in[inst_hid + i] = bk_buf[i] * sigm(bk_buf[inst_hid + i]);
        }

        memcpy(cr_in + 2 * inst_hid, glob, GLOB_DIM * sizeof(float));

        /* 3. Cross-Book & Clock Block */
        int cr_dim = 2 * inst_hid + GLOB_DIM;
        matvec_q8(W, b_cproj, cr_in, f_sp, d, cr_dim, fp16_sp);
        W += d * cr_dim;
        lnorm0(f_sp, nz, d);
        if (fp16_sp) matvec_q8(W, b_cglu, nz, cell_buf, 2 * d, d, fp16_sp);
        else matvec_q8_ln(W, b_cglu, nz, cell_buf, 2 * d, d);
        W += 2 * d * d;
        {
            int i = 0;
            for (; i + 8 <= d; i += 8)
                _mm256_storeu_ps(f_sp + i, _mm256_fmadd_ps(_mm256_loadu_ps(cell_buf + i), sigm256_ps(_mm256_loadu_ps(cell_buf + d + i)), _mm256_loadu_ps(f_sp + i)));
            for (; i < d; i++) f_sp[i] += cell_buf[i] * sigm(cell_buf[d + i]);
        }

        /* 4. Recurrent Backbone (MinGRUNet or RGLRUNet) */
        matvec_q8(W, b_rinp, f_sp, z, d, d, fp16_sp);
        W += d * d;

        float *h_base = S;
        float *c_base = S + L * H;
        int c_stride = (K > 1) ? (K - 1) * d : 0;

        for (int l = 0; l < L; l++) {
            float *hl = h_base + l * H;
            const float *n1_w = F; F += d;
            const float *n1_b = F; F += d;
            lnorm_wb(z, n1_w, n1_b, nz, d);

            const float *u_ptr = nz;
            if (K > 0) {
                const float *cw = F; F += K * d;
                const float *cb = F; F += d;
                float *cache = c_base + l * c_stride;
                int i = 0;
                for (; i + 8 <= d; i += 8) {
                    __m256 acc = _mm256_fmadd_ps(_mm256_loadu_ps(cw + (K - 1) * d + i), _mm256_loadu_ps(nz + i), _mm256_loadu_ps(cb + i));
                    for (int j = 0; j < K - 1; j++)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(cw + j * d + i), _mm256_loadu_ps(cache + j * d + i), acc);
                    _mm256_storeu_ps(u_conv + i, acc);
                }
                for (; i < d; i++) {
                    float acc = cb[i] + cw[(K - 1) * d + i] * nz[i];
                    for (int j = 0; j < K - 1; j++) acc += cw[j * d + i] * cache[j * d + i];
                    u_conv[i] = acc;
                }
                if (K > 2) memmove(cache, cache + d, (size_t)(K - 2) * d * sizeof(float));
                if (K > 1) memcpy(cache + (K - 2) * d, nz, (size_t)d * sizeof(float));
                u_ptr = u_conv;
            }

            int crows = ctype ? 4 * H : 2 * H;
            const float *b_cell = F; F += crows;
            matvec_q8_ln(W, b_cell, u_ptr, cell_buf, crows, d);
            W += crows * d;

            if (ctype == 0) {
                int j = 0;
                __m256 zero = _mm256_setzero_ps(), half = _mm256_set1_ps(0.5f);
                for (; j + 8 <= H; j += 8) {
                    __m256 hx = _mm256_loadu_ps(cell_buf + H + j);
                    __m256 g = _mm256_blendv_ps(sigm256_ps(hx), _mm256_add_ps(hx, half), _mm256_cmp_ps(hx, zero, _CMP_GE_OQ));
                    __m256 hp = _mm256_loadu_ps(hl + j);
                    __m256 hn = _mm256_fmadd_ps(sigm256_ps(_mm256_loadu_ps(cell_buf + j)), _mm256_sub_ps(g, hp), hp);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, hn);
                }
                for (; j < H; j++) {
                    float hx = cell_buf[H + j];
                    float g = hx >= 0.0f ? hx + 0.5f : sigm(hx);
                    hl[j] += sigm(cell_buf[j]) * (g - hl[j]);
                    h_tmp[j] = hl[j];
                }
            } else {
                int j = 0;
                __m256 one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-6f);
                for (; j + 8 <= H; j += 8) {
                    __m256 a = sigm256_ps(_mm256_loadu_ps(cell_buf + j));
                    __m256 ig = sigm256_ps(_mm256_loadu_ps(cell_buf + H + j));
                    __m256 cand = tanh256_ps(_mm256_loadu_ps(cell_buf + 2 * H + j));
                    __m256 oma2 = _mm256_max_ps(_mm256_fnmadd_ps(a, a, one), eps);
                    __m256 b_val = _mm256_mul_ps(_mm256_sqrt_ps(oma2), _mm256_mul_ps(ig, cand));
                    __m256 hn = _mm256_fmadd_ps(a, _mm256_loadu_ps(hl + j), b_val);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, _mm256_mul_ps(hn, silu256_ps(_mm256_loadu_ps(cell_buf + 3 * H + j))));
                }
                for (; j < H; j++) {
                    float a = sigm(cell_buf[j]);
                    float ig = sigm(cell_buf[H + j]);
                    float cand = tanhf(cell_buf[2 * H + j]);
                    float b_val = sqrtf(fmaxf(1.0f - a * a, 1e-6f)) * (ig * cand);
                    hl[j] = a * hl[j] + b_val;
                    h_tmp[j] = hl[j] * siluf(cell_buf[3 * H + j]);
                }
            }

            const float *b_out = F; F += d;
            matvec_q8(W, b_out, h_tmp, cell_buf, d, H, 0);
            W += d * H;
            for (int i = 0; i < d; i++) z[i] += cell_buf[i];

            const float *b_mlp = F; F += 2 * d;
            lnorm0(z, nz, d);
            matvec_q8_ln(W, b_mlp, nz, cell_buf, 2 * d, d);
            W += 2 * d * d;
            {
                int i = 0;
                for (; i + 8 <= d; i += 8)
                    _mm256_storeu_ps(z + i, _mm256_fmadd_ps(_mm256_loadu_ps(cell_buf + i), sigm256_ps(_mm256_loadu_ps(cell_buf + d + i)), _mm256_loadu_ps(z + i)));
                for (; i < d; i++) z[i] += cell_buf[i] * sigm(cell_buf[d + i]);
            }
        }

        /* 5. Dual-Grid (15 y-space EDGES + 32 spread-equivariant ZHEAD = 47 bins/target) Readout (exact fp16) */
        const float *b_head = F;
        lnorm0(z, head_nm, d);
        matvec16(W, b_head, head_nm, lg, 2 * NB_TOT, d);

        float u_r = Z_UNITS[reg];
        for (int t = 0; t < 2; t++) {
            const float *lt_y = lg + t * NB_TOT;
            const float *lt_z = lt_y + NB_Y;
            const float *m1_t = m1r_reg + t * NB_Y;
            const float *m0_t = m0r_reg + t * NB_Y;

            float mx_y = -1e30f;
            for (int c = 0; c < NB_Y; c++) if (lt_y[c] > mx_y) mx_y = lt_y[c];
            float ey_buf[16];
            _mm256_storeu_ps(ey_buf, exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(lt_y), _mm256_set1_ps(mx_y))));
            float lt_y_tail[8] = {0};
            for (int c = 8; c < NB_Y; c++) lt_y_tail[c - 8] = lt_y[c];
            _mm256_storeu_ps(ey_buf + 8, exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(lt_y_tail), _mm256_set1_ps(mx_y))));
            float s1_y = 0.0f, s0_y = 0.0f, se_y = 0.0f;
            for (int c = 0; c < NB_Y; c++) {
                float e = ey_buf[c];
                se_y += e;
                s1_y += e * m1_t[c];
                s0_y += e * m0_t[c];
            }
            float p_y = (s1_y / se_y) / (s0_y / se_y + 1e-4f);

            float mx_z = -1e30f;
            for (int c = 0; c < NB_Z; c++) if (lt_z[c] > mx_z) mx_z = lt_z[c];
            __m256 vmx_z = _mm256_set1_ps(mx_z), vu_r = _mm256_set1_ps(u_r), vspr = _mm256_set1_ps(spr_i0);
            __m256 vlo = _mm256_set1_ps(-2.0f), vhi = _mm256_set1_ps(2.0f), vsgn = _mm256_set1_ps(-0.0f);
            __m256 vse_z = _mm256_setzero_ps(), vs1_z = _mm256_setzero_ps(), vs0_z = _mm256_setzero_ps();
            for (int c = 0; c < NB_Z; c += 8) {
                __m256 ve = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(lt_z + c), vmx_z));
                __m256 vyk = _mm256_max_ps(vlo, _mm256_min_ps(vhi, _mm256_mul_ps(vu_r, _mm256_sub_ps(_mm256_loadu_ps(Z32_V2_GRID + c), vspr))));
                __m256 vayk = _mm256_andnot_ps(vsgn, vyk);
                vse_z = _mm256_add_ps(vse_z, ve);
                vs0_z = _mm256_fmadd_ps(ve, vayk, vs0_z);
                vs1_z = _mm256_fmadd_ps(ve, _mm256_mul_ps(vayk, vyk), vs1_z);
            }
            float se_z = hsum256_ps(vse_z), s1_z = hsum256_ps(vs1_z), s0_z = hsum256_ps(vs0_z);
            float p_z = (s1_z / se_z) / (s0_z / se_z + 1e-4f);

            float p = w15 * p_y + (1.0f - w15) * p_z;
            if (t == 0) acc0 += mw * p;
            else acc1 += mw * p;
        }
    }
    out[0] = guard(acc0);
    out[1] = guard(acc1);
}
