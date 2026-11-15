/* wlob4_c.c: Universal Fast AVX-512 VNNI + AVX2 C Inference Engine for:
 *   - WorldLOB4Net (RGLRUv4 soft-convex fp32 + RegimeFiLM + Event-Clocked Memory + Z_lead + HZ5)
 *   - WorldLOB3Net (RGLRUv3 fp32 + HZ3)
 *   - WorldLOB2Net (RGLRUv2 bf16-gate parity + MinGRU)
 *
 * Key properties:
 *   1. Strict superset frontend wlob4_fe_compute() runs ONCE per row across all models in an engine
 *      (supports WorldLOB4 gdim=67, WorldLOB3 gdim=56, and WorldLOB2 gdim=24 simultaneously!).
 *   2. Runtime-dispatched AVX-512 VNNI (vpdpbusd / vpdpwssd on Zen 4 EPYC 9224) + AVX2 fallback:
 *      produces bit-for-bit identical int32 dot products while cutting matvec time on Zen 4.
 *   3. Portable f16_to_f32 via F16C _mm_cvtph_ps (compatible with GCC 7..14).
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
#define N_HP_RAW 10
#define N_HP 20
#define N_FLOW_RAW 7
#define N_FLOW 28
#define N_ZL 6
#define N_EVQ 8
#define SIDE_DIM_V2 141
#define SIDE_DIM_V3 155
#define PAIR0_DIM 76
#define PAIR1_DIM 57
#define GLOB_DIM_V2 24
#define GLOB_DIM_V3 56
#define GLOB_DIM_V4 67
#define NB_Y 15
#define NB_Z 32
#define NB_TOT 47
#define HDR_STRIDE 12

static inline float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline float fast_lnf_pos(float x) {
    uint32_t ux;
    memcpy(&ux, &x, 4);
    int e = (int)(ux >> 23) - 127;
    ux = (ux & 0x007fffffu) | 0x3f800000u;
    float m;
    memcpy(&m, &ux, 4);
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float poly = 1.0f + t2 * (0.33333333f + t2 * (0.20000000f + t2 * 0.14285714f));
    return (float)e * 0.69314718056f + 2.0f * t * poly;
}

static inline float fast_log2f_pos(float x) {
    uint32_t ux;
    memcpy(&ux, &x, 4);
    int e = (int)(ux >> 23) - 127;
    ux = (ux & 0x007fffffu) | 0x3f800000u;
    float m;
    memcpy(&m, &ux, 4);
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float poly = 1.0f + t2 * (0.33333333f + t2 * (0.20000000f + t2 * 0.14285714f));
    return (float)e + (2.88539008178f * t) * poly;
}

static inline float fast_asinhf(float x) {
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
        y = fast_lnf_pos(ax) + 0.69314718056f;
    } else {
        y = fast_lnf_pos(ax + sqrtf(ax * ax + 1.0f));
    }
    uint32_t uy;
    memcpy(&uy, &y, 4);
    uy |= sign;
    memcpy(&y, &uy, 4);
    return y;
}

static inline double fast_exp_neg_d(double u) {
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

static inline double ndtr99_fast(double z) {
    if (z <= -6.2) return 0.0;
    if (z >= 6.2) return 99.0;
    double x = -z * 0.70710678118654752440;
    double ax = fabs(x);
    double t = 1.0 / (1.0 + 0.5 * ax);
    double poly = 1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
                  t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                  t * (-0.82215223 + t * 0.17087277)))))));
    double erfc_ax = t * fast_exp_neg_d(ax * ax + 1.26551223 - t * poly);
    double erfc_x = (x >= 0.0) ? erfc_ax : (2.0 - erfc_ax);
    return 49.5 * erfc_x;
}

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

static inline float fast_expf(float x) {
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

static inline float sigm(float v) { return 1.0f / (1.0f + fast_expf(-clampf(v, -20.0f, 20.0f))); }
static inline float siluf(float v) { return v * sigm(v); }
static inline float gelu(float v) {
    float x = v * 0.70710678f;
    float ax = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erf_ax = 1.0f - p * fast_expf(-ax * ax);
    float erf_x = (x >= 0.0f) ? erf_ax : -erf_ax;
    return 0.5f * v * (1.0f + erf_x);
}

static inline __m256 rcp_nr256_ps(__m256 d) {
    __m256 r = _mm256_rcp_ps(d);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}

static inline __m256 sigm256_ps(__m256 v) {
    __m256 nv = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), v), _mm256_set1_ps(20.0f)), _mm256_set1_ps(-20.0f));
    return rcp_nr256_ps(_mm256_add_ps(_mm256_set1_ps(1.0f), exp256_ps(nv)));
}

static inline __m256 silu256_ps(__m256 v) { return _mm256_mul_ps(v, sigm256_ps(v)); }
static inline __m256 tanh256_ps(__m256 v) {
    return _mm256_fmsub_ps(_mm256_set1_ps(2.0f), sigm256_ps(_mm256_add_ps(v, v)), _mm256_set1_ps(1.0f));
}

static inline __m256 bf16_round256_ps(__m256 v) {
    __m256i u = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i rnd = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
    return _mm256_castsi256_ps(_mm256_and_si256(_mm256_add_epi32(u, rnd), _mm256_set1_epi32((int)0xffff0000u)));
}

static inline float bf16_round_ss(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&v, &u, 4);
    return v;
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

/* Per-matrix int8 weight cache (cp padded to 64 bytes for both AVX-512 VNNI and AVX2) */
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
static int vnni_mode = -1;  /* -1 = uninitialized, 0 = AVX2, 1 = AVX-512 VNNI */

static inline int has_vnni(void) {
    if (vnni_mode >= 0) return vnni_mode;
#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
    const char *force = getenv("WLOB_NO_VNNI");
    if (force && force[0] == '1') {
        vnni_mode = 0;
        return 0;
    }
    __builtin_cpu_init();
    vnni_mode = (__builtin_cpu_supports("avx512f") &&
                 __builtin_cpu_supports("avx512bw") &&
                 __builtin_cpu_supports("avx512vl") &&
                 __builtin_cpu_supports("avx512vnni")) ? 1 : 0;
#else
    vnni_mode = 0;
#endif
    return vnni_mode;
}

int wlob4_has_vnni(void) { return has_vnni(); }

void wlob4_q8_reset(void) {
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
            q->cp = (cols + 63) / 64 * 64;
            int R8 = (rows + 7) / 8 * 8;
            q->w = aligned_alloc(64, (size_t)R8 * q->cp);
            memset(q->w, 0, (size_t)R8 * q->cp);
            q->rs = calloc(R8, sizeof(float));
            q->rsum = calloc(R8, sizeof(int32_t));
            for (int r = 0; r < rows; r++) {
                float m = 1e-12f;
                for (int c = 0; c < cols; c++) {
                    float a = fabsf(f16_to_f32(W[(long)r * cols + c]));
                    if (a > m) m = a;
                }
                float sc = m / 127.0f;
                q->rs[r] = sc;
                int32_t su = 0;
                for (int c = 0; c < cols; c++) {
                    int v = (int)lrintf(f16_to_f32(W[(long)r * cols + c]) / sc);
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

#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void q8_u8_dot_vnni(const Q8 *q, const float *b, float *y, int rows, float sx) {
    int cp = q->cp;
    for (int r = 0; r < rows; r += 8) {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        __m512i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *w = q->w + (long)r * cp;
        for (int k = 0; k < cp; k += 64) {
            __m512i xv = _mm512_load_si512((const void *)(q8x_u8 + k));
            a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_loadu_si512((const void *)(w + k)));
            a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_loadu_si512((const void *)(w + cp + k)));
            a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_loadu_si512((const void *)(w + 2 * cp + k)));
            a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_loadu_si512((const void *)(w + 3 * cp + k)));
            a4 = _mm512_dpbusd_epi32(a4, xv, _mm512_loadu_si512((const void *)(w + 4 * cp + k)));
            a5 = _mm512_dpbusd_epi32(a5, xv, _mm512_loadu_si512((const void *)(w + 5 * cp + k)));
            a6 = _mm512_dpbusd_epi32(a6, xv, _mm512_loadu_si512((const void *)(w + 6 * cp + k)));
            a7 = _mm512_dpbusd_epi32(a7, xv, _mm512_loadu_si512((const void *)(w + 7 * cp + k)));
        }
        __m256i sum32 = _mm256_setr_epi32(
            _mm512_reduce_add_epi32(a0), _mm512_reduce_add_epi32(a1),
            _mm512_reduce_add_epi32(a2), _mm512_reduce_add_epi32(a3),
            _mm512_reduce_add_epi32(a4), _mm512_reduce_add_epi32(a5),
            _mm512_reduce_add_epi32(a6), _mm512_reduce_add_epi32(a7)
        );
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void q8_s16_dot_vnni(const Q8 *q, const float *b, float *y, int rows, float sx) {
    int cp = q->cp;
    for (int r = 0; r < rows; r += 8) {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        __m512i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *w = q->w + (long)r * cp;
        for (int k = 0; k < cp; k += 32) {
            __m512i xv = _mm512_load_si512((const void *)(q16x + k));
            a0 = _mm512_dpwssd_epi32(a0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + k))), xv);
            a1 = _mm512_dpwssd_epi32(a1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + cp + k))), xv);
            a2 = _mm512_dpwssd_epi32(a2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + 2 * cp + k))), xv);
            a3 = _mm512_dpwssd_epi32(a3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + 3 * cp + k))), xv);
            a4 = _mm512_dpwssd_epi32(a4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + 4 * cp + k))), xv);
            a5 = _mm512_dpwssd_epi32(a5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + 5 * cp + k))), xv);
            a6 = _mm512_dpwssd_epi32(a6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + 6 * cp + k))), xv);
            a7 = _mm512_dpwssd_epi32(a7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(w + 7 * cp + k))), xv);
        }
        __m256i sum32 = _mm256_setr_epi32(
            _mm512_reduce_add_epi32(a0), _mm512_reduce_add_epi32(a1),
            _mm512_reduce_add_epi32(a2), _mm512_reduce_add_epi32(a3),
            _mm512_reduce_add_epi32(a4), _mm512_reduce_add_epi32(a5),
            _mm512_reduce_add_epi32(a6), _mm512_reduce_add_epi32(a7)
        );
        __m256 fv = _mm256_cvtepi32_ps(sum32);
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
#endif

static void matvec_q8_ln(const uint16_t *W, const float *b, const float *x, float *y, int rows, int cols) {
    Q8 *q = q8get(W, rows, cols);
    if (!q || cols > 4096) {
        for (int r = 0; r < rows; r++) {
            float t = 0.0f;
            for (int c = 0; c < cols; c++) t += f16_to_f32(W[(long)r * cols + c]) * x[c];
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

#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
    if (has_vnni()) {
        q8_u8_dot_vnni(q, b, y, rows, sx);
        return;
    }
#endif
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
        for (; c < cols; c++) t += f16_to_f32(w[c]) * x[c];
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

#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
    if (has_vnni()) {
        q8_s16_dot_vnni(q, b, y, rows, sx);
        return;
    }
#endif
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

static const int OFFSETS[N_OFF] = {-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12};
static const double GRID_D[8] = {1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0};
static const float Z32_V2_GRID[NB_Z] = {
    -28.f, -22.f, -18.f, -16.f, -14.f, -12.f, -10.f, -8.f, -6.f, -4.f, -2.f,
    0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f,
    18.f, 20.f, 24.f, 30.f
};
static const float Z_UNITS[4] = {0.125f, 0.241f, 0.469f, 0.657f};
static const float FLOW_DEC[4] = {7.0f / 8.0f, 31.0f / 32.0f, 127.0f / 128.0f, 511.0f / 512.0f};
static const float FLOW_INV_RT[4] = {0.3535533906f, 0.1767766953f, 0.0883883476f, 0.0441941738f};

static double EXP_Q_LUT[256];
static float LOG2_INT_LUT[257];
static int wlob4_lut_init = 0;

static void init_wlob4_luts(void) {
    for (int i = 0; i < 256; i++) EXP_Q_LUT[i] = exp(-0.25 * (double)i);
    LOG2_INT_LUT[0] = 0.0f;
    for (int i = 1; i <= 256; i++) LOG2_INT_LUT[i] = (float)log2((double)i);
    wlob4_lut_init = 1;
}

static inline double gk_eval_fast(double z, const double *tab) {
    double pc = ndtr99_fast(z);
    int j = (int)pc;
    if (j < 0) j = 0;
    if (j > 98) j = 98;
    return tab[j] + (pc - (double)j) * (tab[j + 1] - tab[j]);
}

/* FE_S (double[576]):
 *   [0]        is_first
 *   [1..112]   prev_x[112]
 *   [113..156] n0_prev[4*11]
 *   [157..176] db_prev[2*10]
 *   [177..196] da_prev[2*10]
 *   [197..216] vb_prev[2*10]
 *   [217..236] va_prev[2*10]
 *   [237..243] stale_h[7]
 *   [244]      m0_prev
 *   [245..372] world_h[128]    (v2/v3 0.96 decay)
 *   [373..392] hp_h[20]
 *   [393..420] fl_h[28]
 *   [421..426] zl_h[6]         (v4 self-normalized i1 lead-lag S, Q)
 *   [427..434] evq_h[8]        (v4 event-clocked quote memory at N_ev=3, 12)
 *   [435..562] world4_h[128]   (v4 activity-clocked decay 0.996 - 0.036*act0)
 */
static void wlob4_fe_compute(
    int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const float *x_raw,
    float sb[2][SIDE_DIM_V3], float sa[2][SIDE_DIM_V3],
    float *pair0_v3, float *pair0_v4, float *pair1, float *glob, float *spr_i0_out
) {
    if (!wlob4_lut_init) init_wlob4_luts();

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
    double *hp_h = FE_S + 373;
    double *fl_h = FE_S + 393;
    double *zl_h = FE_S + 421;
    double *evq_h = FE_S + 427;
    double *world4_h = FE_S + 435;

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

    static const int VLO[4] = {22, 33, 74, 85};
    double n_abs[4][11];
    float dn_lat[4][10];
    float lat_act[4];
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
            double pc = ndtr99_fast(xd[lo + c]);
            if (pc < 1.0 || pc > 98.0) any_tail = 1;
            int j = (int)pc;
            if (j < 0) j = 0;
            if (j > 98) j = 98;
            gq[c] = v_cum[j] + (pc - (double)j) * v_sl[j];

            if (um_var == 3) {
                float u = ((float)xd[lo + c] + 2.7f) * (80.0f / 5.4f);
                if (u < 0.0f) u = 0.0f;
                if (u > 80.0f - 1e-4f) u = 80.0f - 1e-4f;
                int jp = (int)u;
                float fr = u - (float)jp;
                const float *pcum = pnl_cum + (bi * 11 + c) * 81;
                g_pnl[c] = pcum[jp] + fr * (pcum[jp + 1] - pcum[jp]);
            }
        }
        tail_flag[bi] = any_tail ? 1.0f : 0.0f;

        double n0[11], dd[11];
        double mx = 0.0, se = 0.0;
        int act_cnt = 0;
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
            double d_rk = acc0 - np;
            if (s >= 1) {
                dn_lat[bi][s - 1] = clampf(fast_asinhf((float)(d_rk * 0.5)) * 0.5f, -4.0f, 4.0f);
                if (fabs(d_rk) > 0.5) act_cnt++;
            }
            dd[s] = d_rk / dsc[s];
            double e = fabs(dd[s]);
            se += e * e;
            if (e > mx) mx = e;
        }
        lat_act[bi] = clampf((float)act_cnt * 0.25f, 0.0f, 2.5f);

        double dom = (mx * mx) / (se + 1e-18);
        int am = 0;
        for (int s = 0; s < 11; s++) {
            if (fabs(dd[s]) == mx) { am = s; break; }
        }
        float *ob = base + 224 + 44 * bi;
        for (int s = 0; s < 11; s++) {
            ob[s] = clampf(fast_asinhf((float)((n0[s] + off[s] - med[s]) / sc[s])), -8.0f, 8.0f);
            ob[11 + s] = clampf(fast_asinhf((float)dd[s]), -6.0f, 6.0f);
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

    float e_inst[2], e_asinh_inst[2], has_tr_inst[2];
    float ofi_1[2], ofi_w[2], spr_inst[2], asym_inst[2], micro_inst[2], tr_diff_inst[2];
    float bm_b_inst[2], bm_a_inst[2], l1_b_inst[2], l1_a_inst[2];
    float lrel_b[2][10], lrel_a[2][10], qsh_b[2][3], qsh_a[2][3], l2_vac[2][2];
    float pgap_b[2][10], pgap_a[2][10], df_b[2][10], df_a[2][10], new_b[2][10], new_a[2][10];
    float eb_inst[2], ea_inst[2], fcum_b[2][8], fcum_a[2][8], limb_rk[2][10], p_imb[2][8], tr_feat[2][16];
    int db_int[2][10], da_int[2][10];

    for (int ik = 0; ik < 2; ik++) {
        int lo = ik ? 52 : 0;
        double gkb[11], gka[11];
        for (int c = 0; c < 11; c++) {
            gkb[c] = gk_eval_fast(xd[lo + c], pq);
            gka[c] = gk_eval_fast(xd[lo + 11 + c], pq);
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
        if (ik == 0) {
            if (is_first || ((e - db[0]) != -db_p[0]) || ((e + da[0]) != da_p[0])) FE_S[563] = 0.0;
            else FE_S[563] += 1.0;
        }

        eb_inst[ik] = clampf(fast_asinhf((float)n_abs[2 * ik][0]) * 0.5f, -6.0f, 6.0f);
        ea_inst[ik] = clampf(fast_asinhf((float)n_abs[2 * ik + 1][0]) * 0.5f, -6.0f, 6.0f);

        double vb[10], va[10], vbp[10], vap[10];
        for (int k = 0; k < 10; k++) {
            vb[k] = n_abs[2 * ik][k + 1] > 0.0 ? n_abs[2 * ik][k + 1] : 0.0;
            va[k] = n_abs[2 * ik + 1][k + 1] > 0.0 ? n_abs[2 * ik + 1][k + 1] : 0.0;
            vbp[k] = is_first ? vb[k] : vb_prev_st[ik * 10 + k];
            vap[k] = is_first ? va[k] : va_prev_st[ik * 10 + k];
            vb_prev_st[ik * 10 + k] = vb[k];
            va_prev_st[ik * 10 + k] = va[k];
        }

        double db_sh9 = db_p[9] + e, da_sh9 = da_p[9] - e;
        double sum_wb_dvb = 0.0, sum_wa_dva = 0.0, sum_w_v = 0.0, sum_vb = 0.0, sum_va = 0.0;
        double dvb0 = 0.0, dva0 = 0.0;
        float lb[10], la[10];
        float sum_lb = 0.0f, sum_la = 0.0f;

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

            df_b[ik][k] = clampf(fast_log2f_pos((float)((vb[k] + 1.0) / (vb_pp + 1.0))), -6.0f, 6.0f) * (1.0f / 3.0f);
            df_a[ik][k] = clampf(fast_log2f_pos((float)((va[k] + 1.0) / (va_pp + 1.0))), -6.0f, 6.0f) * (1.0f / 3.0f);
            new_b[ik][k] = (!hb && !by_b) ? 1.0f : 0.0f;
            new_a[ik][k] = (!ha && !by_a) ? 1.0f : 0.0f;

            double dvb = vb[k] - vb_pp, dva = va[k] - va_pp;
            if (k == 0) { dvb0 = dvb; dva0 = dva; }
            double wb = EXP_Q_LUT[db_int[ik][k] - 1];
            double wa = EXP_Q_LUT[da_int[ik][k] - 1];
            sum_wb_dvb += wb * dvb;
            sum_wa_dva += wa * dva;
            sum_w_v += wb * vb[k] + wa * va[k];
            sum_vb += vb[k];
            sum_va += va[k];

            lb[k] = fast_log2f_pos((float)(vb[k] + 1.0));
            la[k] = fast_log2f_pos((float)(va[k] + 1.0));
            sum_lb += lb[k];
            sum_la += la[k];
            limb_rk[ik][k] = clampf(lb[k] - la[k], -8.0f, 8.0f) * 0.25f;
        }
        ofi_1[ik] = clampf(fast_asinhf((float)((dvb0 - dva0) / (vb[0] + va[0] + 2.0))), -5.0f, 5.0f);
        ofi_w[ik] = clampf(fast_asinhf((float)((sum_wb_dvb - sum_wa_dva) / (sum_w_v + 4.0))), -5.0f, 5.0f);

        bm_b_inst[ik] = 0.1f * sum_lb;
        bm_a_inst[ik] = 0.1f * sum_la;
        l1_b_inst[ik] = lb[0];
        l1_a_inst[ik] = la[0];
        float book_mean = 0.5f * (bm_b_inst[ik] + bm_a_inst[ik]);
        for (int k = 0; k < 10; k++) {
            lrel_b[ik][k] = clampf((lb[k] - book_mean) * (1.0f / 3.0f), -4.0f, 4.0f);
            lrel_a[ik][k] = clampf((la[k] - book_mean) * (1.0f / 3.0f), -4.0f, 4.0f);
        }

        double avg_lv_vol = 0.05 * (sum_vb + sum_va) + 1.0;
        for (int k = 0; k < 3; k++) {
            qsh_b[ik][k] = (float)clampd(vb[k] / avg_lv_vol, 0.0, 6.0) * (1.0f / 3.0f);
            qsh_a[ik][k] = (float)clampd(va[k] / avg_lv_vol, 0.0, 6.0) * (1.0f / 3.0f);
        }
        l2_vac[ik][0] = clampf(fast_log2f_pos((float)((vb[1] + vb[2] + 1.0) / (va[1] + va[2] + 1.0))), -6.0f, 6.0f) * (1.0f / 3.0f);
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
        micro_inst[ik] = (float)((vb[0] - va[0]) / (vb[0] + va[0] + 1.0)) * fast_log2f_pos(spr + 1.0f);

        int b0_cl = db_int[ik][0] > 64 ? 64 : db_int[ik][0];
        int a0_cl = da_int[ik][0] > 64 ? 64 : da_int[ik][0];
        pgap_b[ik][0] = LOG2_INT_LUT[b0_cl] - 1.0f;
        pgap_a[ik][0] = LOG2_INT_LUT[a0_cl] - 1.0f;
        for (int k = 1; k < 10; k++) {
            int bd = db_int[ik][k] - db_int[ik][k - 1];
            int ad = da_int[ik][k] - da_int[ik][k - 1];
            if (bd < 1) bd = 1; else if (bd > 128) bd = 128;
            if (ad < 1) ad = 1; else if (ad > 128) ad = 128;
            pgap_b[ik][k] = LOG2_INT_LUT[bd] - 1.0f;
            pgap_a[ik][k] = LOG2_INT_LUT[ad] - 1.0f;
        }

        double gkd[4], gkt[4];
        for (int c = 0; c < 4; c++) {
            gkd[c] = gk_eval_fast(xd[lo + 44 + c], dG);
            gkt[c] = gk_eval_fast(xd[lo + 48 + c], tG);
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
            tr_feat[ik][4 + j] = clampf(fast_asinhf((float)st_) * 0.5f, -6.0f, 6.0f);
        }
        double x1_buy = dv_raw[0] > 0.0 ? dv_raw[0] : 0.0;
        double x2_sell = dv_raw[2] > 0.0 ? dv_raw[2] : 0.0;
        float td = clampf(fast_asinhf((float)(x1_buy - x2_sell)) * 0.5f, -6.0f, 6.0f);
        tr_diff_inst[ik] = td;
        tr_feat[ik][8] = td;
        tr_feat[ik][9] = clampf(fast_asinhf((float)(x1_buy + x2_sell)) * 0.5f - 1.0f, -3.0f, 5.0f);
        tr_feat[ik][10] = clampf(fast_asinhf((float)(x2_sell / (vb[0] + 1.0))), 0.0f, 5.0f);
        tr_feat[ik][11] = clampf(fast_asinhf((float)(x1_buy / (va[0] + 1.0))), 0.0f, 5.0f);
        double sw_b = -dp_raw[2] - db[0];
        double sw_a = dp_raw[0] - da[0];
        tr_feat[ik][12] = (float)(clampd(sw_b > 0.0 ? sw_b : 0.0, 0.0, 16.0) * 0.25);
        tr_feat[ik][13] = (float)(clampd(sw_a > 0.0 ? sw_a : 0.0, 0.0, 16.0) * 0.25);
        float htr = ((x1_buy + x2_sell) > 0.5) ? 1.0f : 0.0f;
        float eas = clampf(fast_asinhf((float)e), -4.0f, 4.0f);
        has_tr_inst[ik] = htr;
        e_asinh_inst[ik] = eas;
        tr_feat[ik][14] = htr;
        tr_feat[ik][15] = eas;
    }

    /* 1. Event-reset stale-quote accumulators (7) */
    float ev_q0 = (base[110] < -5.0f) ? 1.0f : 0.0f;
    float one_m_ev0 = 1.0f - ev_q0;
    float a_st = one_m_ev0 * 0.99f;
    float b_st[N_STALE] = {
        one_m_ev0, e_inst[1], ofi_w[0], ofi_w[1], tr_diff_inst[0], tr_diff_inst[1], fabsf(e_inst[1])
    };
    float st_raw[N_STALE], stale_feat[N_STALE];
    for (int s = 0; s < N_STALE; s++) {
        float h_now = a_st * (float)stale_h[s] + b_st[s];
        stale_h[s] = (double)h_now;
        st_raw[s] = h_now;
    }
    stale_feat[0] = fast_log2f_pos(1.0f + (st_raw[0] > 0.0f ? st_raw[0] : 0.0f)) * 0.25f;
    for (int s = 1; s < 6; s++) stale_feat[s] = clampf(fast_asinhf(st_raw[s] * 0.5f), -5.0f, 5.0f);
    stale_feat[6] = fast_log2f_pos(1.0f + (st_raw[6] > 0.0f ? st_raw[6] : 0.0f)) * (1.0f / 3.0f);

    /* 2. Exact row-0-initialized High-Pass anomalies (20) */
    float v_hp[N_HP_RAW] = {
        bm_b_inst[0], l1_b_inst[0], bm_a_inst[0], l1_a_inst[0],
        bm_b_inst[1], l1_b_inst[1], bm_a_inst[1], l1_a_inst[1],
        ev_q0, base[107]
    };
    float d_hp64[N_HP_RAW], d_hp512[N_HP_RAW];
    for (int j = 0; j < N_HP_RAW; j++) {
        float h64 = is_first ? v_hp[j] : ((63.0f / 64.0f) * (float)hp_h[j] + (1.0f / 64.0f) * v_hp[j]);
        float h512 = is_first ? v_hp[j] : ((511.0f / 512.0f) * (float)hp_h[N_HP_RAW + j] + (1.0f / 512.0f) * v_hp[j]);
        hp_h[j] = (double)h64;
        hp_h[N_HP_RAW + j] = (double)h512;
        d_hp64[j] = v_hp[j] - h64;
        d_hp512[j] = v_hp[j] - h512;
    }
    float hp_side[4][3] = {
        {clampf(d_hp64[0] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[0] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[1] * (1.0f / 3.0f), -4.0f, 4.0f)},
        {clampf(d_hp64[2] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[2] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[3] * (1.0f / 3.0f), -4.0f, 4.0f)},
        {clampf(d_hp64[4] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[4] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[5] * (1.0f / 3.0f), -4.0f, 4.0f)},
        {clampf(d_hp64[6] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[6] * 0.5f, -4.0f, 4.0f), clampf(d_hp512[7] * (1.0f / 3.0f), -4.0f, 4.0f)},
    };
    float pace_feat[4] = {
        clampf(d_hp64[8] * 2.0f, -4.0f, 4.0f),
        clampf(d_hp512[8] * 2.0f, -4.0f, 4.0f),
        clampf(d_hp64[9], -4.0f, 4.0f),
        clampf(d_hp512[9], -4.0f, 4.0f),
    };

    /* 3. Continuous multi-scale cross-instrument lead-lag & flow basis (28) */
    float f_flow[N_FLOW_RAW] = {
        e_inst[0], e_inst[1], e_inst[1] - e_inst[0],
        ofi_w[0], ofi_w[1], tr_diff_inst[0], tr_diff_inst[1]
    };
    float flow_feat[N_FLOW];
    for (int g = 0; g < 4; g++) {
        float dec = FLOW_DEC[g], inv_rt = FLOW_INV_RT[g];
        for (int c = 0; c < N_FLOW_RAW; c++) {
            int idx = g * N_FLOW_RAW + c;
            float h_now = dec * (float)fl_h[idx] + f_flow[c];
            fl_h[idx] = (double)h_now;
            flow_feat[idx] = clampf(fast_asinhf(h_now * inv_rt) * 0.75f, -5.0f, 5.0f);
        }
    }

    /* 4. v4 Self-Normalized Unabsorbed i1 Lead-Lag t-Stats since ev_q0 (6 states -> 3 features) */
    float v_zl[3] = {e_inst[1], ofi_w[1], tr_diff_inst[1]};
    float a_zl = one_m_ev0 * 0.999f;
    float z_lead_feat[3];
    for (int j = 0; j < 3; j++) {
        float s_now = a_zl * (float)zl_h[j] + one_m_ev0 * v_zl[j];
        float q_now = a_zl * (float)zl_h[3 + j] + one_m_ev0 * (v_zl[j] * v_zl[j]);
        zl_h[j] = (double)s_now;
        zl_h[3 + j] = (double)q_now;
        float q_pos = q_now > 0.0f ? q_now : 0.0f;
        z_lead_feat[j] = clampf(s_now / sqrtf(q_pos + 2.0f), -3.5f, 3.5f);
    }

    /* 5. v4 Pace-Invariant Event-Clocked i0 Quote Memory at N_ev in {3, 12} (8 states -> 8 features) */
    float spr_l0 = fast_log2f_pos(spr_inst[0]) - 1.0f;
    float v_evq[4] = {e_asinh_inst[0], e_asinh_inst[1], micro_inst[0], spr_l0};
    if (is_first) {
        evq_h[0] = 0.0; evq_h[1] = 0.0; evq_h[2] = 0.0; evq_h[3] = (double)spr_l0;
        evq_h[4] = 0.0; evq_h[5] = 0.0; evq_h[6] = 0.0; evq_h[7] = (double)spr_l0;
    }
    float r3 = ev_q0 * (1.0f / 3.0f), r12 = ev_q0 * (1.0f / 12.0f);
    float o_evq[8];
    for (int j = 0; j < 4; j++) {
        float h3 = (1.0f - r3) * (float)evq_h[j] + r3 * v_evq[j];
        float h12 = (1.0f - r12) * (float)evq_h[4 + j] + r12 * v_evq[j];
        evq_h[j] = (double)h3;
        evq_h[4 + j] = (double)h12;
        o_evq[j] = h3;
        o_evq[4 + j] = h12;
    }
    float evq_feat[8];
    for (int j = 0; j < 3; j++) evq_feat[j] = clampf(o_evq[j] * 1.73205081f, -4.0f, 4.0f);
    evq_feat[3] = clampf((spr_l0 - o_evq[3]) * 2.0f, -4.0f, 4.0f);
    for (int j = 0; j < 3; j++) evq_feat[4 + j] = clampf(o_evq[4 + j] * 3.46410162f, -4.0f, 4.0f);
    evq_feat[7] = clampf((spr_l0 - o_evq[7]) * 2.0f, -4.0f, 4.0f);

    /* 6. Circular World-Frame Price-Tape Memory (both v2/v3 0.96 and v4 activity-clocked!) */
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
    float lat_any0 = ((lat_act[0] + lat_act[1]) > 0.05f) ? 1.0f : 0.0f;
    float act0 = clampf(ev_q0 + has_tr_inst[0] + lat_any0, 0.0f, 1.0f);
    float base_dec4 = 0.996f - 0.036f * act0;

    for (int p = 0; p < W_RING; p++) {
        float vb_f = vis_b[p] > 1.0f ? 1.0f : vis_b[p];
        float va_f = vis_a[p] > 1.0f ? 1.0f : vis_a[p];
        world_h[p] = (double)((0.96f - 0.26f * vb_f) * (float)world_h[p] + 0.30f * val_b[p]);
        world_h[W_RING + p] = (double)((0.96f - 0.26f * va_f) * (float)world_h[W_RING + p] + 0.30f * val_a[p]);
        world4_h[p] = (double)((base_dec4 - 0.26f * vb_f) * (float)world4_h[p] + 0.30f * val_b[p]);
        world4_h[W_RING + p] = (double)((base_dec4 - 0.26f * va_f) * (float)world4_h[W_RING + p] + 0.30f * val_a[p]);
    }
    float world_diff3[N_OFF], world_diff4[N_OFF];
    for (int k = 0; k < N_OFF; k++) {
        int idx = (m0 + OFFSETS[k]) & (W_RING - 1);
        world_diff3[k] = (float)world_h[idx] - (float)world_h[W_RING + idx];
        world_diff4[k] = (float)world4_h[idx] - (float)world4_h[W_RING + idx];
    }

    /* Assemble side_feats[2] (155 dims per side; first 141 dims == WorldLOB2Frontend) */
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
            dst[p++] = tail_flag[ub];
            for (int k = 0; k < 10; k++) dst[p++] = df[k];
            for (int k = 0; k < 10; k++) dst[p++] = nw[k];
            for (int g = 0; g < 8; g++) dst[p++] = fc[g];
            for (int k = 0; k < 10; k++) dst[p++] = dn_lat[ub][k];
            dst[p++] = lat_act[ub];
            for (int k = 0; k < 3; k++) dst[p++] = hp_side[ub][k];
        }
    }

    /* Assemble pair0_v3 (76), pair0_v4 (76), and pair1 (57) */
    {
        int p = 0;
        pair0_v3[p++] = spr_l0;
        pair0_v3[p++] = asym_inst[0] * 0.25f;
        for (int k = 0; k < 10; k++) pair0_v3[p++] = limb_rk[0][k];
        for (int g = 0; g < 8; g++) pair0_v3[p++] = p_imb[0][g];
        pair0_v3[p++] = ofi_1[0];
        pair0_v3[p++] = ofi_w[0];
        pair0_v3[p++] = micro_inst[0];
        pair0_v3[p++] = l2_vac[0][0];
        pair0_v3[p++] = l2_vac[0][1];
        for (int j = 0; j < 16; j++) pair0_v3[p++] = tr_feat[0][j];
        int w_off = p;
        for (int j = 0; j < N_OFF; j++) pair0_v3[p++] = world_diff3[j];
        for (int j = 0; j < 8; j++) pair0_v3[p++] = base[44 + j];
        for (int j = 0; j < 8; j++) pair0_v3[p++] = base[156 + j];
        memcpy(pair0_v4, pair0_v3, PAIR0_DIM * sizeof(float));
        for (int j = 0; j < N_OFF; j++) pair0_v4[w_off + j] = world_diff4[j];
    }
    {
        int p = 0;
        pair1[p++] = fast_log2f_pos(spr_inst[1]) - 1.0f;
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

    /* Assemble glob (67 dims: prefix 24 == v2, prefix 56 == v3, full 67 == v4) */
    {
        int p = 0;
        for (int j = 0; j < 8; j++) glob[p++] = base[104 + j];
        for (int j = 0; j < 8; j++) glob[p++] = base[216 + j];
        for (int s = 0; s < N_STALE; s++) glob[p++] = stale_feat[s];
        glob[p++] = clampf((e_inst[1] - e_inst[0]) * 0.5f, -4.0f, 4.0f);
        for (int j = 0; j < N_FLOW; j++) glob[p++] = flow_feat[j];
        for (int j = 0; j < 4; j++) glob[p++] = pace_feat[j];
        for (int j = 0; j < 3; j++) glob[p++] = z_lead_feat[j];
        for (int j = 0; j < 8; j++) glob[p++] = evq_feat[j];
    }

    *spr_i0_out = spr_inst[0];
    FE_S[0] = 0.0;
}

/* Header per model (12 ints):
 *   [0] d, [1] H, [2] L, [3] K, [4] s_hid, [5] inst_hid,
 *   [6] ctype (0 = MinGRU, 1 = RGLRUv2 bf16, 2 = RGLRUv3 fp32, 3 = RGLRUv4 soft-convex fp32 + r_kf_b),
 *   [7] fp16_sp, [8] side_dim (155 or 141), [9] glob_dim (67, 56, or 24),
 *   [10] hz (0, 3, or 5), [11] v4_gamma_x100 (0 for v2/v3; >0 e.g. 400 -> gamma=4.0 for WorldLOB4)
 */
void wlob4_step(
    int nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp,
    const float *x_raw, float *out
) {
    float sb[2][SIDE_DIM_V3], sa[2][SIDE_DIM_V3], pair0_v3[PAIR0_DIM], pair0_v4[PAIR0_DIM], pair1[PAIR1_DIM], glob[GLOB_DIM_V4], spr_i0 = 1.0f;
    wlob4_fe_compute(reg, um_var, dscale, FT_d, FT_pnl, FE_S, x_raw, sb, sa, pair0_v3, pair0_v4, pair1, glob, &spr_i0);

    float acc0 = 0.0f, acc1 = 0.0f;
    float s_sc[SIDE_DIM_V3], eb0[96], ea0[96], eb1[96], ea1[96];
    float bk0_in[192 + PAIR0_DIM], bk1_in[192 + PAIR1_DIM], bk_buf[512];
    float cr_in[512 + GLOB_DIM_V4], f_sp[384], z[384], nz[384], u_conv[384], cell_buf[2048], h_tmp[512], head_nm[384], lg[1024];

    for (int m = 0; m < nm; m++) {
        const int *hm = hdr + HDR_STRIDE * m;
        int d = hm[0], H = hm[1], L = hm[2], K = hm[3];
        int s_hid = hm[4], inst_hid = hm[5], ctype = hm[6], fp16_sp = hm[7];
        int sdim = hm[8], gdim = hm[9], hz = hm[10], g100 = hm[11];
        int is_v4 = (g100 > 0);
        float gamma_v4 = (float)g100 * 0.01f;
        const float *pair0 = is_v4 ? pair0_v4 : pair0_v3;
        const float *F = Wfp[m];
        const uint16_t *W = Whp[m];
        float *S = Sp[m];

        float mw = F[reg]; F += 4;
        if (fabsf(mw) < 1e-8f) continue;
        float w15 = F[reg]; F += 4;
        const float *m1r_reg = F + reg * (2 * NB_Y); F += 4 * 2 * NB_Y;
        const float *m0r_reg = F + reg * (2 * NB_Y); F += 4 * 2 * NB_Y;

        const float *i0_Sc = F; F += 2 * sdim;
        const float *i1_Sc = F; F += 2 * sdim;
        const float *b_bid = F; F += s_hid;
        const float *b_ask = F; F += s_hid;
        const float *b_bk0 = F; F += 2 * inst_hid;
        const float *b_bk1 = F; F += 2 * inst_hid;
        const float *r_glob_sc = 0, *r_sp_g = 0, *r_sp_b = 0;
        if (is_v4) {
            r_glob_sc = F + reg * gdim; F += 4 * gdim;
        }
        const float *b_cproj = F; F += d;
        const float *b_cglu = F; F += 2 * d;
        if (is_v4) {
            r_sp_g = F + reg * d; F += 4 * d;
            r_sp_b = F + reg * d; F += 4 * d;
        }
        const float *b_rinp = F; F += d;

        /* 1. Untied Bid/Ask encoders */
        for (int i = 0; i < sdim; i++) s_sc[i] = sb[0][i] * i0_Sc[i];
        matvec_q8(W, b_bid, s_sc, eb0, s_hid, sdim, fp16_sp);
        for (int i = 0; i < sdim; i++) s_sc[i] = sb[1][i] * i1_Sc[i];
        matvec_q8(W, b_bid, s_sc, eb1, s_hid, sdim, fp16_sp);
        W += s_hid * sdim;

        for (int i = 0; i < sdim; i++) s_sc[i] = sa[0][i] * i0_Sc[sdim + i];
        matvec_q8(W, b_ask, s_sc, ea0, s_hid, sdim, fp16_sp);
        for (int i = 0; i < sdim; i++) s_sc[i] = sa[1][i] * i1_Sc[sdim + i];
        matvec_q8(W, b_ask, s_sc, ea1, s_hid, sdim, fp16_sp);
        W += s_hid * sdim;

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

        /* 2. Paired Book GLU blocks */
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

        if (is_v4) {
            for (int i = 0; i < gdim; i++) cr_in[2 * inst_hid + i] = glob[i] * r_glob_sc[i];
        } else {
            memcpy(cr_in + 2 * inst_hid, glob, (size_t)gdim * sizeof(float));
        }

        /* 3. Cross-Book & Clock Block (+ RegimeFiLM for v4) */
        int cr_dim = 2 * inst_hid + gdim;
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
        if (is_v4) {
            int i = 0;
            for (; i + 8 <= d; i += 8)
                _mm256_storeu_ps(f_sp + i, _mm256_fmadd_ps(_mm256_loadu_ps(f_sp + i), _mm256_loadu_ps(r_sp_g + i), _mm256_loadu_ps(r_sp_b + i)));
            for (; i < d; i++) f_sp[i] = f_sp[i] * r_sp_g[i] + r_sp_b[i];
        }

        /* 4. Recurrent Backbone */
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

            int crows = (ctype > 0) ? (4 * H) : (2 * H);
            const float *b_cell = F; F += crows;
            const float *r_kf_b = 0;
            if (ctype == 3) {
                r_kf_b = F + reg * H; F += 4 * H;
            }
            if (fp16_sp) matvec16(W, b_cell, u_ptr, cell_buf, crows, d);
            else matvec_q8_ln(W, b_cell, u_ptr, cell_buf, crows, d);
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
            } else if (ctype == 1) {
                int j = 0;
                __m256 one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-6f);
                for (; j + 8 <= H; j += 8) {
                    __m256 kf_bf = bf16_round256_ps(_mm256_loadu_ps(cell_buf + j));
                    __m256 a = bf16_round256_ps(sigm256_ps(kf_bf));
                    __m256 ig = bf16_round256_ps(sigm256_ps(bf16_round256_ps(_mm256_loadu_ps(cell_buf + H + j))));
                    __m256 cand = bf16_round256_ps(tanh256_ps(bf16_round256_ps(_mm256_loadu_ps(cell_buf + 2 * H + j))));
                    __m256 oma2 = _mm256_max_ps(_mm256_fnmadd_ps(a, a, one), eps);
                    __m256 b_val = _mm256_mul_ps(_mm256_sqrt_ps(oma2), _mm256_mul_ps(ig, cand));
                    __m256 hn = _mm256_fmadd_ps(a, _mm256_loadu_ps(hl + j), b_val);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, _mm256_mul_ps(hn, silu256_ps(_mm256_loadu_ps(cell_buf + 3 * H + j))));
                }
                for (; j < H; j++) {
                    float kf_bf = bf16_round_ss(cell_buf[j]);
                    float a = bf16_round_ss(sigm(kf_bf));
                    float ig = bf16_round_ss(sigm(bf16_round_ss(cell_buf[H + j])));
                    float cand = bf16_round_ss(2.0f * sigm(2.0f * bf16_round_ss(cell_buf[2 * H + j])) - 1.0f);
                    float b_val = sqrtf(fmaxf(1.0f - a * a, 1e-6f)) * (ig * cand);
                    hl[j] = a * hl[j] + b_val;
                    h_tmp[j] = hl[j] * siluf(cell_buf[3 * H + j]);
                }
            } else if (ctype == 2) {
                int j = 0;
                __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-7f);
                __m256 klo = _mm256_set1_ps(-20.0f), khi = _mm256_set1_ps(11.0f);
                for (; j + 8 <= H; j += 8) {
                    __m256 kf = _mm256_max_ps(klo, _mm256_min_ps(khi, _mm256_loadu_ps(cell_buf + j)));
                    __m256 a = sigm256_ps(kf);
                    __m256 am = sigm256_ps(_mm256_sub_ps(zero, kf));
                    __m256 oma2 = _mm256_max_ps(_mm256_mul_ps(am, _mm256_add_ps(one, a)), eps);
                    __m256 ig = sigm256_ps(_mm256_loadu_ps(cell_buf + H + j));
                    __m256 cand = tanh256_ps(_mm256_loadu_ps(cell_buf + 2 * H + j));
                    __m256 b_val = _mm256_mul_ps(_mm256_sqrt_ps(oma2), _mm256_mul_ps(ig, cand));
                    __m256 hn = _mm256_fmadd_ps(a, _mm256_loadu_ps(hl + j), b_val);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, _mm256_mul_ps(hn, silu256_ps(_mm256_loadu_ps(cell_buf + 3 * H + j))));
                }
                for (; j < H; j++) {
                    float kf = clampf(cell_buf[j], -20.0f, 11.0f);
                    float a = sigm(kf);
                    float oma2 = fmaxf(sigm(-kf) * (1.0f + a), 1e-7f);
                    float ig = sigm(cell_buf[H + j]);
                    float cand = 2.0f * sigm(2.0f * cell_buf[2 * H + j]) - 1.0f;
                    float b_val = sqrtf(oma2) * (ig * cand);
                    hl[j] = a * hl[j] + b_val;
                    h_tmp[j] = hl[j] * siluf(cell_buf[3 * H + j]);
                }
            } else {
                /* ctype == 3: Exact WorldLOB4 Soft-Convex Bounded-Gain RGLRUv4 + r_kf_b */
                int j = 0;
                __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
                __m256 klo = _mm256_set1_ps(-20.0f), khi = _mm256_set1_ps(11.0f);
                __m256 vgam = _mm256_set1_ps(gamma_v4), vg2 = _mm256_set1_ps(gamma_v4 * gamma_v4);
                for (; j + 8 <= H; j += 8) {
                    __m256 kf_raw = _mm256_add_ps(_mm256_loadu_ps(cell_buf + j), _mm256_loadu_ps(r_kf_b + j));
                    __m256 kf = _mm256_max_ps(klo, _mm256_min_ps(khi, kf_raw));
                    __m256 a = sigm256_ps(kf);
                    __m256 oma = sigm256_ps(_mm256_sub_ps(zero, kf));
                    __m256 opa = _mm256_add_ps(one, a);
                    __m256 ratio = _mm256_mul_ps(opa, rcp_nr256_ps(_mm256_fmadd_ps(oma, vg2, opa)));
                    __m256 g = _mm256_mul_ps(_mm256_mul_ps(oma, vgam), _mm256_sqrt_ps(ratio));
                    __m256 ig = sigm256_ps(_mm256_loadu_ps(cell_buf + H + j));
                    __m256 cand = tanh256_ps(_mm256_loadu_ps(cell_buf + 2 * H + j));
                    __m256 b_val = _mm256_mul_ps(g, _mm256_mul_ps(ig, cand));
                    __m256 hn = _mm256_fmadd_ps(a, _mm256_loadu_ps(hl + j), b_val);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, _mm256_mul_ps(hn, silu256_ps(_mm256_loadu_ps(cell_buf + 3 * H + j))));
                }
                for (; j < H; j++) {
                    float kf = clampf(cell_buf[j] + r_kf_b[j], -20.0f, 11.0f);
                    float a = sigm(kf);
                    float oma = sigm(-kf);
                    float opa = 1.0f + a;
                    float g = oma * gamma_v4 * sqrtf(opa / (opa + oma * gamma_v4 * gamma_v4));
                    float ig = sigm(cell_buf[H + j]);
                    float cand = 2.0f * sigm(2.0f * cell_buf[2 * H + j]) - 1.0f;
                    hl[j] = a * hl[j] + g * (ig * cand);
                    h_tmp[j] = hl[j] * siluf(cell_buf[3 * H + j]);
                }
            }

            const float *b_out = F; F += d;
            matvec_q8(W, b_out, h_tmp, cell_buf, d, H, fp16_sp);
            W += d * H;
            for (int i = 0; i < d; i++) z[i] += cell_buf[i];

            const float *b_mlp = F; F += 2 * d;
            lnorm0(z, nz, d);
            if (fp16_sp) matvec16(W, b_mlp, nz, cell_buf, 2 * d, d);
            else matvec_q8_ln(W, b_mlp, nz, cell_buf, 2 * d, d);
            W += 2 * d * d;
            {
                int i = 0;
                for (; i + 8 <= d; i += 8)
                    _mm256_storeu_ps(z + i, _mm256_fmadd_ps(_mm256_loadu_ps(cell_buf + i), sigm256_ps(_mm256_loadu_ps(cell_buf + d + i)), _mm256_loadu_ps(z + i)));
                for (; i < d; i++) z[i] += cell_buf[i] * sigm(cell_buf[d + i]);
            }
        }

        /* 5. Dual-Grid or Horizon-Factored Dual-Grid Readout */
        int n_exp = (hz > 0) ? hz : 1;
        int hrows = (hz > 0) ? (hz * 2 * NB_TOT + hz) : (2 * NB_TOT);
        if (is_v4) {
            const float *nw_hd = F + reg * d; F += 4 * d;
            const float *nb_hd = F + reg * d; F += 4 * d;
            const float *b_head = F;
            lnorm_wb(z, nw_hd, nb_hd, head_nm, d);
            matvec16(W, b_head, head_nm, lg, hrows, d);
        } else {
            const float *b_head = F;
            lnorm0(z, head_nm, d);
            matvec16(W, b_head, head_nm, lg, hrows, d);
        }

        float gp[16];
        if (hz > 0) {
            const float *gl = lg + hz * 2 * NB_TOT;
            float gmx = gl[0];
            for (int h = 1; h < hz; h++) if (gl[h] > gmx) gmx = gl[h];
            float gsum = 0.0f;
            for (int h = 0; h < hz; h++) {
                gp[h] = fast_expf(gl[h] - gmx);
                gsum += gp[h];
            }
            for (int h = 0; h < hz; h++) gp[h] /= gsum;
        } else {
            gp[0] = 1.0f;
        }

        float u_r = Z_UNITS[reg];
        __m256 vu_r = _mm256_set1_ps(u_r), vspr = _mm256_set1_ps(spr_i0);
        __m256 vlo = _mm256_set1_ps(-2.0f), vhi = _mm256_set1_ps(2.0f), vsgn = _mm256_set1_ps(-0.0f);

        for (int t = 0; t < 2; t++) {
            const float *m1_t = m1r_reg + t * NB_Y;
            const float *m0_t = m0r_reg + t * NB_Y;
            float num_y = 0.0f, den_y = 0.0f, num_z = 0.0f, den_z = 0.0f;

            for (int h = 0; h < n_exp; h++) {
                float wh = gp[h];
                const float *lt_y = lg + (h * 2 + t) * NB_TOT;
                const float *lt_z = lt_y + NB_Y;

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
                float inv_se_y = 1.0f / se_y;
                num_y += wh * (s1_y * inv_se_y);
                den_y += wh * (s0_y * inv_se_y);

                float mx_z = -1e30f;
                for (int c = 0; c < NB_Z; c++) if (lt_z[c] > mx_z) mx_z = lt_z[c];
                __m256 vmx_z = _mm256_set1_ps(mx_z);
                __m256 vse_z = _mm256_setzero_ps(), vs1_z = _mm256_setzero_ps(), vs0_z = _mm256_setzero_ps();
                for (int c = 0; c < NB_Z; c += 8) {
                    __m256 ve = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(lt_z + c), vmx_z));
                    __m256 vyk = _mm256_max_ps(vlo, _mm256_min_ps(vhi, _mm256_mul_ps(vu_r, _mm256_sub_ps(_mm256_loadu_ps(Z32_V2_GRID + c), vspr))));
                    __m256 vayk = _mm256_andnot_ps(vsgn, vyk);
                    vse_z = _mm256_add_ps(vse_z, ve);
                    vs0_z = _mm256_fmadd_ps(ve, vayk, vs0_z);
                    vs1_z = _mm256_fmadd_ps(ve, _mm256_mul_ps(vayk, vyk), vs1_z);
                }
                float inv_se_z = 1.0f / hsum256_ps(vse_z);
                num_z += wh * (hsum256_ps(vs1_z) * inv_se_z);
                den_z += wh * (hsum256_ps(vs0_z) * inv_se_z);
            }

            float p_y = num_y / (den_y + 1e-4f);
            float p_z = num_z / (den_z + 1e-4f);
            float p = w15 * p_y + (1.0f - w15) * p_z;
            if (t == 0) acc0 += mw * p;
            else acc1 += mw * p;
        }
    }
    out[0] = guard(acc0);
    out[1] = guard(acc1);
}
