/* wlob5_c.c: Universal Fast AVX-512 VNNI + AVX2 C Inference Engine for:
 *   - WorldLOB5Net (Untied Per-Regime Readout + Direct Physical Hazard Tower + RankConv10 +
 *                   Paired Cross-Book Dislocation + Pre-Change Wipeout/TR_ep +
 *                   Soft-Convex RGLRUv5 [ctype=3] AND Matrix-Associative GLAv5 [ctype=4]!)
 *   - WorldLOB4Net (RGLRUv4 soft-convex fp32 + RegimeFiLM + Event-Clocked Memory + Z_lead + HZ5)
 *   - WorldLOB3Net (RGLRUv3 fp32 + HZ3)
 *   - WorldLOB2Net (RGLRUv2 bf16-gate parity + MinGRU)
 *
 * Key properties:
 *   1. Single shared frontend pass wlob5_fe_compute() per row across any mix of WorldLOB5/4/3/2 models!
 *      When all active models are WorldLOB5, legacy v2/v3/v4 ring/scan updates are skipped completely.
 *   2. Runtime-dispatched AVX-512 VNNI (vpdpbusd / vpdpwssd on Zen 4 EPYC 9224) + AVX2 fallback:
 *      produces bit-for-bit identical int32 dot products across VNNI and AVX2 paths.
 *   3. Untied per-regime readout W_eff[reg] = head.weight + r_head_dw[reg] pre-collapsed per regime
 *      at pack time -> literally 0.00 extra FLOPs/row at C inference!
 *   4. Fused AVX2 4x__m256 register-resident state update & query dot product for GLAv5 (H=6, dk=8, dv=32).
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
#define N_EP 8
#define RK_CH 6
#define HZ_PHYS_DIM 12
#define SIDE_DIM_V2 141
#define SIDE_DIM_V3 155
#define PAIR0_DIM_V4 76
#define PAIR1_DIM_V4 57
#define PAIR0_DIM_V5 82
#define PAIR1_DIM_V5 59
#define GLOB_DIM_V2 24
#define GLOB_DIM_V3 56
#define GLOB_DIM_V4 67
#define GLOB_DIM_V5 95
#define NB_Y 15
#define NB_Z 32
#define NB_TOT 47
#define HDR_STRIDE 16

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

static inline __m256i hsum8x8_epi32(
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

/* Per-matrix int8 weight cache: cache-line contiguous [r/8][k/blk][8][blk] layout
   pack_kind: 0 = AVX2 s16 (blk=16), 1 = AVX2 u8 (blk=32), 2 = VNNI s16 (blk=32), 3 = VNNI u8 (blk=64) */
typedef struct {
    const uint16_t *key;
    int rows, cols, cp, pack_kind;
    int8_t *w;
    float *rs;
    int32_t *rsum;
    float *bz;
} Q8;

static Q8 q8tab[1024];
static int q8hash[4096];
static int q8hash_init = 0;
static int nq8 = 0;
static int vnni_mode = -1;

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

int wlob5_has_vnni(void) { return has_vnni(); }

void wlob5_q8_reset(void) {
    for (int i = 0; i < nq8; i++) {
        free(q8tab[i].w);
        free(q8tab[i].rs);
        free(q8tab[i].rsum);
        free(q8tab[i].bz);
    }
    nq8 = 0;
    for (int i = 0; i < 4096; i++) q8hash[i] = -1;
    q8hash_init = 1;
    vnni_mode = -1;
}

static inline int pk_blk(int pack_kind) {
    return (pack_kind == 0) ? 16 : ((pack_kind == 3) ? 64 : 32);
}

static inline int pk_kshift(int pack_kind) {
    return (pack_kind == 0) ? 4 : ((pack_kind == 3) ? 6 : 5);
}

static Q8 *q8get(const uint16_t *W, int rows, int cols, int pack_kind) {
    if (!q8hash_init) {
        for (int i = 0; i < 4096; i++) q8hash[i] = -1;
        q8hash_init = 1;
    }
    uint32_t h = (uint32_t)(((uintptr_t)W >> 4) * 2654435761ULL) ^ (uint32_t)(rows * 4099 + cols * 17 + pack_kind);
    for (uint32_t probe = 0; probe < 4096; probe++) {
        uint32_t slot = (h + probe) & 4095u;
        int idx = q8hash[slot];
        if (idx < 0) {
            if (nq8 >= 1024) return 0;
            idx = nq8++;
            q8hash[slot] = idx;
            Q8 *q = &q8tab[idx];
            int blk = pk_blk(pack_kind);
            int kshift = pk_kshift(pack_kind);
            int kmask = blk - 1;
            int kblk_bytes = 8 * blk;
            q->key = W;
            q->rows = rows;
            q->cols = cols;
            q->pack_kind = pack_kind;
            q->cp = (cols + blk - 1) / blk * blk;
            int R8 = (rows + 7) / 8 * 8;
            size_t nbytes = ((size_t)R8 * (size_t)q->cp + 63u) & ~(size_t)63u;
            q->w = aligned_alloc(64, nbytes);
            memset(q->w, 0, nbytes);
            q->rs = calloc(R8, sizeof(float));
            q->rsum = calloc(R8, sizeof(int32_t));
            q->bz = 0;
            size_t row_blk_stride = (size_t)q->cp << 3;
            for (int r = 0; r < rows; r++) {
                const uint16_t *Wr = W + (long)r * cols;
                float m = 1e-12f;
                for (int c = 0; c < cols; c++) {
                    float a = fabsf(f16_to_f32(Wr[c]));
                    if (a > m) m = a;
                }
                float sc = m / 127.0f;
                q->rs[r] = sc;
                int32_t su = 0;
                size_t rb = (size_t)(r >> 3) * row_blk_stride + (size_t)(r & 7) * (size_t)blk;
                for (int c = 0; c < cols; c++) {
                    int v = (int)lrintf(f16_to_f32(Wr[c]) / sc);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    size_t off = rb + (size_t)(c >> kshift) * (size_t)kblk_bytes + (size_t)(c & kmask);
                    q->w[off] = (int8_t)v;
                    su += v;
                }
                q->rsum[r] = su;
            }
            return q;
        }
        Q8 *e = &q8tab[idx];
        if (e->key == W && e->rows == rows && e->cols == cols && e->pack_kind == pack_kind)
            return e;
    }
    return 0;
}

static Q8 *q8get_head_z(const uint16_t *W, const float *b_head, int hz, int d, int pack_kind) {
    int zrows = hz * 2 * NB_Z + hz;
    if (zrows > 512) return 0;
    if (!q8hash_init) {
        for (int i = 0; i < 4096; i++) q8hash[i] = -1;
        q8hash_init = 1;
    }
    uint32_t h = (uint32_t)(((uintptr_t)W >> 4) * 2654435761ULL) ^ (uint32_t)(zrows * 4099 + d * 17 + pack_kind);
    for (uint32_t probe = 0; probe < 4096; probe++) {
        uint32_t slot = (h + probe) & 4095u;
        int idx = q8hash[slot];
        if (idx < 0) {
            if (nq8 >= 1024) return 0;
            idx = nq8++;
            q8hash[slot] = idx;
            Q8 *q = &q8tab[idx];
            int blk = pk_blk(pack_kind);
            int kshift = pk_kshift(pack_kind);
            int kmask = blk - 1;
            int kblk_bytes = 8 * blk;
            q->key = W;
            q->rows = zrows;
            q->cols = d;
            q->pack_kind = pack_kind;
            q->cp = (d + blk - 1) / blk * blk;
            int R8 = (zrows + 7) / 8 * 8;
            size_t nbytes = ((size_t)R8 * (size_t)q->cp + 63u) & ~(size_t)63u;
            q->w = aligned_alloc(64, nbytes);
            memset(q->w, 0, nbytes);
            q->rs = calloc(R8, sizeof(float));
            q->rsum = calloc(R8, sizeof(int32_t));
            q->bz = calloc(R8, sizeof(float));
            int src_rows[512];
            int p = 0;
            for (int hi = 0; hi < hz; hi++) {
                for (int t = 0; t < 2; t++) {
                    int base_r = (hi * 2 + t) * NB_TOT + NB_Y;
                    for (int c = 0; c < NB_Z; c++) src_rows[p++] = base_r + c;
                }
            }
            for (int hi = 0; hi < hz; hi++) src_rows[p++] = hz * 2 * NB_TOT + hi;
            size_t row_blk_stride = (size_t)q->cp << 3;
            for (int r = 0; r < zrows; r++) {
                int sr = src_rows[r];
                const uint16_t *Wr = W + (long)sr * d;
                float m = 1e-12f;
                for (int c = 0; c < d; c++) {
                    float a = fabsf(f16_to_f32(Wr[c]));
                    if (a > m) m = a;
                }
                float sc = m / 127.0f;
                q->rs[r] = sc;
                q->bz[r] = b_head[sr];
                int32_t su = 0;
                size_t rb = (size_t)(r >> 3) * row_blk_stride + (size_t)(r & 7) * (size_t)blk;
                for (int c = 0; c < d; c++) {
                    int v = (int)lrintf(f16_to_f32(Wr[c]) / sc);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    size_t off = rb + (size_t)(c >> kshift) * (size_t)kblk_bytes + (size_t)(c & kmask);
                    q->w[off] = (int8_t)v;
                    su += v;
                }
                q->rsum[r] = su;
            }
            return q;
        }
        Q8 *e = &q8tab[idx];
        if (e->key == W && e->rows == zrows && e->cols == d && e->pack_kind == pack_kind)
            return e;
    }
    return 0;
}

static uint8_t q8x_u8[4096] __attribute__((aligned(64)));
static int16_t q16x[4096] __attribute__((aligned(64)));
static int16_t q16x_b[4096] __attribute__((aligned(64)));

#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static inline __m256i hsum8x8_epi32_512(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3,
    __m512i a4, __m512i a5, __m512i a6, __m512i a7
) {
    return hsum8x8_epi32(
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
static void q8_u8_dot_vnni(const Q8 *q, const float *b, float *y, int rows, float sx, int zp_shift) {
    int cp = q->cp;
    size_t row_blk_stride = (size_t)cp << 3;
    __m256 vsx = _mm256_set1_ps(sx);
    for (int r = 0; r < rows; r += 8) {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        __m512i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *wp = q->w + (size_t)(r >> 3) * row_blk_stride;
        for (int k = 0; k < cp; k += 64, wp += 512) {
            __m512i xv = _mm512_load_si512((const void *)(q8x_u8 + k));
            a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512((const void *)wp));
            a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512((const void *)(wp + 64)));
            a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512((const void *)(wp + 128)));
            a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512((const void *)(wp + 192)));
            a4 = _mm512_dpbusd_epi32(a4, xv, _mm512_load_si512((const void *)(wp + 256)));
            a5 = _mm512_dpbusd_epi32(a5, xv, _mm512_load_si512((const void *)(wp + 320)));
            a6 = _mm512_dpbusd_epi32(a6, xv, _mm512_load_si512((const void *)(wp + 384)));
            a7 = _mm512_dpbusd_epi32(a7, xv, _mm512_load_si512((const void *)(wp + 448)));
        }
        __m256i sum32 = hsum8x8_epi32_512(a0, a1, a2, a3, a4, a5, a6, a7);
        __m256i rsumv = _mm256_loadu_si256((const __m256i *)(q->rsum + r));
        __m256i corr32 = (zp_shift == 7) ? _mm256_slli_epi32(rsumv, 7) : _mm256_slli_epi32(rsumv, 6);
        __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(sum32, corr32));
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void q8_s16_dot_vnni(const Q8 *q, const int16_t *qx, const float *b, float *y, int rows, float sx) {
    int cp = q->cp;
    size_t row_blk_stride = (size_t)cp << 3;
    __m256 vsx = _mm256_set1_ps(sx);
    for (int r = 0; r < rows; r += 8) {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        __m512i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *wp = q->w + (size_t)(r >> 3) * row_blk_stride;
        for (int k = 0; k < cp; k += 32, wp += 256) {
            __m512i xv = _mm512_load_si512((const void *)(qx + k));
            a0 = _mm512_dpwssd_epi32(a0, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)wp)), xv);
            a1 = _mm512_dpwssd_epi32(a1, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 32))), xv);
            a2 = _mm512_dpwssd_epi32(a2, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 64))), xv);
            a3 = _mm512_dpwssd_epi32(a3, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 96))), xv);
            a4 = _mm512_dpwssd_epi32(a4, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 128))), xv);
            a5 = _mm512_dpwssd_epi32(a5, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 160))), xv);
            a6 = _mm512_dpwssd_epi32(a6, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 192))), xv);
            a7 = _mm512_dpwssd_epi32(a7, _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 224))), xv);
        }
        __m256i sum32 = hsum8x8_epi32_512(a0, a1, a2, a3, a4, a5, a6, a7);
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void q8_s16_dot2_vnni(const Q8 *q, const int16_t *qx0, const int16_t *qx1, const float *b, float *y0, float *y1, int rows, float sx0, float sx1) {
    int cp = q->cp;
    size_t row_blk_stride = (size_t)cp << 3;
    __m256 vsx0 = _mm256_set1_ps(sx0), vsx1 = _mm256_set1_ps(sx1);
    for (int r = 0; r < rows; r += 8) {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        __m512i b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0, b5 = a0, b6 = a0, b7 = a0;
        const int8_t *wp = q->w + (size_t)(r >> 3) * row_blk_stride;
        for (int k = 0; k < cp; k += 32, wp += 256) {
            __m512i xv0 = _mm512_load_si512((const void *)(qx0 + k));
            __m512i xv1 = _mm512_load_si512((const void *)(qx1 + k));
            __m512i wv;
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)wp));
            a0 = _mm512_dpwssd_epi32(a0, wv, xv0); b0 = _mm512_dpwssd_epi32(b0, wv, xv1);
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 32)));
            a1 = _mm512_dpwssd_epi32(a1, wv, xv0); b1 = _mm512_dpwssd_epi32(b1, wv, xv1);
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 64)));
            a2 = _mm512_dpwssd_epi32(a2, wv, xv0); b2 = _mm512_dpwssd_epi32(b2, wv, xv1);
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 96)));
            a3 = _mm512_dpwssd_epi32(a3, wv, xv0); b3 = _mm512_dpwssd_epi32(b3, wv, xv1);
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 128)));
            a4 = _mm512_dpwssd_epi32(a4, wv, xv0); b4 = _mm512_dpwssd_epi32(b4, wv, xv1);
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 160)));
            a5 = _mm512_dpwssd_epi32(a5, wv, xv0); b5 = _mm512_dpwssd_epi32(b5, wv, xv1);
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 192)));
            a6 = _mm512_dpwssd_epi32(a6, wv, xv0); b6 = _mm512_dpwssd_epi32(b6, wv, xv1);
            wv = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 224)));
            a7 = _mm512_dpwssd_epi32(a7, wv, xv0); b7 = _mm512_dpwssd_epi32(b7, wv, xv1);
        }
        __m256 fv0 = _mm256_cvtepi32_ps(hsum8x8_epi32_512(a0, a1, a2, a3, a4, a5, a6, a7));
        __m256 fv1 = _mm256_cvtepi32_ps(hsum8x8_epi32_512(b0, b1, b2, b3, b4, b5, b6, b7));
        if (r + 8 <= rows) {
            __m256 rs = _mm256_loadu_ps(q->rs + r);
            __m256 bv = _mm256_loadu_ps(b + r);
            _mm256_storeu_ps(y0 + r, _mm256_fmadd_ps(fv0, _mm256_mul_ps(rs, vsx0), bv));
            _mm256_storeu_ps(y1 + r, _mm256_fmadd_ps(fv1, _mm256_mul_ps(rs, vsx1), bv));
        } else {
            float of0[8], of1[8];
            _mm256_storeu_ps(of0, fv0);
            _mm256_storeu_ps(of1, fv1);
            for (int k = 0; r + k < rows; k++) {
                y0[r + k] = of0[k] * q->rs[r + k] * sx0 + b[r + k];
                y1[r + k] = of1[k] * q->rs[r + k] * sx1 + b[r + k];
            }
        }
    }
}
#endif

static void matvec_q8_ln_with_max(const Q8 *q, const float *b, const float *x, float *y, int rows, int cols, float m, int vnni) {
    int cp = q->cp;
    float s = 63.5f / m, sx = m / 63.5f;
    __m256 vs = _mm256_set1_ps(s);
    __m256i zp16 = _mm256_set1_epi16(64);
    int c = 0;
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
    if (vnni) {
        q8_u8_dot_vnni(q, b, y, rows, sx, 6);
        return;
    }
#endif
    (void)vnni;
    const __m256i ones16 = _mm256_set1_epi16(1);
    size_t row_blk_stride = (size_t)cp << 3;
    __m256 vsx = _mm256_set1_ps(sx);
    for (int r = 0; r < rows; r += 8) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *wp = q->w + (size_t)(r >> 3) * row_blk_stride;
        int k = 0;
        for (; k + 64 <= cp; k += 64, wp += 512) {
            __m256i xv0 = _mm256_load_si256((const __m256i *)(q8x_u8 + k));
            __m256i xv1 = _mm256_load_si256((const __m256i *)(q8x_u8 + k + 32));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)wp)), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)(wp + 32))), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)(wp + 64))), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)(wp + 96))), ones16));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)(wp + 128))), ones16));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)(wp + 160))), ones16));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)(wp + 192))), ones16));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_load_si256((const __m256i *)(wp + 224))), ones16));

            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 256))), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 288))), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 320))), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 352))), ones16));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 384))), ones16));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 416))), ones16));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 448))), ones16));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, _mm256_load_si256((const __m256i *)(wp + 480))), ones16));
        }
        if (k < cp) {
            __m256i xv = _mm256_load_si256((const __m256i *)(q8x_u8 + k));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)wp)), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(wp + 32))), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(wp + 64))), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(wp + 96))), ones16));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(wp + 128))), ones16));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(wp + 160))), ones16));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(wp + 192))), ones16));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(wp + 224))), ones16));
        }
        __m256i sum32 = hsum8x8_epi32(a0, a1, a2, a3, a4, a5, a6, a7);
        __m256i corr32 = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(q->rsum + r)), 6);
        __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(sum32, corr32));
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

static inline float quant_s16_x(const float *x, int16_t *dst, int cols, int cp) {
    __m256 vmax = _mm256_set1_ps(1e-12f), sign_mask = _mm256_set1_ps(-0.0f);
    int c = 0;
    for (; c + 8 <= cols; c += 8)
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + c)));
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
        __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        _mm256_store_si256((__m256i *)(dst + c), pk);
    }
    for (; c < cols; c++) dst[c] = (int16_t)lrintf(x[c] * s);
    for (; c < cp; c++) dst[c] = 0;
    return sx;
}

static void q8_s16_dot_avx2(const Q8 *q, const int16_t *qx, const float *b, float *y, int rows, float sx) {
    int cp = q->cp;
    size_t row_blk_stride = (size_t)cp << 3;
    __m256 vsx = _mm256_set1_ps(sx);
    for (int r = 0; r < rows; r += 8) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t *wp = q->w + (size_t)(r >> 3) * row_blk_stride;
        int k = 0;
        for (; k + 32 <= cp; k += 32, wp += 256) {
            __m256i xv0 = _mm256_load_si256((const __m256i *)(qx + k));
            __m256i xv1 = _mm256_load_si256((const __m256i *)(qx + k + 16));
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
            __m256i xv = _mm256_load_si256((const __m256i *)(qx + k));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)wp)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 16))), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 32))), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 48))), xv));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 64))), xv));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 80))), xv));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 96))), xv));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 112))), xv));
        }
        __m256i sum32 = hsum8x8_epi32(a0, a1, a2, a3, a4, a5, a6, a7);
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

static void q8_s16_dot2_avx2(
    const Q8 *q, const int16_t *qx0, const int16_t *qx1,
    const float *b, float *y0, float *y1, int rows, float sx0, float sx1
) {
    int cp = q->cp;
    size_t row_blk_stride = (size_t)cp << 3;
    __m128 vsx0 = _mm_set1_ps(sx0), vsx1 = _mm_set1_ps(sx1);
    for (int r = 0; r < rows; r += 8) {
        const int8_t *wp_base = q->w + (size_t)(r >> 3) * row_blk_stride;
        for (int sub = 0; sub < 2; sub++) {
            int ro = r + sub * 4;
            if (ro >= rows) break;
            const int8_t *wp = wp_base + sub * 64;
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            __m256i b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            int k = 0;
            for (; k + 32 <= cp; k += 32, wp += 256) {
                __m256i xv0 = _mm256_load_si256((const __m256i *)(qx0 + k));
                __m256i yv0 = _mm256_load_si256((const __m256i *)(qx1 + k));
                __m256i wv;
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)wp));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wv, xv0));
                b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(wv, yv0));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 16)));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wv, xv0));
                b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(wv, yv0));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 32)));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wv, xv0));
                b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(wv, yv0));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 48)));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wv, xv0));
                b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(wv, yv0));

                __m256i xv1 = _mm256_load_si256((const __m256i *)(qx0 + k + 16));
                __m256i yv1 = _mm256_load_si256((const __m256i *)(qx1 + k + 16));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 128)));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wv, xv1));
                b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(wv, yv1));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 144)));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wv, xv1));
                b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(wv, yv1));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 160)));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wv, xv1));
                b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(wv, yv1));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 176)));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wv, xv1));
                b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(wv, yv1));
            }
            if (k < cp) {
                __m256i xv = _mm256_load_si256((const __m256i *)(qx0 + k));
                __m256i yv = _mm256_load_si256((const __m256i *)(qx1 + k));
                __m256i wv;
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)wp));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wv, xv));
                b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(wv, yv));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 16)));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wv, xv));
                b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(wv, yv));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 32)));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wv, xv));
                b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(wv, yv));
                wv = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 48)));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wv, xv));
                b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(wv, yv));
            }
            __m256 fv = _mm256_cvtepi32_ps(hsum8x8_epi32(a0, a1, a2, a3, b0, b1, b2, b3));
            __m128 fv0 = _mm256_castps256_ps128(fv);
            __m128 fv1 = _mm256_extractf128_ps(fv, 1);
            if (ro + 4 <= rows) {
                __m128 rs = _mm_loadu_ps(q->rs + ro);
                __m128 bv = _mm_loadu_ps(b + ro);
                _mm_storeu_ps(y0 + ro, _mm_fmadd_ps(fv0, _mm_mul_ps(rs, vsx0), bv));
                _mm_storeu_ps(y1 + ro, _mm_fmadd_ps(fv1, _mm_mul_ps(rs, vsx1), bv));
            } else {
                float of0[4], of1[4];
                _mm_storeu_ps(of0, fv0);
                _mm_storeu_ps(of1, fv1);
                for (int kk = 0; ro + kk < rows; kk++) {
                    y0[ro + kk] = of0[kk] * q->rs[ro + kk] * sx0 + b[ro + kk];
                    y1[ro + kk] = of1[kk] * q->rs[ro + kk] * sx1 + b[ro + kk];
                }
            }
        }
    }
}

static void matvec_q8_packed(const Q8 *q, const float *b, const float *x, float *y, int rows, int cols, int vnni) {
    float sx = quant_s16_x(x, q16x, cols, q->cp);
#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
    if (vnni) {
        q8_s16_dot_vnni(q, q16x, b, y, rows, sx);
        return;
    }
#endif
    (void)vnni;
    q8_s16_dot_avx2(q, q16x, b, y, rows, sx);
}

static void matvec_q8(const uint16_t *W, const float *b, const float *x, float *y, int rows, int cols, int force_fp16) {
    if (force_fp16) {
        matvec16(W, b, x, y, rows, cols);
        return;
    }
    int vnni = has_vnni();
    Q8 *q = q8get(W, rows, cols, vnni ? 2 : 0);
    if (!q || cols > 4096) {
        matvec16(W, b, x, y, rows, cols);
        return;
    }
    matvec_q8_packed(q, b, x, y, rows, cols, vnni);
}

static void matvec_q8_2x(
    const uint16_t *W, const float *b,
    const float *x0, const float *x1,
    float *y0, float *y1,
    int rows, int cols, int force_fp16
) {
    if (force_fp16) {
        matvec16(W, b, x0, y0, rows, cols);
        matvec16(W, b, x1, y1, rows, cols);
        return;
    }
    int vnni = has_vnni();
    Q8 *q = q8get(W, rows, cols, vnni ? 2 : 0);
    if (!q || cols > 4096) {
        matvec16(W, b, x0, y0, rows, cols);
        matvec16(W, b, x1, y1, rows, cols);
        return;
    }
    float sx0 = quant_s16_x(x0, q16x, cols, q->cp);
    float sx1 = quant_s16_x(x1, q16x_b, cols, q->cp);
#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 11)
    if (vnni) {
        q8_s16_dot2_vnni(q, q16x, q16x_b, b, y0, y1, rows, sx0, sx1);
        return;
    }
#endif
    q8_s16_dot2_avx2(q, q16x, q16x_b, b, y0, y1, rows, sx0, sx1);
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

static void lnorm0_matvec_q8_ln(const uint16_t *W, const float *b, const float *z, float *nz, float *y, int rows, int cols) {
    int vnni = has_vnni();
    Q8 *q = q8get(W, rows, cols, vnni ? 3 : 1);
    __m256 sm = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= cols; i += 8) sm = _mm256_add_ps(sm, _mm256_loadu_ps(z + i));
    float m = hsum256_ps(sm);
    for (; i < cols; i++) m += z[i];
    m /= (float)cols;
    __m256 vm = _mm256_set1_ps(m), sv = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= cols; i += 8) {
        __m256 c = _mm256_sub_ps(_mm256_loadu_ps(z + i), vm);
        sv = _mm256_fmadd_ps(c, c, sv);
    }
    float v = hsum256_ps(sv);
    for (; i < cols; i++) { float c = z[i] - m; v += c * c; }
    float r = 1.0f / sqrtf(v / (float)cols + 1e-5f);
    __m256 vr = _mm256_set1_ps(r), vmax = _mm256_set1_ps(1e-12f), sign_mask = _mm256_set1_ps(-0.0f);
    i = 0;
    for (; i + 8 <= cols; i += 8) {
        __m256 o = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(z + i), vm), vr);
        _mm256_storeu_ps(nz + i, o);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, o));
    }
    __m128 vm128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
    vm128 = _mm_max_ss(vm128, _mm_shuffle_ps(vm128, vm128, 1));
    float xm = _mm_cvtss_f32(vm128);
    for (; i < cols; i++) {
        float o = (z[i] - m) * r;
        nz[i] = o;
        float a = fabsf(o);
        if (a > xm) xm = a;
    }
    if (!q || cols > 4096) {
        for (int row = 0; row < rows; row++) {
            float t = 0.0f;
            for (int col = 0; col < cols; col++) t += f16_to_f32(W[(long)row * cols + col]) * nz[col];
            y[row] = t + b[row];
        }
        return;
    }
    matvec_q8_ln_with_max(q, b, nz, y, rows, cols, xm, vnni);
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
static int wlob5_lut_init = 0;

static void init_wlob5_luts(void) {
    for (int i = 0; i < 256; i++) EXP_Q_LUT[i] = exp(-0.25 * (double)i);
    LOG2_INT_LUT[0] = 0.0f;
    for (int i = 1; i <= 256; i++) LOG2_INT_LUT[i] = (float)log2((double)i);
    wlob5_lut_init = 1;
}

static inline double gk_eval_fast(double z, const double *tab) {
    double pc = ndtr99_fast(z);
    int j = (int)pc;
    if (j < 0) j = 0;
    if (j > 98) j = 98;
    return tab[j] + (pc - (double)j) * (tab[j + 1] - tab[j]);
}

/* FE_S (double[1024]):
 *   [0]        is_first
 *   [1..112]   prev_x[112]
 *   [113..156] n0_prev[4*11]
 *   [157..176] db_prev[2*10]
 *   [177..196] da_prev[2*10]
 *   [197..216] vb_prev[2*10]
 *   [217..236] va_prev[2*10]
 *   [237..243] stale4_h[7]
 *   [244]      m0_4_prev
 *   [245..372] world3_h[128]   (v2/v3 0.96 decay)
 *   [373..392] hp_h[20]        (shared across v3/v4/v5)
 *   [393..420] fl4_h[28]
 *   [421..426] zl4_h[6]
 *   [427..434] evq4_h[8]
 *   [435..562] world4_h[128]   (v4 activity-clocked decay)
 *   [563]      quote_age_i0    (exact causal i0 quote age for qmix)
 *   [564..570] stale5_h[7]
 *   [571]      m0_5_prev
 *   [592..619] fl5_h[28]
 *   [620..625] zl5_h[6]
 *   [626..633] evq5_h[8]
 *   [634..641] ep5_h[8]        (v5 episode TR depletion + dt_ema8/64)
 *   [642..769] world5_h[128]   (v5 activity-clocked decay with e_int5)
 */
static void wlob5_fe_compute(
    int reg, int um_var, int need_v5, int need_leg,
    const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const float *x_raw,
    float sb_v5[2][SIDE_DIM_V3], float sa_v5[2][SIDE_DIM_V3],
    float sb_leg[2][SIDE_DIM_V3], float sa_leg[2][SIDE_DIM_V3],
    float rk_b[2][10][RK_CH], float rk_a[2][10][RK_CH],
    float *pair0_v3, float *pair0_v4, float *pair0_v5,
    float *pair1_v4, float *pair1_v5,
    float *glob_v4, float *glob_v5,
    float *hz_phys, float *spr_i0_out
) {
    if (!wlob5_lut_init) init_wlob5_luts();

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
    const double *dtk_r = FT_d + 3458 + reg * 100;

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
    double *hp_h = FE_S + 373;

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

    float log_dt_n = 0.0f;
    if (need_v5) {
        double log_dt = gk_eval_fast(xd[104], dtk_r);
        log_dt_n = clampf((float)((log_dt - 5.0) * (1.0 / 3.0)), -3.0f, 5.0f);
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

        double n0[11], na[11], dd[11];
        __m256d n0_0 = _mm256_setzero_pd(), n0_1 = n0_0;
        __m256d na_0 = _mm256_setzero_pd(), na_1 = na_0;
        double n0_8 = 0.0, n0_9 = 0.0, n0_10 = 0.0;
        double na_8 = 0.0, na_9 = 0.0, na_10 = 0.0;
        for (int c = 0; c < 11; c++) {
            const double *Ac = A + c * 11;
            double gc = gq[c], gca = gc + c0;
            __m256d vg = _mm256_set1_pd(gc), vga = _mm256_set1_pd(gca);
            __m256d a0 = _mm256_loadu_pd(Ac), a1 = _mm256_loadu_pd(Ac + 4);
            n0_0 = _mm256_fmadd_pd(vg, a0, n0_0);
            n0_1 = _mm256_fmadd_pd(vg, a1, n0_1);
            na_0 = _mm256_fmadd_pd(vga, a0, na_0);
            na_1 = _mm256_fmadd_pd(vga, a1, na_1);
            double a8 = Ac[8], a9 = Ac[9], a10 = Ac[10];
            n0_8 += gc * a8; n0_9 += gc * a9; n0_10 += gc * a10;
            na_8 += gca * a8; na_9 += gca * a9; na_10 += gca * a10;
        }
        _mm256_storeu_pd(n0, n0_0); _mm256_storeu_pd(n0 + 4, n0_1);
        n0[8] = n0_8; n0[9] = n0_9; n0[10] = n0_10;
        _mm256_storeu_pd(na, na_0); _mm256_storeu_pd(na + 4, na_1);
        na[8] = na_8; na[9] = na_9; na[10] = na_10;

        double mx = 0.0, se = 0.0;
        int act_cnt = 0;
        for (int s = 0; s < 11; s++) {
            double acc0 = n0[s];
            n_abs[bi][s] = na[s];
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

    float e_v4_inst[2], e_int5_inst[2], e_cont5_inst[2];
    float e_asinh4_inst[2], e_asinh5_inst[2], has_tr_inst[2];
    float ofi_1_5[2], ofi_w_5[2], ofi_1_4[2], ofi_w_4[2];
    float spr_inst[2], asym_inst[2], micro_inst[2], tr_diff_inst[2];
    float bm_b_inst[2], bm_a_inst[2], l1_b_inst[2], l1_a_inst[2];
    float lrel_b[2][10], lrel_a[2][10], qsh_b[2][3], qsh_a[2][3], l2_vac[2][2];
    float pgap_b[2][10], pgap_a[2][10];
    float df_b5[2][10], df_a5[2][10], new_b5[2][10], new_a5[2][10];
    float df_b4[2][10], df_a4[2][10], new_b4[2][10], new_a4[2][10];
    float eb_inst[2], ea_inst[2], fcum_b[2][8], fcum_a[2][8], limb_rk[2][10], p_imb[2][8];
    float tr_feat4[2][16], tr_feat5[2][18];
    int db_int[2][10], da_int[2][10];
    float vb0_i0 = 0.0f, va0_i0 = 0.0f, x1_buy_i0 = 0.0f, x2_sell_i0 = 0.0f, wipe_b_i0 = 0.0f, wipe_a_i0 = 0.0f;

    for (int ik = 0; ik < 2; ik++) {
        int lo = ik ? 52 : 0;
        double gkb[11], gka[11];
        for (int c = 0; c < 11; c++) {
            gkb[c] = gk_eval_fast(xd[lo + c], pq);
            gka[c] = gk_eval_fast(xd[lo + 11 + c], pq);
        }
        double mb[11], ma[11];
        for (int j = 0; j < 11; j++) {
            const double *r0 = pA0 + j * 11, *r1 = pA1 + j * 11;
            __m256d sb0 = _mm256_mul_pd(_mm256_loadu_pd(gkb), _mm256_loadu_pd(r0));
            __m256d sb1 = _mm256_mul_pd(_mm256_loadu_pd(gkb + 4), _mm256_loadu_pd(r0 + 4));
            __m256d sa0 = _mm256_mul_pd(_mm256_loadu_pd(gka), _mm256_loadu_pd(r1));
            __m256d sa1 = _mm256_mul_pd(_mm256_loadu_pd(gka + 4), _mm256_loadu_pd(r1 + 4));
            __m256d sb2 = _mm256_add_pd(sb0, sb1);
            __m256d sa2 = _mm256_add_pd(sa0, sa1);
            __m128d sb128 = _mm_add_pd(_mm256_castpd256_pd128(sb2), _mm256_extractf128_pd(sb2, 1));
            __m128d sa128 = _mm_add_pd(_mm256_castpd256_pd128(sa2), _mm256_extractf128_pd(sa2, 1));
            __m128d sba = _mm_hadd_pd(sb128, sa128);
            mb[j] = _mm_cvtsd_f64(sba) + gkb[8] * r0[8] + gkb[9] * r0[9] + gkb[10] * r0[10];
            ma[j] = _mm_cvtsd_f64(_mm_unpackhi_pd(sba, sba)) + gka[8] * r1[8] + gka[9] * r1[9] + gka[10] * r1[10];
        }
        double eb_r = rint(mb[0]);
        double ea_r = rint(ma[0]);
        double e_v4 = is_first ? 0.0 : eb_r;
        double e_cont5 = is_first ? 0.0 : (need_v5 ? 0.5 * (eb_r + ea_r) : e_v4);
        double e_int5 = is_first ? 0.0 : (need_v5 ? trunc(e_cont5) : e_v4);
        e_v4_inst[ik] = (float)e_v4;
        e_int5_inst[ik] = (float)e_int5;
        e_cont5_inst[ik] = (float)e_cont5;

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
            double e_q = need_v5 ? e_int5 : e_v4;
            if (is_first || ((e_q - db[0]) != -db_p[0]) || ((e_q + da[0]) != da_p[0])) FE_S[563] = 0.0;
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

        double db_sh9 = db_p[9] + e_int5, da_sh9 = da_p[9] - e_int5;
        double sum_wb_dvb = 0.0, sum_wa_dva = 0.0, sum_w_v = 0.0, sum_vb = 0.0, sum_va = 0.0;
        double dvb0 = 0.0, dva0 = 0.0;
        float lb[10], la[10];
        float sum_lb = 0.0f, sum_la = 0.0f;

        for (int k = 0; k < 10; k++) {
            double vbm = 0.0, vam = 0.0;
            int hb = 0, ha = 0;
            for (int j = 0; j < 10; j++) {
                if (db[k] == db_p[j] + e_int5) { vbm += vbp[j]; hb = 1; }
                if (da[k] == da_p[j] - e_int5) { vam += vap[j]; ha = 1; }
            }
            int by_b = (db[k] > db_sh9) || is_first;
            int by_a = (da[k] > da_sh9) || is_first;
            double vb_pp = (by_b && !hb) ? vb[k] : vbm;
            double va_pp = (by_a && !ha) ? va[k] : vam;

            df_b5[ik][k] = clampf(fast_log2f_pos((float)((vb[k] + 1.0) / (vb_pp + 1.0))), -6.0f, 6.0f) * (1.0f / 3.0f);
            df_a5[ik][k] = clampf(fast_log2f_pos((float)((va[k] + 1.0) / (va_pp + 1.0))), -6.0f, 6.0f) * (1.0f / 3.0f);
            new_b5[ik][k] = (!hb && !by_b) ? 1.0f : 0.0f;
            new_a5[ik][k] = (!ha && !by_a) ? 1.0f : 0.0f;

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
        ofi_1_5[ik] = clampf(fast_asinhf((float)((dvb0 - dva0) / (vb[0] + va[0] + 2.0))), -5.0f, 5.0f);
        ofi_w_5[ik] = clampf(fast_asinhf((float)((sum_wb_dvb - sum_wa_dva) / (sum_w_v + 4.0))), -5.0f, 5.0f);

        if (need_leg) {
            if (!need_v5 || e_int5 == e_v4) {
                memcpy(df_b4[ik], df_b5[ik], 10 * sizeof(float));
                memcpy(df_a4[ik], df_a5[ik], 10 * sizeof(float));
                memcpy(new_b4[ik], new_b5[ik], 10 * sizeof(float));
                memcpy(new_a4[ik], new_a5[ik], 10 * sizeof(float));
                ofi_1_4[ik] = ofi_1_5[ik];
                ofi_w_4[ik] = ofi_w_5[ik];
            } else {
                double db_sh9_4 = db_p[9] + e_v4, da_sh9_4 = da_p[9] - e_v4;
                double swb4 = 0.0, swa4 = 0.0, dvb0_4 = 0.0, dva0_4 = 0.0;
                for (int k = 0; k < 10; k++) {
                    double vbm = 0.0, vam = 0.0;
                    int hb = 0, ha = 0;
                    for (int j = 0; j < 10; j++) {
                        if (db[k] == db_p[j] + e_v4) { vbm += vbp[j]; hb = 1; }
                        if (da[k] == da_p[j] - e_v4) { vam += vap[j]; ha = 1; }
                    }
                    int by_b = (db[k] > db_sh9_4) || is_first;
                    int by_a = (da[k] > da_sh9_4) || is_first;
                    double vb_pp = (by_b && !hb) ? vb[k] : vbm;
                    double va_pp = (by_a && !ha) ? va[k] : vam;
                    df_b4[ik][k] = clampf(fast_log2f_pos((float)((vb[k] + 1.0) / (vb_pp + 1.0))), -6.0f, 6.0f) * (1.0f / 3.0f);
                    df_a4[ik][k] = clampf(fast_log2f_pos((float)((va[k] + 1.0) / (va_pp + 1.0))), -6.0f, 6.0f) * (1.0f / 3.0f);
                    new_b4[ik][k] = (!hb && !by_b) ? 1.0f : 0.0f;
                    new_a4[ik][k] = (!ha && !by_a) ? 1.0f : 0.0f;
                    double dvb = vb[k] - vb_pp, dva = va[k] - va_pp;
                    if (k == 0) { dvb0_4 = dvb; dva0_4 = dva; }
                    swb4 += EXP_Q_LUT[db_int[ik][k] - 1] * dvb;
                    swa4 += EXP_Q_LUT[da_int[ik][k] - 1] * dva;
                }
                ofi_1_4[ik] = clampf(fast_asinhf((float)((dvb0_4 - dva0_4) / (vb[0] + va[0] + 2.0))), -5.0f, 5.0f);
                ofi_w_4[ik] = clampf(fast_asinhf((float)((swb4 - swa4) / (sum_w_v + 4.0))), -5.0f, 5.0f);
            }
        }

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

        if (need_v5) {
            double run_vb = 0.0, run_va = 0.0;
            double inv_svb = 1.0 / (sum_vb + 1.0), inv_sva = 1.0 / (sum_va + 1.0);
            for (int k = 0; k < 10; k++) {
                run_vb += vb[k];
                run_va += va[k];
                float vcb = (float)(2.0 * clampd(run_vb * inv_svb, 0.0, 1.0) - 1.0);
                float vca = (float)(2.0 * clampd(run_va * inv_sva, 0.0, 1.0) - 1.0);
                rk_b[ik][k][0] = lrel_b[ik][k];
                rk_b[ik][k][1] = df_b5[ik][k];
                rk_b[ik][k][2] = pgap_b[ik][k];
                rk_b[ik][k][3] = dn_lat[2 * ik][k];
                rk_b[ik][k][4] = new_b5[ik][k];
                rk_b[ik][k][5] = vcb;
                rk_a[ik][k][0] = lrel_a[ik][k];
                rk_a[ik][k][1] = df_a5[ik][k];
                rk_a[ik][k][2] = pgap_a[ik][k];
                rk_a[ik][k][3] = dn_lat[2 * ik + 1][k];
                rk_a[ik][k][4] = new_a5[ik][k];
                rk_a[ik][k][5] = vca;
            }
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
            float dp_f = (float)(dp_raw[j] * 0.25);
            float dv_f = clampf(fast_asinhf((float)st_) * 0.5f, -6.0f, 6.0f);
            tr_feat4[ik][j] = dp_f;
            tr_feat4[ik][4 + j] = dv_f;
            tr_feat5[ik][j] = dp_f;
            tr_feat5[ik][4 + j] = dv_f;
        }
        double x1_buy = dv_raw[0] > 0.0 ? dv_raw[0] : 0.0;
        double x2_sell = dv_raw[2] > 0.0 ? dv_raw[2] : 0.0;
        float td = clampf(fast_asinhf((float)(x1_buy - x2_sell)) * 0.5f, -6.0f, 6.0f);
        float ttot = clampf(fast_asinhf((float)(x1_buy + x2_sell)) * 0.5f - 1.0f, -3.0f, 5.0f);
        float th_b = clampf(fast_asinhf((float)(x2_sell / (vb[0] + 1.0))), 0.0f, 5.0f);
        float th_a = clampf(fast_asinhf((float)(x1_buy / (va[0] + 1.0))), 0.0f, 5.0f);
        float tw_b = is_first ? 0.0f : clampf(fast_asinhf((float)(x2_sell / (vbp[0] + 1.0))), 0.0f, 5.0f);
        float tw_a = is_first ? 0.0f : clampf(fast_asinhf((float)(x1_buy / (vap[0] + 1.0))), 0.0f, 5.0f);
        double sw_b = -dp_raw[2] - db[0];
        double sw_a = dp_raw[0] - da[0];
        float swb_f = (float)(clampd(sw_b > 0.0 ? sw_b : 0.0, 0.0, 16.0) * 0.25);
        float swa_f = (float)(clampd(sw_a > 0.0 ? sw_a : 0.0, 0.0, 16.0) * 0.25);
        float htr = ((x1_buy + x2_sell) > 0.5) ? 1.0f : 0.0f;
        float eas4 = clampf(fast_asinhf((float)e_v4), -4.0f, 4.0f);
        float eas5 = clampf(fast_asinhf((float)e_cont5), -4.0f, 4.0f);

        tr_diff_inst[ik] = td;
        has_tr_inst[ik] = htr;
        e_asinh4_inst[ik] = eas4;
        e_asinh5_inst[ik] = eas5;

        tr_feat4[ik][8] = td;
        tr_feat4[ik][9] = ttot;
        tr_feat4[ik][10] = th_b;
        tr_feat4[ik][11] = th_a;
        tr_feat4[ik][12] = swb_f;
        tr_feat4[ik][13] = swa_f;
        tr_feat4[ik][14] = htr;
        tr_feat4[ik][15] = eas4;

        tr_feat5[ik][8] = td;
        tr_feat5[ik][9] = ttot;
        tr_feat5[ik][10] = th_b;
        tr_feat5[ik][11] = th_a;
        tr_feat5[ik][12] = tw_b;
        tr_feat5[ik][13] = tw_a;
        tr_feat5[ik][14] = swb_f;
        tr_feat5[ik][15] = swa_f;
        tr_feat5[ik][16] = htr;
        tr_feat5[ik][17] = eas5;

        if (ik == 0) {
            vb0_i0 = (float)vb[0];
            va0_i0 = (float)va[0];
            x1_buy_i0 = (float)x1_buy;
            x2_sell_i0 = (float)x2_sell;
            wipe_b_i0 = tw_b;
            wipe_a_i0 = tw_a;
        }
    }

    float ev_q0 = (base[110] < -5.0f) ? 1.0f : 0.0f;
    float one_m_ev0 = 1.0f - ev_q0;
    float spr_l0 = fast_log2f_pos(spr_inst[0]) - 1.0f;
    float spr_l1 = fast_log2f_pos(spr_inst[1]) - 1.0f;

    /* Shared row-0-initialized High-Pass anomalies (20 -> identical across v3/v4/v5) */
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

    float lat_any0 = ((lat_act[0] + lat_act[1]) > 0.05f) ? 1.0f : 0.0f;
    float act0 = clampf(ev_q0 + has_tr_inst[0] + lat_any0, 0.0f, 1.0f);
    float base_dec_act = 0.996f - 0.036f * act0;

    /* Assemble base side features using v5 df/new (and copy/patch leg if needed) */
    for (int ik = 0; ik < 2; ik++) {
        int px0 = ik ? 52 : 0, vo0 = ik ? 74 : 22, ub0 = ik ? 2 : 0;
        for (int sd = 0; sd < 2; sd++) {
            float *dst = (sd == 0) ? sb_v5[ik] : sa_v5[ik];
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
            const float *df = (sd == 0) ? df_b5[ik] : df_a5[ik];
            const float *nw = (sd == 0) ? new_b5[ik] : new_a5[ik];
            const float *fc = (sd == 0) ? fcum_b[ik] : fcum_a[ik];
            for (int k = 0; k < 10; k++) dst[p++] = pg[k];
            for (int k = 0; k < 10; k++) dst[p++] = lr[k];
            for (int k = 0; k < 3; k++) dst[p++] = qs[k];
            dst[p++] = (sd == 0) ? eb_inst[ik] : ea_inst[ik];
            dst[p++] = tail_flag[ub];
            for (int k = 0; k < 10; k++) dst[p++] = df[k];   /* idx 113..122 */
            for (int k = 0; k < 10; k++) dst[p++] = nw[k];   /* idx 123..132 */
            for (int g = 0; g < 8; g++) dst[p++] = fc[g];
            for (int k = 0; k < 10; k++) dst[p++] = dn_lat[ub][k];
            dst[p++] = lat_act[ub];
            for (int k = 0; k < 3; k++) dst[p++] = hp_side[ub][k];

            if (need_leg) {
                float *dleg = (sd == 0) ? sb_leg[ik] : sa_leg[ik];
                memcpy(dleg, dst, SIDE_DIM_V3 * sizeof(float));
                if (need_v5 && e_int5_inst[ik] != e_v4_inst[ik]) {
                    const float *df4 = (sd == 0) ? df_b4[ik] : df_a4[ik];
                    const float *nw4 = (sd == 0) ? new_b4[ik] : new_a4[ik];
                    memcpy(dleg + 113, df4, 10 * sizeof(float));
                    memcpy(dleg + 123, nw4, 10 * sizeof(float));
                }
            }
        }
    }

    if (need_v5) {
        double *stale5_h = FE_S + 564;
        double *m5_prev = FE_S + 571;
        double *fl5_h = FE_S + 592;
        double *zl5_h = FE_S + 620;
        double *evq5_h = FE_S + 626;
        double *ep5_h = FE_S + 634;
        double *world5_h = FE_S + 642;

        float a_st = one_m_ev0 * 0.99f;
        float b_st[N_STALE] = {
            one_m_ev0, e_cont5_inst[1], ofi_w_5[0], ofi_w_5[1], tr_diff_inst[0], tr_diff_inst[1], fabsf(e_cont5_inst[1])
        };
        float st_raw[N_STALE], stale_feat[N_STALE];
        for (int s = 0; s < N_STALE; s++) {
            float h_now = a_st * (float)stale5_h[s] + b_st[s];
            stale5_h[s] = (double)h_now;
            st_raw[s] = h_now;
        }
        stale_feat[0] = fast_log2f_pos(1.0f + (st_raw[0] > 0.0f ? st_raw[0] : 0.0f)) * 0.25f;
        for (int s = 1; s < 6; s++) stale_feat[s] = clampf(fast_asinhf(st_raw[s] * 0.5f), -5.0f, 5.0f);
        stale_feat[6] = fast_log2f_pos(1.0f + (st_raw[6] > 0.0f ? st_raw[6] : 0.0f)) * (1.0f / 3.0f);

        float f_flow[N_FLOW_RAW] = {
            e_cont5_inst[0], e_cont5_inst[1], e_cont5_inst[1] - e_cont5_inst[0],
            ofi_w_5[0], ofi_w_5[1], tr_diff_inst[0], tr_diff_inst[1]
        };
        float flow_feat[N_FLOW];
        for (int g = 0; g < 4; g++) {
            float dec = FLOW_DEC[g], inv_rt = FLOW_INV_RT[g];
            for (int c = 0; c < N_FLOW_RAW; c++) {
                int idx = g * N_FLOW_RAW + c;
                float h_now = dec * (float)fl5_h[idx] + f_flow[c];
                fl5_h[idx] = (double)h_now;
                flow_feat[idx] = clampf(fast_asinhf(h_now * inv_rt) * 0.75f, -5.0f, 5.0f);
            }
        }

        float v_zl[3] = {e_cont5_inst[1], ofi_w_5[1], tr_diff_inst[1]};
        float a_zl = one_m_ev0 * 0.999f;
        float z_lead_feat[3];
        for (int j = 0; j < 3; j++) {
            float s_now = a_zl * (float)zl5_h[j] + one_m_ev0 * v_zl[j];
            float q_now = a_zl * (float)zl5_h[3 + j] + one_m_ev0 * (v_zl[j] * v_zl[j]);
            zl5_h[j] = (double)s_now;
            zl5_h[3 + j] = (double)q_now;
            float q_pos = q_now > 0.0f ? q_now : 0.0f;
            z_lead_feat[j] = clampf(s_now / sqrtf(q_pos + 2.0f), -3.5f, 3.5f);
        }

        float v_evq[4] = {e_asinh5_inst[0], e_asinh5_inst[1], micro_inst[0], spr_l0};
        if (is_first) {
            evq5_h[0] = 0.0; evq5_h[1] = 0.0; evq5_h[2] = 0.0; evq5_h[3] = (double)spr_l0;
            evq5_h[4] = 0.0; evq5_h[5] = 0.0; evq5_h[6] = 0.0; evq5_h[7] = (double)spr_l0;
        }
        float r3 = ev_q0 * (1.0f / 3.0f), r12 = ev_q0 * (1.0f / 12.0f);
        float o_evq[8];
        for (int j = 0; j < 4; j++) {
            float h3 = (1.0f - r3) * (float)evq5_h[j] + r3 * v_evq[j];
            float h12 = (1.0f - r12) * (float)evq5_h[4 + j] + r12 * v_evq[j];
            evq5_h[j] = (double)h3;
            evq5_h[4 + j] = (double)h12;
            o_evq[j] = h3;
            o_evq[4 + j] = h12;
        }
        float evq_feat[8];
        for (int j = 0; j < 3; j++) evq_feat[j] = clampf(o_evq[j] * 1.73205081f, -4.0f, 4.0f);
        evq_feat[3] = clampf((spr_l0 - o_evq[3]) * 2.0f, -4.0f, 4.0f);
        for (int j = 0; j < 3; j++) evq_feat[4 + j] = clampf(o_evq[4 + j] * 3.46410162f, -4.0f, 4.0f);
        evq_feat[7] = clampf((spr_l0 - o_evq[7]) * 2.0f, -4.0f, 4.0f);

        /* Episode Aggressive Trade Depletion + Physical Clock EMAs (8 states) */
        if (is_first) {
            for (int j = 0; j < 6; j++) ep5_h[j] = 0.0;
            ep5_h[6] = (double)log_dt_n;
            ep5_h[7] = (double)log_dt_n;
        }
        float ev_init = is_first ? 1.0f : ev_q0;
        float ev_real = is_first ? 0.0f : ev_q0;
        float one_m_init = 1.0f - ev_init;
        float o_ep[N_EP];
        o_ep[0] = one_m_init * (float)ep5_h[0] + ev_init * vb0_i0;
        o_ep[1] = one_m_init * (float)ep5_h[1] + ev_init * va0_i0;
        o_ep[2] = (one_m_ev0 * 0.985f) * (float)ep5_h[2] + one_m_ev0 * x2_sell_i0;
        o_ep[3] = (one_m_ev0 * 0.985f) * (float)ep5_h[3] + one_m_ev0 * x1_buy_i0;
        o_ep[4] = (one_m_ev0 * 0.96f) * (float)ep5_h[4] + ev_real * wipe_b_i0;
        o_ep[5] = (one_m_ev0 * 0.96f) * (float)ep5_h[5] + ev_real * wipe_a_i0;
        o_ep[6] = (7.0f / 8.0f) * (float)ep5_h[6] + (1.0f / 8.0f) * log_dt_n;
        o_ep[7] = (63.0f / 64.0f) * (float)ep5_h[7] + (1.0f / 64.0f) * log_dt_n;
        for (int j = 0; j < N_EP; j++) ep5_h[j] = (double)o_ep[j];

        float ep0_pos = o_ep[0] > 0.0f ? o_ep[0] : 0.0f;
        float ep1_pos = o_ep[1] > 0.0f ? o_ep[1] : 0.0f;
        float depl_b = clampf(fast_asinhf(o_ep[2] / (ep0_pos + 1.0f)), 0.0f, 5.0f);
        float depl_a = clampf(fast_asinhf(o_ep[3] / (ep1_pos + 1.0f)), 0.0f, 5.0f);
        float wipe_b_ep = clampf(o_ep[4], 0.0f, 5.0f);
        float wipe_a_ep = clampf(o_ep[5], 0.0f, 5.0f);
        float dt_ema8 = clampf(o_ep[6], -3.0f, 5.0f);
        float dt_ema64 = clampf(o_ep[7], -3.0f, 5.0f);
        float dt_hp64 = clampf(log_dt_n - dt_ema64, -4.0f, 4.0f);
        float ep_tr_feat[4] = {
            clampf(depl_a - depl_b, -4.0f, 4.0f),
            clampf((depl_a + depl_b) * 0.5f, 0.0f, 4.0f),
            clampf(wipe_a_ep - wipe_b_ep, -4.0f, 4.0f),
            clampf((wipe_a_ep + wipe_b_ep) * 0.5f, 0.0f, 4.0f),
        };
        float dt_glob[3] = {log_dt_n, dt_ema8, dt_hp64};

        int m0_5 = ((int)m5_prev[0] + (int)lrintf(e_int5_inst[0])) & (W_RING - 1);
        m5_prev[0] = (double)m0_5;
        float vis_b[W_RING] = {0}, vis_a[W_RING] = {0}, val_b[W_RING] = {0}, val_a[W_RING] = {0};
        for (int k = 0; k < 10; k++) {
            int pb = (m0_5 - db_int[0][k]) & (W_RING - 1);
            int pa = (m0_5 + da_int[0][k]) & (W_RING - 1);
            vis_b[pb] += 1.0f;
            vis_a[pa] += 1.0f;
            val_b[pb] += sigm(2.0f * lrel_b[0][k]);
            val_a[pa] += sigm(2.0f * lrel_a[0][k]);
        }
        {
            __m256 vbase_dec = _mm256_set1_ps(base_dec_act);
            __m256 vk26 = _mm256_set1_ps(0.26f), vk30 = _mm256_set1_ps(0.30f), vone_f = _mm256_set1_ps(1.0f);
            for (int p = 0; p < W_RING; p += 8) {
                __m256 vbf = _mm256_min_ps(_mm256_loadu_ps(vis_b + p), vone_f);
                __m256 vaf = _mm256_min_ps(_mm256_loadu_ps(vis_a + p), vone_f);
                __m128 hb0 = _mm256_cvtpd_ps(_mm256_loadu_pd(world5_h + p));
                __m128 hb1 = _mm256_cvtpd_ps(_mm256_loadu_pd(world5_h + p + 4));
                __m256 whb = _mm256_insertf128_ps(_mm256_castps128_ps256(hb0), hb1, 1);
                __m256 nhb = _mm256_fmadd_ps(_mm256_fnmadd_ps(vk26, vbf, vbase_dec), whb, _mm256_mul_ps(vk30, _mm256_loadu_ps(val_b + p)));
                _mm256_storeu_pd(world5_h + p, _mm256_cvtps_pd(_mm256_castps256_ps128(nhb)));
                _mm256_storeu_pd(world5_h + p + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(nhb, 1)));

                __m128 ha0 = _mm256_cvtpd_ps(_mm256_loadu_pd(world5_h + W_RING + p));
                __m128 ha1 = _mm256_cvtpd_ps(_mm256_loadu_pd(world5_h + W_RING + p + 4));
                __m256 wha = _mm256_insertf128_ps(_mm256_castps128_ps256(ha0), ha1, 1);
                __m256 nha = _mm256_fmadd_ps(_mm256_fnmadd_ps(vk26, vaf, vbase_dec), wha, _mm256_mul_ps(vk30, _mm256_loadu_ps(val_a + p)));
                _mm256_storeu_pd(world5_h + W_RING + p, _mm256_cvtps_pd(_mm256_castps256_ps128(nha)));
                _mm256_storeu_pd(world5_h + W_RING + p + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(nha, 1)));
            }
        }
        float world_diff5[N_OFF];
        for (int k = 0; k < N_OFF; k++) {
            int idx = (m0_5 + OFFSETS[k]) & (W_RING - 1);
            world_diff5[k] = (float)world5_h[idx] - (float)world5_h[W_RING + idx];
        }

        /* pair0_v5 (82) & pair1_v5 (59) */
        {
            int p = 0;
            pair0_v5[p++] = spr_l0;
            pair0_v5[p++] = asym_inst[0] * 0.25f;
            for (int k = 0; k < 10; k++) pair0_v5[p++] = limb_rk[0][k];
            for (int g = 0; g < 8; g++) pair0_v5[p++] = p_imb[0][g];
            pair0_v5[p++] = ofi_1_5[0];
            pair0_v5[p++] = ofi_w_5[0];
            pair0_v5[p++] = micro_inst[0];
            pair0_v5[p++] = l2_vac[0][0];
            pair0_v5[p++] = l2_vac[0][1];
            for (int j = 0; j < 18; j++) pair0_v5[p++] = tr_feat5[0][j];
            for (int j = 0; j < 4; j++) pair0_v5[p++] = ep_tr_feat[j];
            for (int j = 0; j < N_OFF; j++) pair0_v5[p++] = world_diff5[j];
            for (int j = 0; j < 8; j++) pair0_v5[p++] = base[44 + j];
            for (int j = 0; j < 8; j++) pair0_v5[p++] = base[156 + j];
        }
        {
            int p = 0;
            pair1_v5[p++] = spr_l1;
            pair1_v5[p++] = asym_inst[1] * 0.25f;
            for (int k = 0; k < 10; k++) pair1_v5[p++] = limb_rk[1][k];
            for (int g = 0; g < 8; g++) pair1_v5[p++] = p_imb[1][g];
            pair1_v5[p++] = ofi_1_5[1];
            pair1_v5[p++] = ofi_w_5[1];
            pair1_v5[p++] = micro_inst[1];
            pair1_v5[p++] = l2_vac[1][0];
            pair1_v5[p++] = l2_vac[1][1];
            for (int j = 0; j < 18; j++) pair1_v5[p++] = tr_feat5[1][j];
            for (int j = 0; j < 8; j++) pair1_v5[p++] = base[96 + j];
            for (int j = 0; j < 8; j++) pair1_v5[p++] = base[208 + j];
        }

        /* glob_v5 (95) */
        {
            int p = 0;
            for (int j = 0; j < 8; j++) glob_v5[p++] = base[104 + j];
            for (int j = 0; j < 8; j++) glob_v5[p++] = base[216 + j];
            for (int s = 0; s < N_STALE; s++) glob_v5[p++] = stale_feat[s];
            glob_v5[p++] = clampf((e_cont5_inst[1] - e_cont5_inst[0]) * 0.5f, -4.0f, 4.0f);
            for (int j = 0; j < N_FLOW; j++) glob_v5[p++] = flow_feat[j];
            for (int j = 0; j < 4; j++) glob_v5[p++] = pace_feat[j];
            for (int j = 0; j < 3; j++) glob_v5[p++] = z_lead_feat[j];
            for (int j = 0; j < 8; j++) glob_v5[p++] = evq_feat[j];
            for (int k = 0; k < 10; k++) glob_v5[p++] = clampf(limb_rk[1][k] - limb_rk[0][k], -4.0f, 4.0f);
            for (int g = 0; g < 8; g++) glob_v5[p++] = clampf(p_imb[1][g] - p_imb[0][g], -2.0f, 2.0f);
            glob_v5[p++] = clampf((micro_inst[1] - micro_inst[0]) * 0.5f, -4.0f, 4.0f);
            glob_v5[p++] = clampf((ofi_1_5[1] - ofi_1_5[0]) * 0.5f, -4.0f, 4.0f);
            glob_v5[p++] = clampf((ofi_w_5[1] - ofi_w_5[0]) * 0.5f, -4.0f, 4.0f);
            glob_v5[p++] = clampf((tr_diff_inst[1] - tr_diff_inst[0]) * 0.5f, -4.0f, 4.0f);
            glob_v5[p++] = clampf(l2_vac[1][0] - l2_vac[0][0], -4.0f, 4.0f);
            glob_v5[p++] = clampf(l2_vac[1][1] - l2_vac[0][1], -4.0f, 4.0f);
            glob_v5[p++] = clampf(spr_l1 - spr_l0, -3.0f, 3.0f);
            glob_v5[p++] = dt_glob[0];
            glob_v5[p++] = dt_glob[1];
            glob_v5[p++] = dt_glob[2];
        }

        /* hz_phys (12) */
        {
            float zmax = fabsf(z_lead_feat[0]);
            if (fabsf(z_lead_feat[1]) > zmax) zmax = fabsf(z_lead_feat[1]);
            if (fabsf(z_lead_feat[2]) > zmax) zmax = fabsf(z_lead_feat[2]);
            float l1_min = l1_b_inst[0] < l1_a_inst[0] ? l1_b_inst[0] : l1_a_inst[0];
            hz_phys[0] = log_dt_n;
            hz_phys[1] = dt_ema8;
            hz_phys[2] = dt_hp64;
            hz_phys[3] = stale_feat[0];
            hz_phys[4] = clampf(-l1_min * (1.0f / 3.0f), -4.0f, 0.0f);
            hz_phys[5] = clampf(fabsf(l1_b_inst[0] - l1_a_inst[0]) * 0.25f, 0.0f, 2.0f);
            hz_phys[6] = spr_l0;
            hz_phys[7] = ep_tr_feat[1];
            hz_phys[8] = ep_tr_feat[3];
            hz_phys[9] = stale_feat[6];
            hz_phys[10] = zmax * (1.0f / 3.5f);
            hz_phys[11] = pace_feat[0];
        }
    }

    if (need_leg) {
        double *stale4_h = FE_S + 237;
        double *m4_prev = FE_S + 244;
        double *world3_h = FE_S + 245;
        double *fl4_h = FE_S + 393;
        double *zl4_h = FE_S + 421;
        double *evq4_h = FE_S + 427;
        double *world4_h = FE_S + 435;

        float a_st = one_m_ev0 * 0.99f;
        float b_st[N_STALE] = {
            one_m_ev0, e_v4_inst[1], ofi_w_4[0], ofi_w_4[1], tr_diff_inst[0], tr_diff_inst[1], fabsf(e_v4_inst[1])
        };
        float st_raw[N_STALE], stale_feat[N_STALE];
        for (int s = 0; s < N_STALE; s++) {
            float h_now = a_st * (float)stale4_h[s] + b_st[s];
            stale4_h[s] = (double)h_now;
            st_raw[s] = h_now;
        }
        stale_feat[0] = fast_log2f_pos(1.0f + (st_raw[0] > 0.0f ? st_raw[0] : 0.0f)) * 0.25f;
        for (int s = 1; s < 6; s++) stale_feat[s] = clampf(fast_asinhf(st_raw[s] * 0.5f), -5.0f, 5.0f);
        stale_feat[6] = fast_log2f_pos(1.0f + (st_raw[6] > 0.0f ? st_raw[6] : 0.0f)) * (1.0f / 3.0f);

        float f_flow[N_FLOW_RAW] = {
            e_v4_inst[0], e_v4_inst[1], e_v4_inst[1] - e_v4_inst[0],
            ofi_w_4[0], ofi_w_4[1], tr_diff_inst[0], tr_diff_inst[1]
        };
        float flow_feat[N_FLOW];
        for (int g = 0; g < 4; g++) {
            float dec = FLOW_DEC[g], inv_rt = FLOW_INV_RT[g];
            for (int c = 0; c < N_FLOW_RAW; c++) {
                int idx = g * N_FLOW_RAW + c;
                float h_now = dec * (float)fl4_h[idx] + f_flow[c];
                fl4_h[idx] = (double)h_now;
                flow_feat[idx] = clampf(fast_asinhf(h_now * inv_rt) * 0.75f, -5.0f, 5.0f);
            }
        }

        float v_zl[3] = {e_v4_inst[1], ofi_w_4[1], tr_diff_inst[1]};
        float a_zl = one_m_ev0 * 0.999f;
        float z_lead_feat[3];
        for (int j = 0; j < 3; j++) {
            float s_now = a_zl * (float)zl4_h[j] + one_m_ev0 * v_zl[j];
            float q_now = a_zl * (float)zl4_h[3 + j] + one_m_ev0 * (v_zl[j] * v_zl[j]);
            zl4_h[j] = (double)s_now;
            zl4_h[3 + j] = (double)q_now;
            float q_pos = q_now > 0.0f ? q_now : 0.0f;
            z_lead_feat[j] = clampf(s_now / sqrtf(q_pos + 2.0f), -3.5f, 3.5f);
        }

        float v_evq[4] = {e_asinh4_inst[0], e_asinh4_inst[1], micro_inst[0], spr_l0};
        if (is_first) {
            evq4_h[0] = 0.0; evq4_h[1] = 0.0; evq4_h[2] = 0.0; evq4_h[3] = (double)spr_l0;
            evq4_h[4] = 0.0; evq4_h[5] = 0.0; evq4_h[6] = 0.0; evq4_h[7] = (double)spr_l0;
        }
        float r3 = ev_q0 * (1.0f / 3.0f), r12 = ev_q0 * (1.0f / 12.0f);
        float o_evq[8];
        for (int j = 0; j < 4; j++) {
            float h3 = (1.0f - r3) * (float)evq4_h[j] + r3 * v_evq[j];
            float h12 = (1.0f - r12) * (float)evq4_h[4 + j] + r12 * v_evq[j];
            evq4_h[j] = (double)h3;
            evq4_h[4 + j] = (double)h12;
            o_evq[j] = h3;
            o_evq[4 + j] = h12;
        }
        float evq_feat[8];
        for (int j = 0; j < 3; j++) evq_feat[j] = clampf(o_evq[j] * 1.73205081f, -4.0f, 4.0f);
        evq_feat[3] = clampf((spr_l0 - o_evq[3]) * 2.0f, -4.0f, 4.0f);
        for (int j = 0; j < 3; j++) evq_feat[4 + j] = clampf(o_evq[4 + j] * 3.46410162f, -4.0f, 4.0f);
        evq_feat[7] = clampf((spr_l0 - o_evq[7]) * 2.0f, -4.0f, 4.0f);

        int m0_4 = ((int)m4_prev[0] + (int)lrintf(e_v4_inst[0])) & (W_RING - 1);
        m4_prev[0] = (double)m0_4;
        float vis_b[W_RING] = {0}, vis_a[W_RING] = {0}, val_b[W_RING] = {0}, val_a[W_RING] = {0};
        for (int k = 0; k < 10; k++) {
            int pb = (m0_4 - db_int[0][k]) & (W_RING - 1);
            int pa = (m0_4 + da_int[0][k]) & (W_RING - 1);
            vis_b[pb] += 1.0f;
            vis_a[pa] += 1.0f;
            val_b[pb] += sigm(2.0f * lrel_b[0][k]);
            val_a[pa] += sigm(2.0f * lrel_a[0][k]);
        }
        for (int p = 0; p < W_RING; p++) {
            float vb_f = vis_b[p] > 1.0f ? 1.0f : vis_b[p];
            float va_f = vis_a[p] > 1.0f ? 1.0f : vis_a[p];
            world3_h[p] = (double)((0.96f - 0.26f * vb_f) * (float)world3_h[p] + 0.30f * val_b[p]);
            world3_h[W_RING + p] = (double)((0.96f - 0.26f * va_f) * (float)world3_h[W_RING + p] + 0.30f * val_a[p]);
            world4_h[p] = (double)((base_dec_act - 0.26f * vb_f) * (float)world4_h[p] + 0.30f * val_b[p]);
            world4_h[W_RING + p] = (double)((base_dec_act - 0.26f * va_f) * (float)world4_h[W_RING + p] + 0.30f * val_a[p]);
        }
        float world_diff3[N_OFF], world_diff4[N_OFF];
        for (int k = 0; k < N_OFF; k++) {
            int idx = (m0_4 + OFFSETS[k]) & (W_RING - 1);
            world_diff3[k] = (float)world3_h[idx] - (float)world3_h[W_RING + idx];
            world_diff4[k] = (float)world4_h[idx] - (float)world4_h[W_RING + idx];
        }

        {
            int p = 0;
            pair0_v3[p++] = spr_l0;
            pair0_v3[p++] = asym_inst[0] * 0.25f;
            for (int k = 0; k < 10; k++) pair0_v3[p++] = limb_rk[0][k];
            for (int g = 0; g < 8; g++) pair0_v3[p++] = p_imb[0][g];
            pair0_v3[p++] = ofi_1_4[0];
            pair0_v3[p++] = ofi_w_4[0];
            pair0_v3[p++] = micro_inst[0];
            pair0_v3[p++] = l2_vac[0][0];
            pair0_v3[p++] = l2_vac[0][1];
            for (int j = 0; j < 16; j++) pair0_v3[p++] = tr_feat4[0][j];
            int w_off = p;
            for (int j = 0; j < N_OFF; j++) pair0_v3[p++] = world_diff3[j];
            for (int j = 0; j < 8; j++) pair0_v3[p++] = base[44 + j];
            for (int j = 0; j < 8; j++) pair0_v3[p++] = base[156 + j];
            memcpy(pair0_v4, pair0_v3, PAIR0_DIM_V4 * sizeof(float));
            for (int j = 0; j < N_OFF; j++) pair0_v4[w_off + j] = world_diff4[j];
        }
        {
            int p = 0;
            pair1_v4[p++] = spr_l1;
            pair1_v4[p++] = asym_inst[1] * 0.25f;
            for (int k = 0; k < 10; k++) pair1_v4[p++] = limb_rk[1][k];
            for (int g = 0; g < 8; g++) pair1_v4[p++] = p_imb[1][g];
            pair1_v4[p++] = ofi_1_4[1];
            pair1_v4[p++] = ofi_w_4[1];
            pair1_v4[p++] = micro_inst[1];
            pair1_v4[p++] = l2_vac[1][0];
            pair1_v4[p++] = l2_vac[1][1];
            for (int j = 0; j < 16; j++) pair1_v4[p++] = tr_feat4[1][j];
            for (int j = 0; j < 8; j++) pair1_v4[p++] = base[96 + j];
            for (int j = 0; j < 8; j++) pair1_v4[p++] = base[208 + j];
        }
        {
            int p = 0;
            for (int j = 0; j < 8; j++) glob_v4[p++] = base[104 + j];
            for (int j = 0; j < 8; j++) glob_v4[p++] = base[216 + j];
            for (int s = 0; s < N_STALE; s++) glob_v4[p++] = stale_feat[s];
            glob_v4[p++] = clampf((e_v4_inst[1] - e_v4_inst[0]) * 0.5f, -4.0f, 4.0f);
            for (int j = 0; j < N_FLOW; j++) glob_v4[p++] = flow_feat[j];
            for (int j = 0; j < 4; j++) glob_v4[p++] = pace_feat[j];
            for (int j = 0; j < 3; j++) glob_v4[p++] = z_lead_feat[j];
            for (int j = 0; j < 8; j++) glob_v4[p++] = evq_feat[j];
        }
    }

    *spr_i0_out = spr_inst[0];
    FE_S[0] = 0.0;
}

static void eval_rank_conv10(
    const float rk[10][RK_CH],
    const float *w_prev, const float *w_cur, const float *b_cur, const float *w_next,
    int rk_hid, float *out
) {
    float h[10][16];
    if (rk_hid == 8) {
        for (int k = 0; k < 10; k++) {
            float y[8];
            const float *rc = rk[k];
            const float *rp = (k > 0) ? rk[k - 1] : 0;
            const float *rn = (k < 9) ? rk[k + 1] : 0;
            for (int o = 0; o < 8; o++) {
                const float *wc = w_cur + o * RK_CH;
                float s = b_cur[o];
                s += wc[0] * rc[0] + wc[1] * rc[1] + wc[2] * rc[2] + wc[3] * rc[3] + wc[4] * rc[4] + wc[5] * rc[5];
                if (rp) {
                    const float *wp = w_prev + o * RK_CH;
                    s += wp[0] * rp[0] + wp[1] * rp[1] + wp[2] * rp[2] + wp[3] * rp[3] + wp[4] * rp[4] + wp[5] * rp[5];
                }
                if (rn) {
                    const float *wn = w_next + o * RK_CH;
                    s += wn[0] * rn[0] + wn[1] * rn[1] + wn[2] * rn[2] + wn[3] * rn[3] + wn[4] * rn[4] + wn[5] * rn[5];
                }
                y[o] = s;
            }
            _mm256_storeu_ps(h[k], gelu256_ps(_mm256_loadu_ps(y)));
        }
        for (int o = 0; o < 8; o++) {
            out[o] = h[0][o];
            out[8 + o] = h[1][o];
            out[16 + o] = h[2][o];
            float s = h[3][o] + h[4][o] + h[5][o] + h[6][o] + h[7][o] + h[8][o] + h[9][o];
            out[24 + o] = s * (1.0f / 7.0f);
        }
        return;
    }
    for (int k = 0; k < 10; k++) {
        float y[16];
        for (int o = 0; o < rk_hid; o++) {
            const float *wc = w_cur + o * RK_CH;
            float s = b_cur[o];
            for (int c = 0; c < RK_CH; c++) s += wc[c] * rk[k][c];
            if (k > 0) {
                const float *wp = w_prev + o * RK_CH;
                for (int c = 0; c < RK_CH; c++) s += wp[c] * rk[k - 1][c];
            }
            if (k < 9) {
                const float *wn = w_next + o * RK_CH;
                for (int c = 0; c < RK_CH; c++) s += wn[c] * rk[k + 1][c];
            }
            y[o] = s;
        }
        int o = 0;
        for (; o + 8 <= rk_hid; o += 8)
            _mm256_storeu_ps(h[k] + o, gelu256_ps(_mm256_loadu_ps(y + o)));
        for (; o < rk_hid; o++) h[k][o] = gelu(y[o]);
    }
    for (int o = 0; o < rk_hid; o++) {
        out[o] = h[0][o];
        out[rk_hid + o] = h[1][o];
        out[2 * rk_hid + o] = h[2][o];
        float s = h[3][o] + h[4][o] + h[5][o] + h[6][o] + h[7][o] + h[8][o] + h[9][o];
        out[3 * rk_hid + o] = s * (1.0f / 7.0f);
    }
}

static inline void eval_hz_mlp(
    const float *hz_w1, const float *hz_b1, const float *hz_w2, const float *hz_b2,
    const float *hz_phys, int hz, float *gl_ptr
) {
    float hz_h[32];
    __m256 vp0 = _mm256_loadu_ps(hz_phys);
    float p8 = hz_phys[8], p9 = hz_phys[9], p10 = hz_phys[10], p11 = hz_phys[11];
    for (int o = 0; o < 32; o++) {
        const float *w1o = hz_w1 + o * HZ_PHYS_DIM;
        float s = hz_b1[o] + hsum256_ps(_mm256_mul_ps(_mm256_loadu_ps(w1o), vp0));
        s += w1o[8] * p8 + w1o[9] * p9 + w1o[10] * p10 + w1o[11] * p11;
        hz_h[o] = s;
    }
    for (int o = 0; o < 32; o += 8)
        _mm256_storeu_ps(hz_h + o, silu256_ps(_mm256_loadu_ps(hz_h + o)));
    __m256 h0 = _mm256_loadu_ps(hz_h), h1 = _mm256_loadu_ps(hz_h + 8);
    __m256 h2 = _mm256_loadu_ps(hz_h + 16), h3 = _mm256_loadu_ps(hz_h + 24);
    for (int h = 0; h < hz; h++) {
        const float *w2h = hz_w2 + h * 32;
        __m256 s = _mm256_mul_ps(_mm256_loadu_ps(w2h), h0);
        s = _mm256_fmadd_ps(_mm256_loadu_ps(w2h + 8), h1, s);
        s = _mm256_fmadd_ps(_mm256_loadu_ps(w2h + 16), h2, s);
        s = _mm256_fmadd_ps(_mm256_loadu_ps(w2h + 24), h3, s);
        gl_ptr[h] += hz_b2[h] + hsum256_ps(s);
    }
}

/* Header per model (16 ints):
 *   [0] d, [1] H_st (per-layer state floats: H for MinGRU/RGLRU, n_heads*dk*dv for GLA),
 *   [2] L, [3] K, [4] s_hid, [5] inst_hid,
 *   [6] ctype (0 = MinGRU, 1 = RGLRUv2 bf16, 2 = RGLRUv3 fp32, 3 = RGLRUv4/v5 soft-convex, 4 = GLAv5),
 *   [7] fp16_sp, [8] sdim, [9] gdim, [10] hz, [11] g100,
 *   [12] ver (5 = wlob5, 4 = wlob4, 3 = wlob3, 2 = wlob2),
 *   [13] rk_hid, [14] gla_heads, [15] gla_dk
 */
#define MAX_WL_NM 32

typedef struct {
    float sb_v5[2][SIDE_DIM_V3], sa_v5[2][SIDE_DIM_V3];
    float sb_leg[2][SIDE_DIM_V3], sa_leg[2][SIDE_DIM_V3];
    float rk_b[2][10][RK_CH], rk_a[2][10][RK_CH];
    float pair0_v3[PAIR0_DIM_V4], pair0_v4[PAIR0_DIM_V4], pair0_v5[PAIR0_DIM_V5];
    float pair1_v4[PAIR1_DIM_V4], pair1_v5[PAIR1_DIM_V5];
    float glob_v4[GLOB_DIM_V4], glob_v5[GLOB_DIM_V5], hz_phys[HZ_PHYS_DIM], spr_i0;
    double age;
} FEBatchFrame;

static void wlob5_model_step(
    int reg, const int *hm, const float *F, const uint16_t *W, float *S,
    const FEBatchFrame *fr, int do_head, float *out_p0, float *out_p1
) {
    *out_p0 = 0.0f;
    *out_p1 = 0.0f;
    float s_sc[SIDE_DIM_V3] = {0}, s_sc1[SIDE_DIM_V3] = {0};
    float eb0[96], ea0[96], eb1[96], ea1[96];
    float zb0[160], za0[160], zb1[160], za1[160];
    float bk0_in[512], bk1_in[512], bk_buf[512];
    float cr_in[640], f_sp[384], z[384], nz[384], u_conv[384], cell_buf[2048], h_tmp[512], head_nm[384], lg[1024];

    int d = hm[0], H_st = hm[1], L = hm[2], K = hm[3];
    int s_hid = hm[4], inst_hid = hm[5], ctype = hm[6], fp16_sp = hm[7];
    int sdim = hm[8], gdim = hm[9], hz = hm[10], g100 = hm[11];
    int ver = hm[12], rk_hid = hm[13], gla_heads = hm[14], gla_dk = hm[15];

    float mw = F[reg]; F += 4;
    if (fabsf(mw) < 1e-8f) {
        *out_p0 = 0.0f;
        *out_p1 = 0.0f;
        return;
    }
    float w15 = F[reg]; F += 4;
    const float *m1r_reg = F + reg * (2 * NB_Y); F += 4 * 2 * NB_Y;
    const float *m0r_reg = F + reg * (2 * NB_Y); F += 4 * 2 * NB_Y;

    int is_v5 = (ver == 5);
    int has_film = (ver >= 4);
    float gamma_sc = (float)g100 * 0.01f;

    const float (*sb)[SIDE_DIM_V3] = is_v5 ? fr->sb_v5 : fr->sb_leg;
    const float (*sa)[SIDE_DIM_V3] = is_v5 ? fr->sa_v5 : fr->sa_leg;

        const float *i0_Sc = F; F += 2 * sdim;
        const float *i1_Sc = F; F += 2 * sdim;
        const float *b_bid = F; F += s_hid;
        const float *b_ask = F; F += s_hid;

        const float *b_rk_wp = 0, *b_rk_wc = 0, *b_rk_bc = 0, *b_rk_wn = 0;
        const float *a_rk_wp = 0, *a_rk_wc = 0, *a_rk_bc = 0, *a_rk_wn = 0;
        if (is_v5) {
            b_rk_wp = F; F += rk_hid * RK_CH;
            b_rk_wc = F; F += rk_hid * RK_CH;
            b_rk_bc = F; F += rk_hid;
            b_rk_wn = F; F += rk_hid * RK_CH;
            a_rk_wp = F; F += rk_hid * RK_CH;
            a_rk_wc = F; F += rk_hid * RK_CH;
            a_rk_bc = F; F += rk_hid;
            a_rk_wn = F; F += rk_hid * RK_CH;
        }

        const float *b_bk0 = F; F += 2 * inst_hid;
        const float *b_bk1 = F; F += 2 * inst_hid;
        const float *r_glob_sc = 0, *r_sp_g = 0, *r_sp_b = 0;
        if (has_film) {
            r_glob_sc = F + reg * gdim; F += 4 * gdim;
        }
        const float *b_cproj = F; F += d;
        const float *b_cglu = F; F += 2 * d;
        if (has_film) {
            r_sp_g = F + reg * d; F += 4 * d;
            r_sp_b = F + reg * d; F += 4 * d;
        }
        const float *b_rinp = F; F += d;

        /* 1. Untied Bid/Ask encoders (+ RankConv10 & zb-za for v5) */
        {
            int i = 0;
            for (; i + 8 <= sdim; i += 8) {
                _mm256_storeu_ps(s_sc  + i, _mm256_mul_ps(_mm256_loadu_ps(sb[0] + i), _mm256_loadu_ps(i0_Sc + i)));
                _mm256_storeu_ps(s_sc1 + i, _mm256_mul_ps(_mm256_loadu_ps(sb[1] + i), _mm256_loadu_ps(i1_Sc + i)));
            }
            for (; i < sdim; i++) {
                s_sc[i]  = sb[0][i] * i0_Sc[i];
                s_sc1[i] = sb[1][i] * i1_Sc[i];
            }
        }
        matvec_q8_2x(W, b_bid, s_sc, s_sc1, eb0, eb1, s_hid, sdim, fp16_sp);
        W += s_hid * sdim;

        {
            int i = 0;
            for (; i + 8 <= sdim; i += 8) {
                _mm256_storeu_ps(s_sc  + i, _mm256_mul_ps(_mm256_loadu_ps(sa[0] + i), _mm256_loadu_ps(i0_Sc + sdim + i)));
                _mm256_storeu_ps(s_sc1 + i, _mm256_mul_ps(_mm256_loadu_ps(sa[1] + i), _mm256_loadu_ps(i1_Sc + sdim + i)));
            }
            for (; i < sdim; i++) {
                s_sc[i]  = sa[0][i] * i0_Sc[sdim + i];
                s_sc1[i] = sa[1][i] * i1_Sc[sdim + i];
            }
        }
        matvec_q8_2x(W, b_ask, s_sc, s_sc1, ea0, ea1, s_hid, sdim, fp16_sp);
        W += s_hid * sdim;

        int in0, in1;
        if (is_v5) {
            int rk_out = 4 * rk_hid;
            int stot = s_hid + rk_out;
            int i = 0;
            for (; i + 8 <= s_hid; i += 8) {
                _mm256_storeu_ps(zb0 + i, gelu256_ps(_mm256_loadu_ps(eb0 + i)));
                _mm256_storeu_ps(za0 + i, gelu256_ps(_mm256_loadu_ps(ea0 + i)));
                _mm256_storeu_ps(zb1 + i, gelu256_ps(_mm256_loadu_ps(eb1 + i)));
                _mm256_storeu_ps(za1 + i, gelu256_ps(_mm256_loadu_ps(ea1 + i)));
            }
            for (; i < s_hid; i++) {
                zb0[i] = gelu(eb0[i]); za0[i] = gelu(ea0[i]);
                zb1[i] = gelu(eb1[i]); za1[i] = gelu(ea1[i]);
            }
            eval_rank_conv10(fr->rk_b[0], b_rk_wp, b_rk_wc, b_rk_bc, b_rk_wn, rk_hid, zb0 + s_hid);
            eval_rank_conv10(fr->rk_a[0], a_rk_wp, a_rk_wc, a_rk_bc, a_rk_wn, rk_hid, za0 + s_hid);
            eval_rank_conv10(fr->rk_b[1], b_rk_wp, b_rk_wc, b_rk_bc, b_rk_wn, rk_hid, zb1 + s_hid);
            eval_rank_conv10(fr->rk_a[1], a_rk_wp, a_rk_wc, a_rk_bc, a_rk_wn, rk_hid, za1 + s_hid);

            memcpy(bk0_in, zb0, (size_t)stot * sizeof(float));
            memcpy(bk0_in + stot, za0, (size_t)stot * sizeof(float));
            {
                int k = 0;
                for (; k + 8 <= stot; k += 8)
                    _mm256_storeu_ps(bk0_in + 2 * stot + k, _mm256_sub_ps(_mm256_loadu_ps(zb0 + k), _mm256_loadu_ps(za0 + k)));
                for (; k < stot; k++) bk0_in[2 * stot + k] = zb0[k] - za0[k];
            }
            memcpy(bk0_in + 3 * stot, fr->pair0_v5, PAIR0_DIM_V5 * sizeof(float));
            in0 = 3 * stot + PAIR0_DIM_V5;

            memcpy(bk1_in, zb1, (size_t)stot * sizeof(float));
            memcpy(bk1_in + stot, za1, (size_t)stot * sizeof(float));
            {
                int k = 0;
                for (; k + 8 <= stot; k += 8)
                    _mm256_storeu_ps(bk1_in + 2 * stot + k, _mm256_sub_ps(_mm256_loadu_ps(zb1 + k), _mm256_loadu_ps(za1 + k)));
                for (; k < stot; k++) bk1_in[2 * stot + k] = zb1[k] - za1[k];
            }
            memcpy(bk1_in + 3 * stot, fr->pair1_v5, PAIR1_DIM_V5 * sizeof(float));
            in1 = 3 * stot + PAIR1_DIM_V5;
        } else {
            int i = 0;
            for (; i + 8 <= s_hid; i += 8) {
                _mm256_storeu_ps(bk0_in + i, gelu256_ps(_mm256_loadu_ps(eb0 + i)));
                _mm256_storeu_ps(bk0_in + s_hid + i, gelu256_ps(_mm256_loadu_ps(ea0 + i)));
                _mm256_storeu_ps(bk1_in + i, gelu256_ps(_mm256_loadu_ps(eb1 + i)));
                _mm256_storeu_ps(bk1_in + s_hid + i, gelu256_ps(_mm256_loadu_ps(ea1 + i)));
            }
            for (; i < s_hid; i++) {
                bk0_in[i] = gelu(eb0[i]); bk0_in[s_hid + i] = gelu(ea0[i]);
                bk1_in[i] = gelu(eb1[i]); bk1_in[s_hid + i] = gelu(ea1[i]);
            }
            const float *p0_leg = (ver == 4) ? fr->pair0_v4 : fr->pair0_v3;
            memcpy(bk0_in + 2 * s_hid, p0_leg, PAIR0_DIM_V4 * sizeof(float));
            memcpy(bk1_in + 2 * s_hid, fr->pair1_v4, PAIR1_DIM_V4 * sizeof(float));
            in0 = 2 * s_hid + PAIR0_DIM_V4;
            in1 = 2 * s_hid + PAIR1_DIM_V4;
        }

        /* 2. Paired Book GLU blocks (+ u1 - u0 for v5) */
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

        int cr_off = 2 * inst_hid;
        if (is_v5) {
            int i = 0;
            for (; i + 8 <= inst_hid; i += 8)
                _mm256_storeu_ps(cr_in + 2 * inst_hid + i, _mm256_sub_ps(_mm256_loadu_ps(cr_in + inst_hid + i), _mm256_loadu_ps(cr_in + i)));
            for (; i < inst_hid; i++) cr_in[2 * inst_hid + i] = cr_in[inst_hid + i] - cr_in[i];
            cr_off = 3 * inst_hid;
            for (i = 0; i + 8 <= gdim; i += 8)
                _mm256_storeu_ps(cr_in + cr_off + i, _mm256_mul_ps(_mm256_loadu_ps(fr->glob_v5 + i), _mm256_loadu_ps(r_glob_sc + i)));
            for (; i < gdim; i++) cr_in[cr_off + i] = fr->glob_v5[i] * r_glob_sc[i];
        } else if (has_film) {
            int i = 0;
            for (; i + 8 <= gdim; i += 8)
                _mm256_storeu_ps(cr_in + cr_off + i, _mm256_mul_ps(_mm256_loadu_ps(fr->glob_v4 + i), _mm256_loadu_ps(r_glob_sc + i)));
            for (; i < gdim; i++) cr_in[cr_off + i] = fr->glob_v4[i] * r_glob_sc[i];
        } else {
            memcpy(cr_in + cr_off, fr->glob_v4, (size_t)gdim * sizeof(float));
        }

        /* 3. Cross-Book & Clock Block (+ RegimeFiLM for v4/v5) */
        int cr_dim = cr_off + gdim;
        matvec_q8(W, b_cproj, cr_in, f_sp, d, cr_dim, fp16_sp);
        W += d * cr_dim;
        if (fp16_sp) {
            lnorm0(f_sp, nz, d);
            matvec_q8(W, b_cglu, nz, cell_buf, 2 * d, d, fp16_sp);
        } else {
            lnorm0_matvec_q8_ln(W, b_cglu, f_sp, nz, cell_buf, 2 * d, d);
        }
        W += 2 * d * d;
        {
            int i = 0;
            for (; i + 8 <= d; i += 8)
                _mm256_storeu_ps(f_sp + i, _mm256_fmadd_ps(_mm256_loadu_ps(cell_buf + i), sigm256_ps(_mm256_loadu_ps(cell_buf + d + i)), _mm256_loadu_ps(f_sp + i)));
            for (; i < d; i++) f_sp[i] += cell_buf[i] * sigm(cell_buf[d + i]);
        }
        if (has_film) {
            int i = 0;
            for (; i + 8 <= d; i += 8)
                _mm256_storeu_ps(f_sp + i, _mm256_fmadd_ps(_mm256_loadu_ps(f_sp + i), _mm256_loadu_ps(r_sp_g + i), _mm256_loadu_ps(r_sp_b + i)));
            for (; i < d; i++) f_sp[i] = f_sp[i] * r_sp_g[i] + r_sp_b[i];
        }

        /* 4. Recurrent Backbone (MinGRU | RGLRUv2/3/4/5 | GLAv5) */
        matvec_q8(W, b_rinp, f_sp, z, d, d, fp16_sp);
        W += d * d;

        float *h_base = S;
        float *c_base = S + L * H_st;
        int c_stride = (K > 1) ? (K - 1) * d : 0;

        for (int l = 0; l < L; l++) {
            float *hl = h_base + l * H_st;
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

            int hk = 0, hv = H_st, crows = 0;
            if (ctype == 4) {
                hk = gla_heads * gla_dk;
                hv = H_st / gla_dk;
                crows = 3 * hk + 3 * hv;
            } else if (ctype > 0) {
                crows = 4 * H_st;
            } else {
                crows = 2 * H_st;
            }

            const float *b_cell = F; F += crows;
            const float *r_kf_b = 0;
            if (ctype == 3) {
                r_kf_b = F + reg * H_st; F += 4 * H_st;
            } else if (ctype == 4) {
                r_kf_b = F + reg * hk; F += 4 * hk;
            }

            matvec_q8(W, b_cell, u_ptr, cell_buf, crows, d, fp16_sp);
            W += crows * d;

            if (ctype == 0) {
                int j = 0;
                __m256 zero = _mm256_setzero_ps(), half = _mm256_set1_ps(0.5f);
                for (; j + 8 <= H_st; j += 8) {
                    __m256 hx = _mm256_loadu_ps(cell_buf + H_st + j);
                    __m256 g = _mm256_blendv_ps(sigm256_ps(hx), _mm256_add_ps(hx, half), _mm256_cmp_ps(hx, zero, _CMP_GE_OQ));
                    __m256 hp = _mm256_loadu_ps(hl + j);
                    __m256 hn = _mm256_fmadd_ps(sigm256_ps(_mm256_loadu_ps(cell_buf + j)), _mm256_sub_ps(g, hp), hp);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, hn);
                }
                for (; j < H_st; j++) {
                    float hx = cell_buf[H_st + j];
                    float g = hx >= 0.0f ? hx + 0.5f : sigm(hx);
                    hl[j] += sigm(cell_buf[j]) * (g - hl[j]);
                    h_tmp[j] = hl[j];
                }
            } else if (ctype == 1) {
                int j = 0;
                __m256 one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-6f);
                for (; j + 8 <= H_st; j += 8) {
                    __m256 kf_bf = bf16_round256_ps(_mm256_loadu_ps(cell_buf + j));
                    __m256 a = bf16_round256_ps(sigm256_ps(kf_bf));
                    __m256 ig = bf16_round256_ps(sigm256_ps(bf16_round256_ps(_mm256_loadu_ps(cell_buf + H_st + j))));
                    __m256 cand = bf16_round256_ps(tanh256_ps(bf16_round256_ps(_mm256_loadu_ps(cell_buf + 2 * H_st + j))));
                    __m256 oma2 = _mm256_max_ps(_mm256_fnmadd_ps(a, a, one), eps);
                    __m256 b_val = _mm256_mul_ps(_mm256_sqrt_ps(oma2), _mm256_mul_ps(ig, cand));
                    __m256 hn = _mm256_fmadd_ps(a, _mm256_loadu_ps(hl + j), b_val);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, _mm256_mul_ps(hn, silu256_ps(_mm256_loadu_ps(cell_buf + 3 * H_st + j))));
                }
                for (; j < H_st; j++) {
                    float kf_bf = bf16_round_ss(cell_buf[j]);
                    float a = bf16_round_ss(sigm(kf_bf));
                    float ig = bf16_round_ss(sigm(bf16_round_ss(cell_buf[H_st + j])));
                    float cand = bf16_round_ss(2.0f * sigm(2.0f * bf16_round_ss(cell_buf[2 * H_st + j])) - 1.0f);
                    float b_val = sqrtf(fmaxf(1.0f - a * a, 1e-6f)) * (ig * cand);
                    hl[j] = a * hl[j] + b_val;
                    h_tmp[j] = hl[j] * siluf(cell_buf[3 * H_st + j]);
                }
            } else if (ctype == 2) {
                int j = 0;
                __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-7f);
                __m256 klo = _mm256_set1_ps(-20.0f), khi = _mm256_set1_ps(11.0f);
                for (; j + 8 <= H_st; j += 8) {
                    __m256 kf = _mm256_max_ps(klo, _mm256_min_ps(khi, _mm256_loadu_ps(cell_buf + j)));
                    __m256 a = sigm256_ps(kf);
                    __m256 am = sigm256_ps(_mm256_sub_ps(zero, kf));
                    __m256 oma2 = _mm256_max_ps(_mm256_mul_ps(am, _mm256_add_ps(one, a)), eps);
                    __m256 ig = sigm256_ps(_mm256_loadu_ps(cell_buf + H_st + j));
                    __m256 cand = tanh256_ps(_mm256_loadu_ps(cell_buf + 2 * H_st + j));
                    __m256 b_val = _mm256_mul_ps(_mm256_sqrt_ps(oma2), _mm256_mul_ps(ig, cand));
                    __m256 hn = _mm256_fmadd_ps(a, _mm256_loadu_ps(hl + j), b_val);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, _mm256_mul_ps(hn, silu256_ps(_mm256_loadu_ps(cell_buf + 3 * H_st + j))));
                }
                for (; j < H_st; j++) {
                    float kf = clampf(cell_buf[j], -20.0f, 11.0f);
                    float a = sigm(kf);
                    float oma2 = fmaxf(sigm(-kf) * (1.0f + a), 1e-7f);
                    float ig = sigm(cell_buf[H_st + j]);
                    float cand = 2.0f * sigm(2.0f * cell_buf[2 * H_st + j]) - 1.0f;
                    float b_val = sqrtf(oma2) * (ig * cand);
                    hl[j] = a * hl[j] + b_val;
                    h_tmp[j] = hl[j] * siluf(cell_buf[3 * H_st + j]);
                }
            } else if (ctype == 3) {
                /* Soft-Convex Bounded-Gain RGLRUv4 / RGLRUv5 + r_kf_b */
                int j = 0;
                __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
                __m256 klo = _mm256_set1_ps(-20.0f), khi = _mm256_set1_ps(11.0f);
                __m256 vgam = _mm256_set1_ps(gamma_sc), vg2 = _mm256_set1_ps(gamma_sc * gamma_sc);
                for (; j + 8 <= H_st; j += 8) {
                    __m256 kf_raw = _mm256_add_ps(_mm256_loadu_ps(cell_buf + j), _mm256_loadu_ps(r_kf_b + j));
                    __m256 kf = _mm256_max_ps(klo, _mm256_min_ps(khi, kf_raw));
                    __m256 a = sigm256_ps(kf);
                    __m256 oma = sigm256_ps(_mm256_sub_ps(zero, kf));
                    __m256 opa = _mm256_add_ps(one, a);
                    __m256 ratio = _mm256_mul_ps(opa, rcp_nr256_ps(_mm256_fmadd_ps(oma, vg2, opa)));
                    __m256 g = _mm256_mul_ps(_mm256_mul_ps(oma, vgam), _mm256_sqrt_ps(ratio));
                    __m256 ig = sigm256_ps(_mm256_loadu_ps(cell_buf + H_st + j));
                    __m256 cand = tanh256_ps(_mm256_loadu_ps(cell_buf + 2 * H_st + j));
                    __m256 b_val = _mm256_mul_ps(g, _mm256_mul_ps(ig, cand));
                    __m256 hn = _mm256_fmadd_ps(a, _mm256_loadu_ps(hl + j), b_val);
                    _mm256_storeu_ps(hl + j, hn);
                    _mm256_storeu_ps(h_tmp + j, _mm256_mul_ps(hn, silu256_ps(_mm256_loadu_ps(cell_buf + 3 * H_st + j))));
                }
                for (; j < H_st; j++) {
                    float kf = clampf(cell_buf[j] + r_kf_b[j], -20.0f, 11.0f);
                    float a = sigm(kf);
                    float oma = sigm(-kf);
                    float opa = 1.0f + a;
                    float g = oma * gamma_sc * sqrtf(opa / (opa + oma * gamma_sc * gamma_sc));
                    float ig = sigm(cell_buf[H_st + j]);
                    float cand = 2.0f * sigm(2.0f * cell_buf[2 * H_st + j]) - 1.0f;
                    hl[j] = a * hl[j] + g * (ig * cand);
                    h_tmp[j] = hl[j] * siluf(cell_buf[3 * H_st + j]);
                }
            } else {
                /* ctype == 4: Bounded-Gain Matrix-Associative Memory GLAv5 (S_t in R^{gla_heads x gla_dk x dv}) */
                int dv = hv / gla_heads;
                const float *kf_p = cell_buf;
                const float *kr_p = cell_buf + hk;
                const float *qr_p = cell_buf + 2 * hk;
                const float *ki_p = cell_buf + 3 * hk;
                const float *vr_p = cell_buf + 3 * hk + hv;
                const float *gz_p = cell_buf + 3 * hk + 2 * hv;

                float a_arr[128], gk_arr[128];
                float inv_rt_dk = 1.0f / sqrtf((float)gla_dk);
                __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
                __m256 klo = _mm256_set1_ps(-20.0f), khi = _mm256_set1_ps(11.0f);
                __m256 vgam = _mm256_set1_ps(gamma_sc), vg2 = _mm256_set1_ps(gamma_sc * gamma_sc);
                __m256 virt = _mm256_set1_ps(inv_rt_dk);
                int j = 0;
                for (; j + 8 <= hk; j += 8) {
                    __m256 kf_raw = _mm256_add_ps(_mm256_loadu_ps(kf_p + j), _mm256_loadu_ps(r_kf_b + j));
                    __m256 kf = _mm256_max_ps(klo, _mm256_min_ps(khi, kf_raw));
                    __m256 a = sigm256_ps(kf);
                    __m256 oma = sigm256_ps(_mm256_sub_ps(zero, kf));
                    __m256 opa = _mm256_add_ps(one, a);
                    __m256 ratio = _mm256_mul_ps(opa, rcp_nr256_ps(_mm256_fmadd_ps(oma, vg2, opa)));
                    __m256 g = _mm256_mul_ps(_mm256_mul_ps(oma, vgam), _mm256_sqrt_ps(ratio));
                    __m256 k_vec = _mm256_mul_ps(tanh256_ps(_mm256_loadu_ps(kr_p + j)), virt);
                    _mm256_storeu_ps(a_arr + j, a);
                    _mm256_storeu_ps(gk_arr + j, _mm256_mul_ps(g, k_vec));
                }
                for (; j < hk; j++) {
                    float kf = clampf(kf_p[j] + r_kf_b[j], -20.0f, 11.0f);
                    float a = sigm(kf), oma = sigm(-kf), opa = 1.0f + a;
                    float g = oma * gamma_sc * sqrtf(opa / (opa + oma * gamma_sc * gamma_sc));
                    float kv = (2.0f * sigm(2.0f * kr_p[j]) - 1.0f) * inv_rt_dk;
                    a_arr[j] = a;
                    gk_arr[j] = g * kv;
                }

                for (int h_i = 0; h_i < gla_heads; h_i++) {
                    const float *qh_raw = qr_p + h_i * gla_dk;
                    float sq = (float)gla_dk;
                    for (int mk = 0; mk < gla_dk; mk++) sq += qh_raw[mk] * qh_raw[mk];
                    float inv_qn = 1.0f / sqrtf(sq);
                    float q_h[32];
                    for (int mk = 0; mk < gla_dk; mk++) q_h[mk] = qh_raw[mk] * inv_qn;

                    int v_off = h_i * dv;
                    if (dv == 32) {
                        __m256 vv0 = _mm256_mul_ps(sigm256_ps(_mm256_loadu_ps(ki_p + v_off)),      tanh256_ps(_mm256_loadu_ps(vr_p + v_off)));
                        __m256 vv1 = _mm256_mul_ps(sigm256_ps(_mm256_loadu_ps(ki_p + v_off + 8)),  tanh256_ps(_mm256_loadu_ps(vr_p + v_off + 8)));
                        __m256 vv2 = _mm256_mul_ps(sigm256_ps(_mm256_loadu_ps(ki_p + v_off + 16)), tanh256_ps(_mm256_loadu_ps(vr_p + v_off + 16)));
                        __m256 vv3 = _mm256_mul_ps(sigm256_ps(_mm256_loadu_ps(ki_p + v_off + 24)), tanh256_ps(_mm256_loadu_ps(vr_p + v_off + 24)));
                        __m256 vo0 = _mm256_setzero_ps(), vo1 = vo0, vo2 = vo0, vo3 = vo0;

                        for (int mk = 0; mk < gla_dk; mk++) {
                            int idx = h_i * gla_dk + mk;
                            __m256 va = _mm256_set1_ps(a_arr[idx]);
                            __m256 vgk = _mm256_set1_ps(gk_arr[idx]);
                            __m256 vq = _mm256_set1_ps(q_h[mk]);
                            float *sm = hl + idx * 32;
                            __m256 s0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(sm),      _mm256_mul_ps(vgk, vv0));
                            __m256 s1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(sm + 8),  _mm256_mul_ps(vgk, vv1));
                            __m256 s2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(sm + 16), _mm256_mul_ps(vgk, vv2));
                            __m256 s3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(sm + 24), _mm256_mul_ps(vgk, vv3));
                            _mm256_storeu_ps(sm, s0);
                            _mm256_storeu_ps(sm + 8, s1);
                            _mm256_storeu_ps(sm + 16, s2);
                            _mm256_storeu_ps(sm + 24, s3);
                            vo0 = _mm256_fmadd_ps(vq, s0, vo0);
                            vo1 = _mm256_fmadd_ps(vq, s1, vo1);
                            vo2 = _mm256_fmadd_ps(vq, s2, vo2);
                            vo3 = _mm256_fmadd_ps(vq, s3, vo3);
                        }
                        _mm256_storeu_ps(h_tmp + v_off,      _mm256_mul_ps(vo0, silu256_ps(_mm256_loadu_ps(gz_p + v_off))));
                        _mm256_storeu_ps(h_tmp + v_off + 8,  _mm256_mul_ps(vo1, silu256_ps(_mm256_loadu_ps(gz_p + v_off + 8))));
                        _mm256_storeu_ps(h_tmp + v_off + 16, _mm256_mul_ps(vo2, silu256_ps(_mm256_loadu_ps(gz_p + v_off + 16))));
                        _mm256_storeu_ps(h_tmp + v_off + 24, _mm256_mul_ps(vo3, silu256_ps(_mm256_loadu_ps(gz_p + v_off + 24))));
                    } else {
                        float v_vec[128], o_vec[128] = {0};
                        for (int vi = 0; vi < dv; vi++)
                            v_vec[vi] = sigm(ki_p[v_off + vi]) * (2.0f * sigm(2.0f * vr_p[v_off + vi]) - 1.0f);
                        for (int mk = 0; mk < gla_dk; mk++) {
                            int idx = h_i * gla_dk + mk;
                            float a_s = a_arr[idx], gk_s = gk_arr[idx], q_s = q_h[mk];
                            float *sm = hl + idx * dv;
                            for (int vi = 0; vi < dv; vi++) {
                                float s_now = a_s * sm[vi] + gk_s * v_vec[vi];
                                sm[vi] = s_now;
                                o_vec[vi] += q_s * s_now;
                            }
                        }
                        for (int vi = 0; vi < dv; vi++)
                            h_tmp[v_off + vi] = o_vec[vi] * siluf(gz_p[v_off + vi]);
                    }
                }
            }

            const float *b_out = F; F += d;
            matvec_q8(W, b_out, h_tmp, cell_buf, d, hv, fp16_sp);
            W += d * hv;
            {
                int i = 0;
                for (; i + 8 <= d; i += 8)
                    _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_loadu_ps(z + i), _mm256_loadu_ps(cell_buf + i)));
                for (; i < d; i++) z[i] += cell_buf[i];
            }

            const float *b_mlp = F; F += 2 * d;
            if (fp16_sp) {
                lnorm0(z, nz, d);
                matvec16(W, b_mlp, nz, cell_buf, 2 * d, d);
            } else {
                lnorm0_matvec_q8_ln(W, b_mlp, z, nz, cell_buf, 2 * d, d);
            }
            W += 2 * d * d;
            {
                int i = 0;
                for (; i + 8 <= d; i += 8)
                    _mm256_storeu_ps(z + i, _mm256_fmadd_ps(_mm256_loadu_ps(cell_buf + i), sigm256_ps(_mm256_loadu_ps(cell_buf + d + i)), _mm256_loadu_ps(z + i)));
                for (; i < d; i++) z[i] += cell_buf[i] * sigm(cell_buf[d + i]);
            }
        }

        /* 5. Readout Head + Direct Physical Hazard Tower (for v5) */
        if (!do_head) return;
        int n_exp = (hz > 0) ? hz : 1;
        int hrows = (hz > 0) ? (hz * 2 * NB_TOT + hz) : (2 * NB_TOT);
        if (is_v5 && hz > 0 && !fp16_sp && fabsf(w15) < 1e-8f) {
            const float *nw_hd = F + reg * d; F += 4 * d;
            const float *nb_hd = F + reg * d; F += 4 * d;
            const float *b_head = F + reg * hrows; F += 4 * hrows;
            const uint16_t *W_reg = W + (long)reg * hrows * d;
            int vnni = has_vnni();
            Q8 *qz = q8get_head_z(W_reg, b_head, hz, d, vnni ? 2 : 0);
            if (qz && d <= 4096) {
                lnorm_wb(z, nw_hd, nb_hd, head_nm, d);
                int zrows = qz->rows;
                matvec_q8_packed(qz, qz->bz, head_nm, lg, zrows, d, vnni);
                const float *hz_w1 = F; F += 32 * HZ_PHYS_DIM;
                const float *hz_b1 = F; F += 32;
                const float *hz_w2 = F + reg * hz * 32; F += 4 * hz * 32;
                const float *hz_b2 = F + reg * hz;
                float *gl_ptr = lg + hz * 2 * NB_Z;
                eval_hz_mlp(hz_w1, hz_b1, hz_w2, hz_b2, fr->hz_phys, hz, gl_ptr);
                float gp[16];
                float gmx = gl_ptr[0];
                for (int h = 1; h < hz; h++) if (gl_ptr[h] > gmx) gmx = gl_ptr[h];
                float gsum = 0.0f;
                for (int h = 0; h < hz; h++) {
                    gp[h] = fast_expf(gl_ptr[h] - gmx);
                    gsum += gp[h];
                }
                for (int h = 0; h < hz; h++) gp[h] /= gsum;

                float u_r = Z_UNITS[reg];
                __m256 vu_r = _mm256_set1_ps(u_r), vspr = _mm256_set1_ps(fr->spr_i0);
                __m256 vlo = _mm256_set1_ps(-2.0f), vhi = _mm256_set1_ps(2.0f), vsgn = _mm256_set1_ps(-0.0f);
                for (int t = 0; t < 2; t++) {
                    float num_z = 0.0f, den_z = 0.0f;
                    for (int h = 0; h < hz; h++) {
                        float wh = gp[h];
                        const float *lt_z = lg + (h * 2 + t) * NB_Z;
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
                    float p = num_z / (den_z + 1e-4f);
                    if (t == 0) *out_p0 = mw * p;
                    else *out_p1 = mw * p;
                }
                return;
            }
            F -= (8 * d + 4 * hrows);
        }
        if (is_v5) {
            const float *nw_hd = F + reg * d; F += 4 * d;
            const float *nb_hd = F + reg * d; F += 4 * d;
            const float *b_head = F + reg * hrows; F += 4 * hrows;
            lnorm_wb(z, nw_hd, nb_hd, head_nm, d);
            matvec_q8(W + (long)reg * hrows * d, b_head, head_nm, lg, hrows, d, fp16_sp);
            W += 4L * hrows * d;
            if (hz > 0) {
                const float *hz_w1 = F; F += 32 * HZ_PHYS_DIM;
                const float *hz_b1 = F; F += 32;
                const float *hz_w2 = F + reg * hz * 32; F += 4 * hz * 32;
                const float *hz_b2 = F + reg * hz; F += 4 * hz;
                float *gl_ptr = lg + hz * 2 * NB_TOT;
                eval_hz_mlp(hz_w1, hz_b1, hz_w2, hz_b2, fr->hz_phys, hz, gl_ptr);
            }
        } else if (ver == 4) {
            const float *nw_hd = F + reg * d; F += 4 * d;
            const float *nb_hd = F + reg * d; F += 4 * d;
            const float *b_head = F; F += hrows;
            lnorm_wb(z, nw_hd, nb_hd, head_nm, d);
            matvec_q8(W, b_head, head_nm, lg, hrows, d, fp16_sp);
            W += hrows * d;
        } else {
            const float *b_head = F; F += hrows;
            lnorm0(z, head_nm, d);
            matvec_q8(W, b_head, head_nm, lg, hrows, d, fp16_sp);
            W += hrows * d;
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
        __m256 vu_r = _mm256_set1_ps(u_r), vspr = _mm256_set1_ps(fr->spr_i0);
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
            if (t == 0) *out_p0 = mw * p;
            else *out_p1 = mw * p;
        }
}

static void wlob5_step_ex(
    int nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp,
    const float *x_raw, float *out, int need_out, float skip_head_age
) {
    int need_v5 = 0, need_leg = 0;
    for (int m = 0; m < nm; m++) {
        float mw = Wfp[m][reg];
        if (fabsf(mw) < 1e-8f) continue;
        int ver = hdr[HDR_STRIDE * m + 12];
        if (ver >= 5) need_v5 = 1;
        else need_leg = 1;
    }
    if (!need_v5 && !need_leg) {
        if (nm > 0 && hdr[12] >= 5) need_v5 = 1;
        else need_leg = 1;
    }

    FEBatchFrame fr;
    fr.spr_i0 = 1.0f;
    wlob5_fe_compute(
        reg, um_var, need_v5, need_leg, dscale, FT_d, FT_pnl, FE_S, x_raw,
        fr.sb_v5, fr.sa_v5, fr.sb_leg, fr.sa_leg,
        fr.rk_b, fr.rk_a,
        fr.pair0_v3, fr.pair0_v4, fr.pair0_v5,
        fr.pair1_v4, fr.pair1_v5,
        fr.glob_v4, fr.glob_v5, fr.hz_phys, &fr.spr_i0
    );

    double age = FE_S[563];
    int do_head = need_out && !(skip_head_age > 0.0f && (float)age >= skip_head_age);
    int rev = ((int)FE_S[1020]) & 1;
    FE_S[1020] = (double)(rev ^ 1);

    float mp0[MAX_WL_NM] = {0}, mp1[MAX_WL_NM] = {0};
    float extra0 = 0.0f, extra1 = 0.0f;
    for (int idx = 0; idx < nm; idx++) {
        int m = rev ? (nm - 1 - idx) : idx;
        if (fabsf(Wfp[m][reg]) < 1e-8f) continue;
        float p0 = 0.0f, p1 = 0.0f;
        wlob5_model_step(reg, hdr + HDR_STRIDE * m, Wfp[m], Whp[m], Sp[m], &fr, do_head, &p0, &p1);
        if (m < MAX_WL_NM) {
            mp0[m] = p0;
            mp1[m] = p1;
        } else {
            extra0 += p0;
            extra1 += p1;
        }
    }
    if (!do_head) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        return;
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    int n_lim = (nm < MAX_WL_NM) ? nm : MAX_WL_NM;
    for (int m = 0; m < n_lim; m++) {
        acc0 += mp0[m];
        acc1 += mp1[m];
    }
    acc0 += extra0;
    acc1 += extra1;
    out[0] = guard(acc0);
    out[1] = guard(acc1);
}

void wlob5_step(
    int nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp,
    const float *x_raw, float *out
) {
    wlob5_step_ex(nm, reg, um_var, dscale, FT_d, FT_pnl, FE_S, hdr, Wfp, Whp, Sp, x_raw, out, 1, 0.0f);
}

extern void mg_step_ex(
    int nm, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp,
    const float *x, float *out, int need_out
);

static inline void apply_mg_sw(
    const float *x_raw, const float *sw_r,
    int nm10s, float **m10s_dst, const float **m10s_src, const int *m10s_tail,
    int *last_st
) {
    if (!sw_r || nm10s <= 0) return;
    float s = 0.0f;
    for (int k = 0; k < 22; k++) s += x_raw[k] * sw_r[k];
    s += sw_r[22];
    int st = (int)lrintf(s) - 1;
    if (st < 0) st = 0;
    else if (st > 3) st = 3;
    if (st != *last_st) {
        *last_st = st;
        for (int j = 0; j < nm10s; j++) {
            int tail = m10s_tail[j];
            memcpy(m10s_dst[j], m10s_src[j] + (size_t)st * (size_t)tail, (size_t)tail * sizeof(float));
        }
    }
}

static void wlob5_qmix_step_ex(
    int wl_nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *wl_hdr, const float **wl_Wfp, const uint16_t **wl_Whp, float **wl_Sp,
    int mg_nm, const int *mg_hdr, const float **mg_Wfp, const uint16_t **mg_Whp, float **mg_Sp,
    const float *sw_r, int nm10s, float **m10s_dst, const float **m10s_src, const int *m10s_tail,
    int *last_st, const float *qm4, const float *x_raw, float *out, int need_out
) {
    float w0 = qm4[0], w300 = qm4[1], w1000 = qm4[2], t0 = qm4[3];
    float skip_head_age = 0.0f;
    if (fabsf(w300) <= 1e-7f && fabsf(w1000) <= 1e-7f && t0 <= 300.0f) skip_head_age = 300.0f;
    else if (fabsf(w1000) <= 1e-7f) skip_head_age = 1000.0f;

    float yw[2], ym[2];
    wlob5_step_ex(
        wl_nm, reg, um_var, dscale, FT_d, FT_pnl, FE_S,
        wl_hdr, wl_Wfp, wl_Whp, wl_Sp, x_raw, yw, need_out, skip_head_age
    );
    double age = FE_S[563];
    double dm;
    if (age <= (double)t0) {
        dm = (double)w0;
    } else if (age < 300.0) {
        double den = 300.0 - (double)t0;
        if (den < 1.0) den = 1.0;
        dm = (double)w0 + ((double)w300 - (double)w0) * ((age - (double)t0) / den);
    } else if (age < 1000.0) {
        dm = (double)w300 + ((double)w1000 - (double)w300) * ((age - 300.0) / 700.0);
    } else {
        dm = (double)w1000;
    }

    int need_mg_out = (need_out && dm < 1.0 - 1e-7) ? 1 : 0;
    apply_mg_sw(x_raw, sw_r, nm10s, m10s_dst, m10s_src, m10s_tail, last_st);
    mg_step_ex(mg_nm, mg_hdr, mg_Wfp, mg_Whp, mg_Sp, x_raw, ym, need_mg_out);

    if (!need_out) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        return;
    }
    if (dm <= 1e-7) {
        out[0] = ym[0];
        out[1] = ym[1];
    } else if (dm >= 1.0 - 1e-7) {
        out[0] = yw[0];
        out[1] = yw[1];
    } else {
        out[0] = (float)((1.0 - dm) * (double)ym[0] + dm * (double)yw[0]);
        out[1] = (float)((1.0 - dm) * (double)ym[1] + dm * (double)yw[1]);
    }
}

void wlob5_qmix_step(
    int wl_nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *wl_hdr, const float **wl_Wfp, const uint16_t **wl_Whp, float **wl_Sp,
    int mg_nm, const int *mg_hdr, const float **mg_Wfp, const uint16_t **mg_Whp, float **mg_Sp,
    const float *sw_r, int nm10s, float **m10s_dst, const float **m10s_src, const int *m10s_tail,
    int *last_st, const float *qm4, const float *x_raw, float *out
) {
    wlob5_qmix_step_ex(
        wl_nm, reg, um_var, dscale, FT_d, FT_pnl, FE_S, wl_hdr, wl_Wfp, wl_Whp, wl_Sp,
        mg_nm, mg_hdr, mg_Wfp, mg_Whp, mg_Sp, sw_r, nm10s, m10s_dst, m10s_src, m10s_tail,
        last_st, qm4, x_raw, out, 1
    );
}

static void wlob5_side_batch_frames(
    int mode, int T, int last_need_out,
    int wl_nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *wl_hdr, const float **wl_Wfp, const uint16_t **wl_Whp, float **wl_Sp,
    int mg_nm, const int *mg_hdr, const float **mg_Wfp, const uint16_t **mg_Whp, float **mg_Sp,
    const float *sw_r, int nm10s, float **m10s_dst, const float **m10s_src, const int *m10s_tail,
    int *last_st, const float *qm4, const float *X, float *out, FEBatchFrame *frames
) {
    if (T <= 0) return;

    if (mode == 0) {
        for (int t = 0; t < T; t++) {
            const float *x_row = X + (size_t)t * NF;
            int need_out = (t == T - 1) ? last_need_out : 0;
            apply_mg_sw(x_row, sw_r, nm10s, m10s_dst, m10s_src, m10s_tail, last_st);
            mg_step_ex(mg_nm, mg_hdr, mg_Wfp, mg_Whp, mg_Sp, x_row, out, need_out);
        }
        return;
    }

    int need_v5 = 0, need_leg = 0;
    for (int m = 0; m < wl_nm; m++) {
        float mw = wl_Wfp[m][reg];
        if (fabsf(mw) < 1e-8f) continue;
        int ver = wl_hdr[HDR_STRIDE * m + 12];
        if (ver >= 5) need_v5 = 1;
        else need_leg = 1;
    }
    if (!need_v5 && !need_leg) {
        if (wl_nm > 0 && wl_hdr[12] >= 5) need_v5 = 1;
        else need_leg = 1;
    }

    float w0 = 0.0f, w300 = 0.0f, w1000 = 0.0f, t0 = 0.0f, skip_head_age = 0.0f;
    if (mode == 2) {
        w0 = qm4[0]; w300 = qm4[1]; w1000 = qm4[2]; t0 = qm4[3];
        if (fabsf(w300) <= 1e-7f && fabsf(w1000) <= 1e-7f && t0 <= 300.0f) skip_head_age = 300.0f;
        else if (fabsf(w1000) <= 1e-7f) skip_head_age = 1000.0f;
    }

    float yw[2] = {0.0f, 0.0f};
    float ym[2] = {0.0f, 0.0f};
    double dm_last = 1.0;

    for (int off = 0; off < T; off += 128) {
        int n = (T - off < 128) ? (T - off) : 128;
        int is_last_chunk = (off + n == T);
        const float *Xc = X + (size_t)off * NF;

        for (int t = 0; t < n; t++) {
            FEBatchFrame *fr = frames + t;
            fr->spr_i0 = 1.0f;
            wlob5_fe_compute(
                reg, um_var, need_v5, need_leg, dscale, FT_d, FT_pnl, FE_S, Xc + (size_t)t * NF,
                fr->sb_v5, fr->sa_v5, fr->sb_leg, fr->sa_leg,
                fr->rk_b, fr->rk_a,
                fr->pair0_v3, fr->pair0_v4, fr->pair0_v5,
                fr->pair1_v4, fr->pair1_v5,
                fr->glob_v4, fr->glob_v5, fr->hz_phys, &fr->spr_i0
            );
            fr->age = FE_S[563];
        }

        int need_last = is_last_chunk && last_need_out;
        int do_head_last = 0;
        if (need_last) {
            if (mode == 1) {
                do_head_last = 1;
            } else {
                double age = frames[n - 1].age;
                if (age <= (double)t0) {
                    dm_last = (double)w0;
                } else if (age < 300.0) {
                    double den = 300.0 - (double)t0;
                    if (den < 1.0) den = 1.0;
                    dm_last = (double)w0 + ((double)w300 - (double)w0) * ((age - (double)t0) / den);
                } else if (age < 1000.0) {
                    dm_last = (double)w300 + ((double)w1000 - (double)w300) * ((age - 300.0) / 700.0);
                } else {
                    dm_last = (double)w1000;
                }
                do_head_last = !(skip_head_age > 0.0f && (float)age >= skip_head_age);
            }
        }

        int rev = ((int)FE_S[1020]) & 1;
        FE_S[1020] = (double)(rev ^ 1);
        float mp0[MAX_WL_NM] = {0}, mp1[MAX_WL_NM] = {0};
        float extra0 = 0.0f, extra1 = 0.0f;

        for (int idx = 0; idx < wl_nm; idx++) {
            int m = rev ? (wl_nm - 1 - idx) : idx;
            const int *hm = wl_hdr + HDR_STRIDE * m;
            const float *F = wl_Wfp[m];
            if (fabsf(F[reg]) < 1e-8f) continue;
            const uint16_t *W = wl_Whp[m];
            float *S = wl_Sp[m];
            for (int t = 0; t < n - 1; t++) {
                float d0, d1;
                wlob5_model_step(reg, hm, F, W, S, frames + t, 0, &d0, &d1);
            }
            float p0 = 0.0f, p1 = 0.0f;
            wlob5_model_step(reg, hm, F, W, S, frames + (n - 1), do_head_last, &p0, &p1);
            if (do_head_last) {
                if (m < MAX_WL_NM) {
                    mp0[m] = p0;
                    mp1[m] = p1;
                } else {
                    extra0 += p0;
                    extra1 += p1;
                }
            }
        }

        if (do_head_last) {
            float acc0 = 0.0f, acc1 = 0.0f;
            int n_lim = (wl_nm < MAX_WL_NM) ? wl_nm : MAX_WL_NM;
            for (int m = 0; m < n_lim; m++) {
                acc0 += mp0[m];
                acc1 += mp1[m];
            }
            acc0 += extra0;
            acc1 += extra1;
            yw[0] = guard(acc0);
            yw[1] = guard(acc1);
        }

        if (mode == 2) {
            int need_mg_last = (need_last && dm_last < 1.0 - 1e-7) ? 1 : 0;
            for (int t = 0; t < n; t++) {
                const float *x_row = Xc + (size_t)t * NF;
                int need_mg = (t == n - 1) ? need_mg_last : 0;
                apply_mg_sw(x_row, sw_r, nm10s, m10s_dst, m10s_src, m10s_tail, last_st);
                mg_step_ex(mg_nm, mg_hdr, mg_Wfp, mg_Whp, mg_Sp, x_row, ym, need_mg);
            }
        }
    }

    if (!last_need_out) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        return;
    }
    if (mode == 1) {
        out[0] = yw[0];
        out[1] = yw[1];
    } else if (dm_last <= 1e-7) {
        out[0] = ym[0];
        out[1] = ym[1];
    } else if (dm_last >= 1.0 - 1e-7) {
        out[0] = yw[0];
        out[1] = yw[1];
    } else {
        out[0] = (float)((1.0 - dm_last) * (double)ym[0] + dm_last * (double)yw[0]);
        out[1] = (float)((1.0 - dm_last) * (double)ym[1] + dm_last * (double)yw[1]);
    }
}

/* mode: 0 = mg only, 1 = wlob5 only, 2 = qmix (mg + wlob5) */
void wlob5_side_batch(
    int mode, int T, int last_need_out,
    int wl_nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *wl_hdr, const float **wl_Wfp, const uint16_t **wl_Whp, float **wl_Sp,
    int mg_nm, const int *mg_hdr, const float **mg_Wfp, const uint16_t **mg_Whp, float **mg_Sp,
    const float *sw_r, int nm10s, float **m10s_dst, const float **m10s_src, const int *m10s_tail,
    int *last_st, const float *qm4, const float *X, float *out
) {
    if (T <= 0) return;
    if (mode == 0) {
        wlob5_side_batch_frames(
            mode, T, last_need_out, wl_nm, reg, um_var, dscale, FT_d, FT_pnl, FE_S,
            wl_hdr, wl_Wfp, wl_Whp, wl_Sp, mg_nm, mg_hdr, mg_Wfp, mg_Whp, mg_Sp,
            sw_r, nm10s, m10s_dst, m10s_src, m10s_tail, last_st, qm4, X, out, 0
        );
        return;
    }
    FEBatchFrame *frames = (FEBatchFrame *)malloc(128 * sizeof(FEBatchFrame));
    if (!frames) return;
    wlob5_side_batch_frames(
        mode, T, last_need_out, wl_nm, reg, um_var, dscale, FT_d, FT_pnl, FE_S,
        wl_hdr, wl_Wfp, wl_Whp, wl_Sp, mg_nm, mg_hdr, mg_Wfp, mg_Whp, mg_Sp,
        sw_r, nm10s, m10s_dst, m10s_src, m10s_tail, last_st, qm4, X, out, frames
    );
    free(frames);
}

typedef struct {
    int mode;
    int wl_nm;
    int reg;
    int um_var;
    const float *dscale;
    const double *FT_d;
    const float *FT_pnl;
    double *FE_S;
    const int *wl_hdr;
    const float **wl_Wfp;
    const uint16_t **wl_Whp;
    float **wl_Sp;
    int mg_nm;
    const int *mg_hdr;
    const float **mg_Wfp;
    const uint16_t **mg_Whp;
    float **mg_Sp;
    const float *sw_r;
    int nm10s;
    float **m10s_dst;
    const float **m10s_src;
    const int *m10s_tail;
    int *last_st;
    const float *qm4;
    float *xb;
    float *out;
    FEBatchFrame *batch_frames;
} SideCtx;

void *wlob5_ctx_new(
    int mode,
    int wl_nm, int reg, int um_var, const float *dscale, const double *FT_d, const float *FT_pnl,
    double *FE_S, const int *wl_hdr, const float **wl_Wfp, const uint16_t **wl_Whp, float **wl_Sp,
    int mg_nm, const int *mg_hdr, const float **mg_Wfp, const uint16_t **mg_Whp, float **mg_Sp,
    const float *sw_r, int nm10s, float **m10s_dst, const float **m10s_src, const int *m10s_tail,
    int *last_st, const float *qm4, float *xb, float *out
) {
    SideCtx *c = (SideCtx *)malloc(sizeof(SideCtx));
    if (!c) return 0;
    c->batch_frames = (FEBatchFrame *)malloc(128 * sizeof(FEBatchFrame));
    if (!c->batch_frames) {
        free(c);
        return 0;
    }
    c->mode = mode;
    c->wl_nm = wl_nm;
    c->reg = reg;
    c->um_var = um_var;
    c->dscale = dscale;
    c->FT_d = FT_d;
    c->FT_pnl = FT_pnl;
    c->FE_S = FE_S;
    c->wl_hdr = wl_hdr;
    c->wl_Wfp = wl_Wfp;
    c->wl_Whp = wl_Whp;
    c->wl_Sp = wl_Sp;
    c->mg_nm = mg_nm;
    c->mg_hdr = mg_hdr;
    c->mg_Wfp = mg_Wfp;
    c->mg_Whp = mg_Whp;
    c->mg_Sp = mg_Sp;
    c->sw_r = sw_r;
    c->nm10s = nm10s;
    c->m10s_dst = m10s_dst;
    c->m10s_src = m10s_src;
    c->m10s_tail = m10s_tail;
    c->last_st = last_st;
    c->qm4 = qm4;
    c->xb = xb;
    c->out = out;
    return (void *)c;
}

void wlob5_ctx_set_reg(void *ctx_p, int mode, int reg, const float *sw_r, const float **m10s_src, const float *qm4) {
    SideCtx *c = (SideCtx *)ctx_p;
    c->mode = mode;
    c->reg = reg;
    c->sw_r = sw_r;
    c->m10s_src = m10s_src;
    c->qm4 = qm4;
}

static inline void wlob5_ctx_step_ptr(SideCtx *c, const float *x_in, int need_out) {
    if (c->mode == 2) {
        wlob5_qmix_step_ex(
            c->wl_nm, c->reg, c->um_var, c->dscale, c->FT_d, c->FT_pnl, c->FE_S,
            c->wl_hdr, c->wl_Wfp, c->wl_Whp, c->wl_Sp,
            c->mg_nm, c->mg_hdr, c->mg_Wfp, c->mg_Whp, c->mg_Sp,
            c->sw_r, c->nm10s, c->m10s_dst, c->m10s_src, c->m10s_tail,
            c->last_st, c->qm4, x_in, c->out, need_out
        );
    } else if (c->mode == 1) {
        wlob5_step_ex(
            c->wl_nm, c->reg, c->um_var, c->dscale, c->FT_d, c->FT_pnl, c->FE_S,
            c->wl_hdr, c->wl_Wfp, c->wl_Whp, c->wl_Sp, x_in, c->out, need_out, 0.0f
        );
    } else {
        apply_mg_sw(x_in, c->sw_r, c->nm10s, c->m10s_dst, c->m10s_src, c->m10s_tail, c->last_st);
        mg_step_ex(c->mg_nm, c->mg_hdr, c->mg_Wfp, c->mg_Whp, c->mg_Sp, x_in, c->out, need_out);
    }
}

void wlob5_ctx_step(void *ctx_p, int need_out) {
    SideCtx *c = (SideCtx *)ctx_p;
    wlob5_ctx_step_ptr(c, c->xb, need_out);
}

void wlob5_ctx_step_f64(void *ctx_p, const double *x64, int need_out) {
    SideCtx *c = (SideCtx *)ctx_p;
    float *xb = c->xb;
    int i = 0;
    for (; i + 4 <= NF; i += 4)
        _mm_storeu_ps(xb + i, _mm256_cvtpd_ps(_mm256_loadu_pd(x64 + i)));
    for (; i < NF; i++) xb[i] = (float)x64[i];
    wlob5_ctx_step_ptr(c, xb, need_out);
}

void wlob5_ctx_step_f32(void *ctx_p, const float *x32, int need_out) {
    wlob5_ctx_step_ptr((SideCtx *)ctx_p, x32, need_out);
}

void wlob5_ctx_batch(void *ctx_p, const float *X, int T, int last_need_out) {
    SideCtx *c = (SideCtx *)ctx_p;
    wlob5_side_batch_frames(
        c->mode, T, last_need_out,
        c->wl_nm, c->reg, c->um_var, c->dscale, c->FT_d, c->FT_pnl, c->FE_S,
        c->wl_hdr, c->wl_Wfp, c->wl_Whp, c->wl_Sp,
        c->mg_nm, c->mg_hdr, c->mg_Wfp, c->mg_Whp, c->mg_Sp,
        c->sw_r, c->nm10s, c->m10s_dst, c->m10s_src, c->m10s_tail,
        c->last_st, c->qm4, X, c->out, c->batch_frames
    );
}

void wlob5_ctx_free(void *ctx_p) {
    SideCtx *c = (SideCtx *)ctx_p;
    if (c) {
        free(c->batch_frames);
        free(c);
    }
}

static inline int dfin_bits(double v) {
    uint64_t b;
    memcpy(&b, &v, 8);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

int wlob5_decide_reg(
    const float *wbuf, int n,
    const double *mu, const double *sd, const double *cw, const double *cb,
    const double *rt_wq, const double *rt_VA
) {
    if (n <= 0) return 0;
    if (rt_wq != 0 && rt_VA != 0 && n >= 50) {
        static const int BLK_OFF[4] = {22, 33, 74, 85};
        double res[4] = {0.0, 0.0, 0.0, 0.0};
        for (int bb = 0; bb < 4; bb++) {
            int a = BLK_OFF[bb];
            const double *VA = rt_VA + bb * 121;
            for (int t = 0; t < n; t++) {
                const float *row = wbuf + (size_t)t * NF + a;
                double g[4][11];
                for (int c = 0; c < 11; c++) {
                    double P = ndtr99_fast(zfin(row[c]));
                    double jf = floor(P);
                    int j = (jf < 0.0) ? 0 : ((jf > 98.0) ? 98 : (int)jf);
                    double fr = P - (double)j;
                    for (int rr = 0; rr < 4; rr++) {
                        const double *q = rt_wq + rr * 100;
                        g[rr][c] = q[j] + fr * (q[j + 1] - q[j]);
                    }
                }
                for (int rr = 0; rr < 4; rr++) {
                    const double *gr = g[rr];
                    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                    double a8 = 0.0, a9 = 0.0, a10 = 0.0;
                    for (int c = 0; c < 11; c++) {
                        const double *vc = VA + c * 11;
                        double gcs = gr[c];
                        __m256d gc = _mm256_set1_pd(gcs);
                        a0 = _mm256_fmadd_pd(gc, _mm256_loadu_pd(vc), a0);
                        a1 = _mm256_fmadd_pd(gc, _mm256_loadu_pd(vc + 4), a1);
                        a8 += gcs * vc[8];
                        a9 += gcs * vc[9];
                        a10 += gcs * vc[10];
                    }
                    double v[8];
                    _mm256_storeu_pd(v, a0);
                    _mm256_storeu_pd(v + 4, a1);
                    double err = 0.0;
                    for (int s = 0; s < 8; s++) err += fabs(v[s] - rint(v[s]));
                    err += fabs(a8 - rint(a8)) + fabs(a9 - rint(a9)) + fabs(a10 - rint(a10));
                    res[rr] += err;
                }
            }
        }
        double denom = 44.0 * (double)n;
        int ok_res = 1;
        for (int rr = 0; rr < 4; rr++) {
            res[rr] /= denom;
            if (!dfin_bits(res[rr])) ok_res = 0;
        }
        if (ok_res) {
            int ord[4] = {0, 1, 2, 3};
            for (int i = 0; i < 4; i++) {
                for (int j = i + 1; j < 4; j++) {
                    if (res[ord[j]] < res[ord[i]]) {
                        int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
                    }
                }
            }
            double b0 = res[ord[0]], b1 = res[ord[1]];
            if (b0 < 0.10 && b1 >= 3.0 * b0) return ord[0];
        }
    }

    double s1[NF] = {0}, s2[NF] = {0}, sad[NF] = {0}, sch[NF] = {0}, prev[NF] = {0};
    for (int t = 0; t < n; t++) {
        const float *row = wbuf + (size_t)t * NF;
        if (t == 0) {
            for (int i = 0; i < NF; i++) {
                double v = zfin(row[i]);
                s1[i] += v;
                s2[i] += v * v;
                prev[i] = v;
            }
        } else {
            for (int i = 0; i < NF; i++) {
                double v = zfin(row[i]);
                s1[i] += v;
                s2[i] += v * v;
                double dd = fabs(v - prev[i]);
                sad[i] += dd;
                if (dd > 1e-6) sch[i] += 1.0;
                prev[i] = v;
            }
        }
    }
    double n_eff = (double)(n > 1 ? n : 1);
    double nd = (double)((n - 1) > 1 ? (n - 1) : 1);
    double f[4 * NF];
    for (int i = 0; i < NF; i++) {
        double m = s1[i] / n_eff;
        double v = s2[i] / n_eff - m * m;
        f[i] = m;
        f[NF + i] = sqrt(v > 0.0 ? v : 0.0);
        f[2 * NF + i] = sad[i] / nd;
        f[3 * NF + i] = sch[i] / nd;
    }
    double lg[4];
    int ok_lg = 1;
    for (int rr = 0; rr < 4; rr++) {
        const double *cwr = cw + rr * (4 * NF);
        double acc = cb[rr];
        for (int j = 0; j < 4 * NF; j++) acc += ((f[j] - mu[j]) / sd[j]) * cwr[j];
        lg[rr] = acc;
        if (!dfin_bits(acc)) ok_lg = 0;
    }
    if (!ok_lg) return 0;
    int best = 0;
    for (int rr = 1; rr < 4; rr++) if (lg[rr] > lg[best]) best = rr;
    return best;
}
