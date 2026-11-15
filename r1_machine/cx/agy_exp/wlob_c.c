/* wlob_c.c: Shared WorldLOBFrontend + CrossBookSpatialEncoder + (MinGRU | RGLRU) + ZHEAD-32 AVX2 C inference engine.
 * Computes the exact physical-price LOB frontend ONCE per row across all models in an engine,
 * then executes AVX2 int8 x int16 matrix-vector multiplies for Spatial + RNN layers and fp16 readout.
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NF 112
#define W_RING 64
#define N_OFF 19
#define N_TAU 5
#define N_STREAM 12
#define SIDE_DIM 150
#define PAIR0_DIM 91
#define PAIR1_DIM 53
#define GLOB_DIM 91

static inline float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
static inline float siluf(float v) { return v / (1.0f + expf(-v)); }
static inline float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678f)); }
static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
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

/* Per-matrix int8 weight cache (keyed by fp16 weight pointer + 8 fingerprint samples) */
typedef struct {
    const uint16_t *key;
    int rows, cols, cp;
    uint16_t smp[8];
    int8_t *w;
    float *rs;
} Q8;

static Q8 q8tab[512];
static int nq8 = 0;

static void q8samples(const uint16_t *W, long n, uint16_t *o) {
    for (int k = 0; k < 8; k++) o[k] = W[(n - 1) * k / 7];
}

void wlob_q8_reset(void) {
    for (int i = 0; i < nq8; i++) {
        free(q8tab[i].w);
        free(q8tab[i].rs);
    }
    nq8 = 0;
}

static Q8 *q8get(const uint16_t *W, int rows, int cols) {
    for (int i = 0; i < nq8; i++) {
        if (q8tab[i].key == W && q8tab[i].rows == rows && q8tab[i].cols == cols)
            return &q8tab[i];
    }
    if (nq8 >= 512) return 0;
    Q8 *q = &q8tab[nq8++];
    q->key = W;
    q->rows = rows;
    q->cols = cols;
    q->cp = (cols + 31) / 32 * 32;
    int R8 = (rows + 7) / 8 * 8;
    q->w = aligned_alloc(64, (size_t)R8 * q->cp);
    memset(q->w, 0, (size_t)R8 * q->cp);
    q->rs = calloc(R8, sizeof(float));
    for (int r = 0; r < rows; r++) {
        float m = 1e-12f;
        for (int c = 0; c < cols; c++) {
            float a = fabsf(_cvtsh_ss(W[(long)r * cols + c]));
            if (a > m) m = a;
        }
        float sc = m / 127.0f;
        q->rs[r] = sc;
        for (int c = 0; c < cols; c++) {
            int v = (int)lrintf(_cvtsh_ss(W[(long)r * cols + c]) / sc);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q->w[(long)r * q->cp + c] = (int8_t)v;
        }
    }
    return q;
}

static int16_t q16x[4096] __attribute__((aligned(64)));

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

    for (int r = 0; r < rows; r += 4) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        const int8_t *w = q->w + (long)r * cp;
        for (int k = 0; k < cp; k += 16) {
            __m256i xv = _mm256_load_si256((const __m256i *)(q16x + k));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + k))), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + cp + k))), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 2 * cp + k))), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 3 * cp + k))), xv));
        }
        __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
        __m128i t = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        int o[4];
        _mm256_zeroupper();
        _mm_storeu_si128((__m128i *)o, t);
        for (int k = 0; k < 4 && r + k < rows; k++) y[r + k] = (float)o[k] * q->rs[r + k] * sx + b[r + k];
    }
}

static void lnorm0(const float *z, float *o, int d) {
    float m = 0.0f, v = 0.0f;
    for (int i = 0; i < d; i++) m += z[i];
    m /= (float)d;
    for (int i = 0; i < d; i++) {
        float c = z[i] - m;
        v += c * c;
    }
    float r = 1.0f / sqrtf(v / (float)d + 1e-5f);
    for (int i = 0; i < d; i++) o[i] = (z[i] - m) * r;
}

static void lnorm_wb(const float *z, const float *nw, const float *nb, float *o, int d) {
    float m = 0.0f, v = 0.0f;
    for (int i = 0; i < d; i++) m += z[i];
    m /= (float)d;
    for (int i = 0; i < d; i++) {
        float c = z[i] - m;
        v += c * c;
    }
    float r = 1.0f / sqrtf(v / (float)d + 1e-5f);
    for (int i = 0; i < d; i++) o[i] = (z[i] - m) * r * nw[i] + nb[i];
}

/* Shared frontend tables passed from Python:
 * FT_d (double):
 *   pq[4*100] (400)
 *   pA0[121], pA1[121] (242)
 *   tG[4*100] (400), tQ[16] (16)
 *   dG[4*100] (400), dQ[16] (16)
 *   v_sl[4*99] (396), v_cum[4*99] (396), c0[4] (4)
 *   vA[4*121] (484)
 *   off[4*4*11] (176), med[4*4*11] (176), sc[4*4*11] (176), dsc[4*4*11] (176)
 *   rsgn[2*11] (22)
 * FT_i (int32):
 *   ridx[2*11] (22)
 *
 * Frontend state FE_S (double, 400 doubles = 3.2 KB):
 *   [0]      is_first (1.0 at reset, 0.0 after step 0)
 *   [1..112] prev_x_clean[112]
 *   [113..156] n0_prev[4*11]
 *   [157..196] db_prev[2*10], da_prev[2*10]
 *   [197..236] vb_prev[2*10], va_prev[2*10]
 *   [237..296] slow_h[60]
 *   [297..298] m0_prev, m1_prev
 *   [299..426] world_h[128]
 */
static const int OFFSETS[N_OFF] = {-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12};
static const float TAUS[N_TAU] = {4.0f, 16.0f, 64.0f, 256.0f, 1024.0f};
static const double GRID_D[8] = {1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0};
static const float Z32_GRID[32] = {
    -20.f, -14.f, -12.f, -10.f, -8.f, -6.f, -4.f, -2.f, 0.f,
    1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f,
    12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 28.f
};
static const float Z_UNITS[4] = {0.125f, 0.241f, 0.469f, 0.657f};

static inline double gk_eval(double z, const double *tab) {
    double pc = 49.5 * erfc(-z * 0.70710678118654752440);
    int j = (int)floor(pc);
    if (j < 0) j = 0;
    if (j > 98) j = 98;
    return tab[j] + (pc - (double)j) * (tab[j + 1] - tab[j]);
}

static void wlob_fe_compute(
    int reg, const float *dscale, const double *FT_d, const int32_t *ridx,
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
    const double *rsgn = vA_all + 484 + 704;

    int is_first = (FE_S[0] > 0.5);
    double *prev_x = FE_S + 1;
    double *n0_prev = FE_S + 113;
    double *db_prev = FE_S + 157;
    double *da_prev = FE_S + 177;
    double *vb_prev_st = FE_S + 197;
    double *va_prev_st = FE_S + 217;
    double *slow_h = FE_S + 237;
    double *m_prev = FE_S + 297;
    double *world_h = FE_S + 299;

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

    /* Decode all 4 volume blocks: fills base[224..399] (UnmixQ 401) AND exact ranked lots n_ranked[4][11] */
    static const int VLO[4] = {22, 33, 74, 85};
    double n_rk[4][11];
    float tail_flag[4];
    for (int bi = 0; bi < 4; bi++) {
        int lo = VLO[bi];
        int sd = bi & 1;
        const double *A = vA_all + bi * 121;
        const double *off = off_r + bi * 11;
        const double *med = med_r + bi * 11;
        const double *sc = sc_r + bi * 11;
        const double *dsc = dsc_r + bi * 11;
        double gq[11];
        int any_tail = 0;
        for (int c = 0; c < 11; c++) {
            double pc = 49.5 * erfc(-xd[lo + c] * 0.70710678118654752440);
            if (pc < 1.0 || pc > 98.0) any_tail = 1;
            int j = (int)floor(pc);
            if (j < 0) j = 0;
            if (j > 98) j = 98;
            gq[c] = v_cum[j] + (pc - (double)j) * v_sl[j];
        }
        tail_flag[bi] = any_tail ? 1.0f : 0.0f;

        double n0[11], n_abs[11], dd[11];
        double mx = 0.0, se = 0.0;
        for (int s = 0; s < 11; s++) {
            double acc0 = 0.0, acc_abs = 0.0;
            for (int c = 0; c < 11; c++) {
                double a_cs = A[c * 11 + s];
                acc0 += gq[c] * a_cs;
                acc_abs += (gq[c] + c0) * a_cs;
            }
            n0[s] = acc0;
            n_abs[s] = acc_abs;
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
            ob[33 + s] = oh * (float)dom;
        }
        for (int k = 0; k < 11; k++) {
            int idx_k = ridx[sd * 11 + k];
            n_rk[bi][k] = n_abs[idx_k] * rsgn[sd * 11 + k];
        }
    }

    /* Decode canonical books for ik = 0 (lo=0) and ik = 1 (lo=52) */
    float e_inst[2], ofi_1[2], ofi_w[2], mean_lvol[2], spr_inst[2], asym_inst[2], micro_inst[2], tr_signed[2];
    float lb_inst[2][10], la_inst[2][10], pgap_b[2][10], pgap_a[2][10], df_b[2][10], df_a[2][10], new_b[2][10], new_a[2][10];
    float thin_b[2][2], thin_a[2][2], eb_inst[2], ea_inst[2], fcum_b[2][8], fcum_a[2][8], limb_rk[2][10], p_imb[2][8], tr_feat[2][14];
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

        eb_inst[ik] = clampf((float)(asinh(n_rk[2 * ik][0]) * 0.5), -6.0f, 6.0f);
        ea_inst[ik] = clampf((float)(asinh(n_rk[2 * ik + 1][0]) * 0.5), -6.0f, 6.0f);

        double vb[10], va[10], vbp[10], vap[10];
        for (int k = 0; k < 10; k++) {
            vb[k] = n_rk[2 * ik][k + 1] > 0.0 ? n_rk[2 * ik][k + 1] : 0.0;
            va[k] = n_rk[2 * ik + 1][k + 1] > 0.0 ? n_rk[2 * ik + 1][k + 1] : 0.0;
            vbp[k] = is_first ? vb[k] : vb_prev_st[ik * 10 + k];
            vap[k] = is_first ? va[k] : va_prev_st[ik * 10 + k];
            vb_prev_st[ik * 10 + k] = vb[k];
            va_prev_st[ik * 10 + k] = va[k];
        }

        /* Exact 1-step World-Frame physical-price matching */
        double db_sh9 = db_p[9] + e, da_sh9 = da_p[9] - e;
        double sum_wb_dvb = 0.0, sum_wa_dva = 0.0, sum_w_v = 0.0, sum_vb = 0.0, sum_va = 0.0;
        double dvb0 = 0.0, dva0 = 0.0;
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

            float lb = (float)log2(vb[k] + 1.0);
            float la = (float)log2(va[k] + 1.0);
            lb_inst[ik][k] = lb;
            la_inst[ik][k] = la;
            sum_lb_la += lb + la;
            limb_rk[ik][k] = clampf(lb - la, -8.0f, 8.0f) * 0.25f;
        }
        ofi_1[ik] = (float)clampd(asinh((dvb0 - dva0) / (vb[0] + va[0] + 2.0)), -5.0, 5.0);
        ofi_w[ik] = (float)clampd(asinh((sum_wb_dvb - sum_wa_dva) / (sum_w_v + 4.0)), -5.0, 5.0);
        mean_lvol[ik] = 0.05f * sum_lb_la;
        thin_b[ik][0] = 1.0f / sqrtf((float)(vb[0] + 1.0));
        thin_b[ik][1] = 1.0f / sqrtf((float)(vb[1] + 1.0));
        thin_a[ik][0] = 1.0f / sqrtf((float)(va[0] + 1.0));
        thin_a[ik][1] = 1.0f / sqrtf((float)(va[1] + 1.0));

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

        /* Exact decoded trades */
        double gkd[4], gkt[4];
        for (int c = 0; c < 4; c++) {
            gkd[c] = gk_eval(xd[lo + 44 + c], dG);
            gkt[c] = gk_eval(xd[lo + 48 + c], tG);
        }
        double dv_raw[4];
        for (int j = 0; j < 4; j++) {
            double sd_ = 0.0, st_ = 0.0;
            for (int c = 0; c < 4; c++) {
                sd_ += gkd[c] * dQ[c * 4 + j];
                st_ += gkt[c] * tQ[c * 4 + j];
            }
            tr_feat[ik][j] = (float)(clampd(sd_, -24.0, 24.0) * 0.25);
            dv_raw[j] = st_;
            tr_feat[ik][4 + j] = (float)clampd(asinh(st_) * 0.5, -6.0, 6.0);
        }
        tr_signed[ik] = tr_feat[ik][4];
        tr_feat[ik][8] = (float)clampd(asinh(dv_raw[0] - dv_raw[2]) * 0.5, -6.0, 6.0);
        tr_feat[ik][9] = (float)clampd(asinh(dv_raw[0] / (vb[0] + 1.0)), -5.0, 5.0);
        tr_feat[ik][10] = (float)clampd(asinh(dv_raw[0] / (va[0] + 1.0)), -5.0, 5.0);
        tr_feat[ik][11] = (base[lo + 44] > -5.0f) ? 1.0f : 0.0f;
        tr_feat[ik][12] = (float)clampd(asinh(e), -4.0, 4.0);
        tr_feat[ik][13] = (float)(clampd(e, -12.0, 12.0) * 0.25);
    }

    /* Multi-horizon 60-channel scan */
    float raw_st[N_STREAM] = {
        e_inst[0] * 0.5f, e_inst[1] * 0.5f,
        fabsf(e_inst[0]) * 0.5f, fabsf(e_inst[1]) * 0.5f,
        ofi_w[0], ofi_w[1],
        tr_signed[0], tr_signed[1],
        mean_lvol[0], mean_lvol[1],
        limb_rk[0][0], log2f(spr_inst[0])
    };
    float slow_cur[N_TAU][N_STREAM];
    for (int ti = 0; ti < N_TAU; ti++) {
        float g = 1.0f / TAUS[ti], a = 1.0f - g;
        for (int s = 0; s < N_STREAM; s++) {
            float h_prev = is_first ? ((s >= 8) ? raw_st[s] : 0.0f) : (float)slow_h[ti * N_STREAM + s];
            float h_now = a * h_prev + g * raw_st[s];
            slow_h[ti * N_STREAM + s] = (double)h_now;
            slow_cur[ti][s] = h_now;
        }
    }
    float lbase[2] = {slow_cur[3][8], slow_cur[3][9]};

    /* Circular World-Frame Price-Tape Memory (W=64 half-ticks) for i0 */
    int m0 = ((int)m_prev[0] + (int)lrintf(e_inst[0])) & (W_RING - 1);
    int m1 = ((int)m_prev[1] + (int)lrintf(e_inst[1])) & (W_RING - 1);
    m_prev[0] = (double)m0;
    m_prev[1] = (double)m1;

    float vis_b[W_RING] = {0}, vis_a[W_RING] = {0}, val_b[W_RING] = {0}, val_a[W_RING] = {0};
    for (int k = 0; k < 10; k++) {
        int pb = (m0 - db_int[0][k]) & (W_RING - 1);
        int pa = (m0 + da_int[0][k]) & (W_RING - 1);
        vis_b[pb] += 1.0f;
        vis_a[pa] += 1.0f;
        val_b[pb] += clampf(lb_inst[0][k] * 0.125f, 0.0f, 3.0f);
        val_a[pa] += clampf(la_inst[0][k] * 0.125f, 0.0f, 3.0f);
    }
    for (int p = 0; p < W_RING; p++) {
        float vb_f = vis_b[p] > 1.0f ? 1.0f : vis_b[p];
        float va_f = vis_a[p] > 1.0f ? 1.0f : vis_a[p];
        world_h[p] = (double)((0.985f - 0.185f * vb_f) * (float)world_h[p] + 0.20f * val_b[p]);
        world_h[W_RING + p] = (double)((0.985f - 0.185f * va_f) * (float)world_h[W_RING + p] + 0.20f * val_a[p]);
    }
    float world_win[2 * N_OFF];
    for (int k = 0; k < N_OFF; k++) {
        int idx = (m0 + OFFSETS[k]) & (W_RING - 1);
        float wb = (float)world_h[idx], wa = (float)world_h[W_RING + idx];
        world_win[k] = wb - wa;
        world_win[N_OFF + k] = wb + wa;
    }

    /* Assemble side_feats[2] (150 dims per side) */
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
            const float *lv = (sd == 0) ? lb_inst[ik] : la_inst[ik];
            const float *th = (sd == 0) ? thin_b[ik] : thin_a[ik];
            const float *df = (sd == 0) ? df_b[ik] : df_a[ik];
            const float *nw = (sd == 0) ? new_b[ik] : new_a[ik];
            const float *fc = (sd == 0) ? fcum_b[ik] : fcum_a[ik];
            for (int k = 0; k < 10; k++) dst[p++] = pg[k];
            for (int k = 0; k < 10; k++) dst[p++] = lv[k] * 0.125f;
            for (int k = 0; k < 10; k++) dst[p++] = clampf((lv[k] - lbase[ik]) * 0.25f, -4.0f, 4.0f);
            dst[p++] = th[0];
            dst[p++] = th[1];
            dst[p++] = (sd == 0) ? eb_inst[ik] : ea_inst[ik];
            dst[p++] = tail_flag[2 * ik + sd];
            for (int k = 0; k < 10; k++) dst[p++] = df[k];
            for (int k = 0; k < 10; k++) dst[p++] = nw[k];
            for (int g = 0; g < 8; g++) dst[p++] = fc[g];
        }
    }

    /* Assemble pair0 (91) and pair1 (53) */
    {
        int p = 0;
        pair0[p++] = log2f(spr_inst[0]) - 1.0f;
        pair0[p++] = asym_inst[0] * 0.25f;
        for (int k = 0; k < 10; k++) pair0[p++] = limb_rk[0][k];
        for (int g = 0; g < 8; g++) pair0[p++] = p_imb[0][g];
        pair0[p++] = ofi_1[0];
        pair0[p++] = ofi_w[0];
        pair0[p++] = micro_inst[0];
        for (int j = 0; j < 14; j++) pair0[p++] = tr_feat[0][j];
        for (int j = 0; j < 2 * N_OFF; j++) pair0[p++] = world_win[j];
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
        for (int j = 0; j < 14; j++) pair1[p++] = tr_feat[1][j];
        for (int j = 0; j < 8; j++) pair1[p++] = base[96 + j];
        for (int j = 0; j < 8; j++) pair1[p++] = base[208 + j];
    }

    /* Assemble glob (91) */
    {
        int p = 0;
        for (int j = 0; j < 8; j++) glob[p++] = base[104 + j];
        for (int j = 0; j < 8; j++) glob[p++] = base[216 + j];
        for (int ti = 0; ti < N_TAU; ti++) {
            float ts = sqrtf(TAUS[ti]);
            glob[p++] = clampf(slow_cur[ti][0] * ts, -6.0f, 6.0f);
            glob[p++] = clampf(slow_cur[ti][1] * ts, -6.0f, 6.0f);
            glob[p++] = slow_cur[ti][2];
            glob[p++] = slow_cur[ti][3];
            for (int s = 4; s < 8; s++) glob[p++] = clampf(slow_cur[ti][s] * 0.5f * ts, -6.0f, 6.0f);
            for (int s = 8; s < 12; s++) glob[p++] = slow_cur[ti][s];
        }
        for (int ti = 0; ti < N_TAU; ti++) {
            float ts = sqrtf(TAUS[ti]);
            glob[p++] = clampf((slow_cur[ti][1] - slow_cur[ti][0]) * ts, -6.0f, 6.0f);
        }
        for (int ti = 0; ti < N_TAU; ti++) {
            float ts = 0.5f * sqrtf(TAUS[ti]);
            glob[p++] = clampf((slow_cur[ti][5] - slow_cur[ti][4]) * ts, -6.0f, 6.0f);
        }
        for (int ti = 0; ti < N_TAU; ti++) {
            float ts = 0.5f * sqrtf(TAUS[ti]);
            glob[p++] = clampf((slow_cur[ti][7] - slow_cur[ti][6]) * ts, -6.0f, 6.0f);
        }
    }

    *spr_i0_out = spr_inst[0];
    FE_S[0] = 0.0;
}

/* Per-model forward step (supports both cell_type 0 = MinGRU and cell_type 1 = RGLRU).
 * Header per model (8 ints): d, H, L, K, nb, hskip, cell_type, fp16_spatial
 * Wf layout (float32):
 *   model_weight_by_reg[4]
 *   i0_Sc[2 * 150], i1_Sc[2 * 150]
 *   b_bid[64], b_ask[64]
 *   b_book0_fused[288], b_book1_fused[288]     (LayerNorm fused into book0/book1 Linear!)
 *   b_cproj[d], b_cglu_fused[2*d]              (cross_norm fused into cross_glu Linear!)
 *   b_rinp[d]
 *   per layer l = 0..L-1:
 *     n1_w[d], n1_b[d]
 *     if K > 0: cw[d * K], cb[d]   (stored as [K][d] time-major for contiguous SIMD!)
 *     b_cell[(cell_type ? 4*H : 2*H)], b_out[d]
 *     b_mlp_fused[2*d]             (n2 fused into mlp Linear!)
 *   b_head_fused[2*nb]             (head_norm fused into head Linear!)
 *
 * Wh layout (fp16):
 *   W_bid[64, 150], W_ask[64, 150]
 *   W_book0_fused[288, 219], W_book1_fused[288, 181]
 *   W_cproj[d, 379], W_cglu_fused[2*d, d]
 *   W_rinp[d, d]
 *   per layer l = 0..L-1:
 *     W_cell[(cell_type ? 4*H : 2*H), d], W_out[d, H], W_mlp_fused[2*d, d]
 *   W_head_fused[2*nb, d + (hskip ? d : 0)]
 *
 * Model state S_m (float32):
 *   h[L * H]
 *   conv_cache[L * (K > 1 ? (K - 1) * d : 0)]
 */
void wlob_step(
    int nm, int reg, const float *dscale, const double *FT_d, const int32_t *ridx,
    double *FE_S, const int *hdr, const float **Wfp, const uint16_t **Whp, float **Sp,
    const float *x_raw, float *out
) {
    float sb[2][SIDE_DIM], sa[2][SIDE_DIM], pair0[PAIR0_DIM], pair1[PAIR1_DIM], glob[GLOB_DIM], spr_i0 = 1.0f;
    wlob_fe_compute(reg, dscale, FT_d, ridx, FE_S, x_raw, sb, sa, pair0, pair1, glob, &spr_i0);

    float acc0 = 0.0f, acc1 = 0.0f;
    float s_sc[SIDE_DIM], eb0[64], ea0[64], eb1[64], ea1[64];
    float bk0_in[128 + PAIR0_DIM], bk1_in[128 + PAIR1_DIM], bk_norm[256], bk_buf[288];
    float cr_in[288 + GLOB_DIM], f_sp[384], z[384], nz[384], u_conv[384], cell_buf[2048], h_tmp[512], head_in[768], head_nm[768], lg[128];

    for (int m = 0; m < nm; m++) {
        int d = hdr[8 * m + 0], H = hdr[8 * m + 1], L = hdr[8 * m + 2], K = hdr[8 * m + 3];
        int nb = hdr[8 * m + 4], hskip = hdr[8 * m + 5], ctype = hdr[8 * m + 6], fp16_sp = hdr[8 * m + 7];
        const float *F = Wfp[m];
        const uint16_t *W = Whp[m];
        float *S = Sp[m];

        float mw = F[reg];
        F += 4;
        const float *i0_Sc = F; F += 2 * SIDE_DIM;
        const float *i1_Sc = F; F += 2 * SIDE_DIM;
        const float *b_bid = F; F += 64;
        const float *b_ask = F; F += 64;
        const float *b_bk0 = F; F += 288;
        const float *b_bk1 = F; F += 288;
        const float *b_cproj = F; F += d;
        const float *b_cglu = F; F += 2 * d;
        const float *b_rinp = F; F += d;

        /* 1. Untied Bid/Ask encoders (64 rows -> int8 q8 unless fp16_sp!) */
        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sb[0][i] * i0_Sc[i];
        matvec_q8(W, b_bid, s_sc, eb0, 64, SIDE_DIM, fp16_sp);
        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sb[1][i] * i1_Sc[i];
        matvec_q8(W, b_bid, s_sc, eb1, 64, SIDE_DIM, fp16_sp);
        W += 64 * SIDE_DIM;

        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sa[0][i] * i0_Sc[SIDE_DIM + i];
        matvec_q8(W, b_ask, s_sc, ea0, 64, SIDE_DIM, fp16_sp);
        for (int i = 0; i < SIDE_DIM; i++) s_sc[i] = sa[1][i] * i1_Sc[SIDE_DIM + i];
        matvec_q8(W, b_ask, s_sc, ea1, 64, SIDE_DIM, fp16_sp);
        W += 64 * SIDE_DIM;

        for (int i = 0; i < 64; i++) {
            bk0_in[i] = gelu(eb0[i]);
            bk0_in[64 + i] = gelu(ea0[i]);
            bk1_in[i] = gelu(eb1[i]);
            bk1_in[64 + i] = gelu(ea1[i]);
        }
        memcpy(bk0_in + 128, pair0, PAIR0_DIM * sizeof(float));
        memcpy(bk1_in + 128, pair1, PAIR1_DIM * sizeof(float));

        /* 2. Paired Book GLU blocks (128+91=219 and 128+53=181) */
        lnorm0(bk0_in, bk_norm, 128 + PAIR0_DIM);
        matvec_q8(W, b_bk0, bk_norm, bk_buf, 288, 128 + PAIR0_DIM, fp16_sp);
        W += 288 * (128 + PAIR0_DIM);
        for (int i = 0; i < 144; i++) cr_in[i] = bk_buf[i] * sigm(bk_buf[144 + i]);

        lnorm0(bk1_in, bk_norm, 128 + PAIR1_DIM);
        matvec_q8(W, b_bk1, bk_norm, bk_buf, 288, 128 + PAIR1_DIM, fp16_sp);
        W += 288 * (128 + PAIR1_DIM);
        for (int i = 0; i < 144; i++) cr_in[144 + i] = bk_buf[i] * sigm(bk_buf[144 + i]);

        memcpy(cr_in + 288, glob, GLOB_DIM * sizeof(float));

        /* 3. Cross-Book & Clock Block */
        matvec_q8(W, b_cproj, cr_in, f_sp, d, 288 + GLOB_DIM, fp16_sp);
        W += d * (288 + GLOB_DIM);
        lnorm0(f_sp, nz, d);
        matvec_q8(W, b_cglu, nz, cell_buf, 2 * d, d, fp16_sp);
        W += 2 * d * d;
        for (int i = 0; i < d; i++) f_sp[i] += cell_buf[i] * sigm(cell_buf[d + i]);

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
                for (int i = 0; i < d; i++) {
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
            matvec_q8(W, b_cell, u_ptr, cell_buf, crows, d, 0);
            W += crows * d;

            if (ctype == 0) {
                for (int j = 0; j < H; j++) {
                    float hx = cell_buf[H + j];
                    float g = hx >= 0.0f ? hx + 0.5f : sigm(hx);
                    hl[j] += sigm(cell_buf[j]) * (g - hl[j]);
                    h_tmp[j] = hl[j];
                }
            } else {
                for (int j = 0; j < H; j++) {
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
            matvec_q8(W, b_mlp, nz, cell_buf, 2 * d, d, 0);
            W += 2 * d * d;
            for (int i = 0; i < d; i++) z[i] += cell_buf[i] * sigm(cell_buf[d + i]);
        }

        /* 5. ZHEAD-32 Spread-Equivariant Softmax Readout (exact fp16 head) */
        const float *b_head = F;
        int hin_d = d + (hskip ? d : 0);
        memcpy(head_in, z, (size_t)d * sizeof(float));
        if (hskip) memcpy(head_in + d, f_sp, (size_t)d * sizeof(float));
        lnorm0(head_in, head_nm, hin_d);
        matvec16(W, b_head, head_nm, lg, 2 * nb, hin_d);

        float u_r = Z_UNITS[reg];
        for (int t = 0; t < 2; t++) {
            const float *lt = lg + t * nb;
            float mx = -1e30f;
            for (int c = 0; c < nb; c++) if (lt[c] > mx) mx = lt[c];
            float s1 = 0.0f, s0 = 0.0f, se = 0.0f;
            for (int c = 0; c < nb; c++) {
                float e = expf(lt[c] - mx);
                float yk = clampf(u_r * (Z32_GRID[c] - spr_i0), -2.0f, 2.0f);
                float ayk = fabsf(yk);
                se += e;
                s1 += e * (ayk * yk);
                s0 += e * ayk;
            }
            float p = (s1 / se) / (s0 / se + 1e-4f);
            if (t == 0) acc0 += mw * p;
            else acc1 += mw * p;
        }
    }
    out[0] = guard(acc0);
    out[1] = guard(acc1);
}
