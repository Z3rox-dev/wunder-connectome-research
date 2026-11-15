/* mgu16x: mgu16h + optional slow context (SX taus) + SK=2/SK=3 multi-scale memory, with 4-row unrolled AVX2/F16C matvec and 8-wide AVX2 exp/erf/gelu/sigm. */
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <immintrin.h>

#define NF 112

static inline float expf_fast(float x) {
    if (x > 88.3762626647949f) x = 88.3762626647949f;
    if (x < -87.336544750402f) x = -87.336544750402f;
    float fx = nearbyintf(x * 1.44269504088896341f);
    x -= fx * 0.693359375f;
    x -= fx * -2.12194440e-4f;
    float z = x * x;
    float y = 1.9875691500E-4f;
    y = y * x + 1.3981999507E-3f;
    y = y * x + 8.3334519073E-3f;
    y = y * x + 4.1665795894E-2f;
    y = y * x + 1.6666665459E-1f;
    y = y * x + 5.0000001201E-1f;
    y = y * z + x + 1.0f;
    uint32_t emm0 = (uint32_t)((int)fx + 0x7f) << 23;
    float pow2n; memcpy(&pow2n, &emm0, 4);
    return y * pow2n;
}

static inline float sigm(float v) { return 1.0f / (1.0f + expf_fast(-v)); }
static inline float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678f)); }

static inline __m256 exp256_ps(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.336544750402f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline __m256 sigm256_ps(__m256 x) {
    __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

static inline __m256 gelu256_ps(__m256 v) {
    __m256 z = _mm256_mul_ps(v, _mm256_set1_ps(0.70710678f));
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 a = _mm256_andnot_ps(sign_mask, z);
    __m256 sign = _mm256_and_ps(sign_mask, z);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), a, one));
    __m256 p = _mm256_set1_ps(1.061405429f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);
    __m256 ez = exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(a, a)));
    __m256 erf_a = _mm256_fnmadd_ps(p, ez, one);
    __m256 erf_z = _mm256_xor_ps(erf_a, sign);
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), v), _mm256_add_ps(one, erf_z));
}

static inline void gelu_vec(float *p, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(p + i, gelu256_ps(_mm256_loadu_ps(p + i)));
    for (; i < n; i++) p[i] = gelu(p[i]);
}

static void matvec(const _Float16 *W, const float *b, const float *x, float *y, int rows, int cols) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const _Float16 *w0 = W + (long)r * cols, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
        __m256 s0a = _mm256_setzero_ps(), s0b = s0a, s1a = s0a, s1b = s0a, s2a = s0a, s2b = s0a, s3a = s0a, s3b = s0a;
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            __m256 x0 = _mm256_loadu_ps(x + c), x1 = _mm256_loadu_ps(x + c + 8);
            s0a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c))), x0, s0a);
            s0b = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c + 8))), x1, s0b);
            s1a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c))), x0, s1a);
            s1b = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c + 8))), x1, s1b);
            s2a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c))), x0, s2a);
            s2b = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c + 8))), x1, s2b);
            s3a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c))), x0, s3a);
            s3b = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c + 8))), x1, s3b);
        }
        for (; c + 8 <= cols; c += 8) {
            __m256 x0 = _mm256_loadu_ps(x + c);
            s0a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c))), x0, s0a);
            s1a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c))), x0, s1a);
            s2a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c))), x0, s2a);
            s3a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c))), x0, s3a);
        }
        __m256 s0 = _mm256_add_ps(s0a, s0b), s1 = _mm256_add_ps(s1a, s1b), s2 = _mm256_add_ps(s2a, s2b), s3 = _mm256_add_ps(s3a, s3b);
        __m256 h01 = _mm256_hadd_ps(s0, s1), h23 = _mm256_hadd_ps(s2, s3);
        __m256 h0123 = _mm256_hadd_ps(h01, h23);
        __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1));
        _mm_storeu_ps(y + r, _mm_add_ps(sum4, _mm_loadu_ps(b + r)));
        for (; c < cols; c++) {
            float xc = x[c];
            y[r] += (float)w0[c] * xc; y[r + 1] += (float)w1[c] * xc; y[r + 2] += (float)w2[c] * xc; y[r + 3] += (float)w3[c] * xc;
        }
    }
    for (; r < rows; r++) {
        const _Float16 *w = W + (long)r * cols; __m256 s0 = _mm256_setzero_ps(), s1 = s0; int c = 0;
        for (; c + 16 <= cols; c += 16) {
            s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 8))), _mm256_loadu_ps(x + c + 8), s1);
        }
        for (; c + 8 <= cols; c += 8) s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), s0);
        __m256 s = _mm256_add_ps(s0, s1); __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        q = _mm_hadd_ps(q, q); q = _mm_hadd_ps(q, q); float t = _mm_cvtss_f32(q);
        for (; c < cols; c++) t += (float)w[c] * x[c];
        y[r] = t + b[r];
    }
}

static void lnorm(const float *z, float *o, int d) {
    __m256 vm = _mm256_setzero_ps(); int i = 0;
    for (; i + 8 <= d; i += 8) vm = _mm256_add_ps(vm, _mm256_loadu_ps(z + i));
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
    q = _mm_hadd_ps(q, q); q = _mm_hadd_ps(q, q); float m = _mm_cvtss_f32(q);
    for (; i < d; i++) m += z[i];
    m /= d;
    __m256 vmean = _mm256_set1_ps(m), vv = _mm256_setzero_ps();
    for (i = 0; i + 8 <= d; i += 8) { __m256 c = _mm256_sub_ps(_mm256_loadu_ps(z + i), vmean); vv = _mm256_fmadd_ps(c, c, vv); }
    q = _mm_add_ps(_mm256_castps256_ps128(vv), _mm256_extractf128_ps(vv, 1));
    q = _mm_hadd_ps(q, q); q = _mm_hadd_ps(q, q); float v = _mm_cvtss_f32(q);
    for (; i < d; i++) { float c = z[i] - m; v += c * c; }
    float r = 1.0f / sqrtf(v / d + 1e-5f);
    __m256 vr = _mm256_set1_ps(r);
    for (i = 0; i + 8 <= d; i += 8) _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(z + i), vmean), vr));
    for (; i < d; i++) o[i] = (z[i] - m) * r;
}


#pragma GCC push_options
#pragma GCC optimize ("no-fast-math")
static const float *unmix(const float *F, const float *x, const float *prev, int first, float *sprev, float *o) {
    for (int bk = 0; bk < 4; bk++) {
        int lo=(int)F[0], K=(int)F[1]; double a=F[2], b=F[3]; F+=4;
        const float *cum=F, *sl=F+11*(K+1), *W=sl+11*K, *mu=W+121, *sd=mu+11, *dsd=sd+11; F=dsd+11;
        double gx[11], dg[11]; float s[11], ds[11], mx=0.f, se=0.f; int am=0;
        for (int c=0; c<11; c++) {
            double v[2];
            for (int k=0; k<2; k++) {
                double xx=(k==0 || first) ? x[lo+c] : prev[lo+c];
                double u=(xx-a)/(b-a)*K;
                if(u<0.)u=0.; if(u>K-1e-4)u=K-1e-4;
                int j=(int)u; double fr=u-j;
                v[k]=cum[c*(K+1)+j] + fr*(double)sl[c*K+j]*(b-a)/K;
            }
            gx[c]=v[0]; dg[c]=v[0]-v[1];
        }
        for(int r=0;r<11;r++) {
            double sv=0., dv=0.;
            for(int c=0;c<11;c++){sv+=(double)W[r*11+c]*gx[c]; dv+=(double)W[r*11+c]*dg[c];}
            s[r]=(float)sv; ds[r]=(float)dv;
            float e=fabsf(ds[r]); se+=e*e; if(e>mx){mx=e;am=r;}
        }
        float dom=mx*mx/(se+1e-12f), *ob=o+44*bk;
        for(int r=0;r<11;r++) {
            float v=(s[r]-mu[r])/sd[r]; ob[r]=v>5.f?5.f:(v < -5.f ? -5.f:v);
            float d=ds[r]/dsd[r]; ob[11+r]=d>5.f?5.f:(d < -5.f ? -5.f:d);
            float oh=(r==am && mx>1e-4f)?(ds[r]>0.f?1.f:(ds[r]<0.f?-1.f:0.f)):0.f;
            ob[22+r]=oh; ob[33+r]=oh*dom;
        }
    }
    return F;
}
#pragma GCC pop_options
void um_features(const float *F, const float *x, const float *prev, float *out) {
    unmix(F,x,prev,0,0,out);
}

static inline float guard(float p) { uint32_t b; memcpy(&b, &p, 4); if ((b & 0x7f800000u) == 0x7f800000u) return 0.f; return p > 2.f ? 2.f : (p < -2.f ? -2.f : p); }

void mg_step(int nm, const int *hdr, const float **Wfp, const _Float16 **Whp, float **Sp, const float *x, float *out) {
    float acc0 = 0.f, acc1 = 0.f;
    const float *in0 = 0, *sxf0 = 0;
    static const int PX[4] = {0, 11, 52, 63}, VO[4] = {22, 33, 74, 85};
    for (int m = 0; m < nm; m++) {
        int d = hdr[10 * m], H = hdr[10 * m + 1], L = hdr[10 * m + 2], nb = hdr[10 * m + 3], U = hdr[10 * m + 4], E = hdr[10 * m + 5], SK = hdr[10 * m + 6], SS = hdr[10 * m + 7], HI = hdr[10 * m + 8], SX = hdr[10 * m + 9];
        int NI = 2 * NF + (U ? 176 : 0); int NIr = E ? 2 * E + 16 : (HI ? 2 * HI + 16 + (SX ? 16 : 0) : (SS ? 4 * SS + 48 : NI));
        int encsz = 2 * E + 16; if (4 * SS + 48 > encsz) encsz = 4 * SS + 48; if (6 * SS + 16 + 2 * HI + 32 > encsz) encsz = 6 * SS + 16 + 2 * HI + 32;
        const float *F = Wfp[m]; const _Float16 *W = Whp[m]; float *S = Sp[m]; float *prev = S, *first = S + NF, *sprev = S + NF + 1, *h = sprev + 44, *sxs = h + L * H, *ms = sxs + 2 * SX * NF, *sc = ms + 7 * d;
        float *in = sc, *z = in + 2 * NF + 176, *nz = z + d, *a = nz + d, *lg = a + 2 * (d > H ? d : H), *enc = lg + 2 * nb, *hin = enc + encsz, *sxf = hin + 8 * d + 400;
        int is_first = first[0] > 0.5f;
        const float *ds = F; F += NF; const float *sxa = F; F += SX;
        if (m == 0) {
            if (U) F = unmix(F, x, prev, is_first, sprev, in + 2 * NF);
            for (int i = 0; i < NF; i++) {
                in[i] = x[i]; float dr = is_first ? 0.f : (x[i] - prev[i]); float df = dr * ds[i]; in[NF + i] = df > 5.f ? 5.f : (df < -5.f ? -5.f : df); prev[i] = x[i];
                for (int j = 0; j < SX; j++) {
                    float *ex = sxs + 2 * NF * j, *ea = ex + NF; float aj = sxa[j];
                    if (is_first) { ex[i] = x[i]; ea[i] = 0.f; }
                    ex[i] += aj * (x[i] - ex[i]); ea[i] += aj * (fabsf(dr) - ea[i]);
                    sxf[2 * NF * j + i] = x[i] - ex[i]; sxf[2 * NF * j + NF + i] = ea[i];
                }
            }
            in0 = in; if (SX) sxf0 = sxf;
        } else {
            if (U) for (int bk = 0; bk < 4; bk++) { int K = (int)F[1]; F += 4 + 11 * (2 * K + 1) + 154; }
            in = (float *)in0;
            if (SX) {
                if (!sxf0) {
                    for (int i = 0; i < NF; i++) {
                        float dr = is_first ? 0.f : (x[i] - prev[i]); prev[i] = x[i];
                        for (int j = 0; j < SX; j++) {
                            float *ex = sxs + 2 * NF * j, *ea = ex + NF; float aj = sxa[j];
                            if (is_first) { ex[i] = x[i]; ea[i] = 0.f; }
                            ex[i] += aj * (x[i] - ex[i]); ea[i] += aj * (fabsf(dr) - ea[i]);
                            sxf[2 * NF * j + i] = x[i] - ex[i]; sxf[2 * NF * j + NF + i] = ea[i];
                        }
                    }
                    sxf0 = sxf;
                } else sxf = (float *)sxf0;
            }
        }
        first[0] = 0.f;
        const float *rin = in;
        if (E) {
            float g[192]; const float *be = F; F += E;
            for (int s = 0; s < 2; s++) {
                int o = 52 * s; for (int i = 0; i < 52; i++) { g[i] = in[o + i]; g[52 + i] = in[NF + o + i]; }
                for (int i = 0; i < 88; i++) g[104 + i] = in[2 * NF + 88 * s + i];
                matvec(W, be, g, enc + s * E, E, 192); gelu_vec(enc + s * E, E);
            }
            for (int i = 0; i < 8; i++) { enc[2 * E + i] = in[104 + i]; enc[2 * E + 8 + i] = in[NF + 104 + i]; }
            W += E * 192; rin = enc;
        } else if (SS) {
            const float *ssc = F, *ssb = F + 176, *be = F + 352, *rest = F + 352 + SS; F += 352 + SS + 48; float g[88];
            for (int k = 0; k < 4; k++) {
                int px = PX[k], vo = VO[k], sd = (k & 1) * 88;
                for (int i = 0; i < 11; i++) { g[i] = in[px + i]; g[11 + i] = in[NF + px + i]; g[22 + i] = in[vo + i]; g[33 + i] = in[NF + vo + i]; }
                for (int i = 0; i < 44; i++) g[44 + i] = in[2 * NF + 44 * k + i];
                for (int j = 0; j < 88; j++) g[j] = g[j] * ssc[sd + j] + ssb[sd + j];
                matvec(W, be, g, enc + k * SS, SS, 88); gelu_vec(enc + k * SS, SS);
            }
            W += SS * 88;
            if (HI) {
                const float *bh = F; F += HI; float *u = enc + 4 * SS, *o = u + 2 * SS + 16;
                for (int s2 = 0; s2 < 2; s2++) {
                    for (int i = 0; i < 2 * SS; i++) u[i] = enc[2 * SS * s2 + i];
                    int tb = s2 ? 96 : 44; for (int i = 0; i < 8; i++) { u[2 * SS + i] = in[tb + i]; u[2 * SS + 8 + i] = in[NF + tb + i]; }
                    matvec(W, bh, u, o + s2 * HI, HI, 2 * SS + 16); gelu_vec(o + s2 * HI, HI);
                }
                for (int i = 0; i < 8; i++) { o[2 * HI + i] = in[104 + i]; o[2 * HI + 8 + i] = in[NF + 104 + i]; }
                W += HI * (2 * SS + 16); rin = o;
                if (SX) {
                    const float *bsx = F; F += 16; matvec(W, bsx, sxf, o + 2 * HI + 16, 16, 2 * SX * NF); W += 16 * 2 * SX * NF;
                    gelu_vec(o + 2 * HI + 16, 16);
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
            int j = 0;
            for (; j + 8 <= H; j += 8) {
                __m256 aj = _mm256_loadu_ps(a + j);
                __m256 hx = _mm256_loadu_ps(a + H + j);
                __m256 hlj = _mm256_loadu_ps(hl + j);
                __m256 g_pos = _mm256_add_ps(hx, _mm256_set1_ps(0.5f));
                __m256 g_neg = sigm256_ps(hx);
                __m256 mask = _mm256_cmp_ps(hx, _mm256_setzero_ps(), _CMP_GE_OQ);
                __m256 g = _mm256_blendv_ps(g_neg, g_pos, mask);
                __m256 gate = sigm256_ps(aj);
                _mm256_storeu_ps(hl + j, _mm256_fmadd_ps(gate, _mm256_sub_ps(g, hlj), hlj));
            }
            for (; j < H; j++) { float hx = a[H + j]; float g = hx >= 0.f ? hx + 0.5f : sigm(hx); hl[j] += sigm(a[j]) * (g - hl[j]); }
            matvec(W, F, hl, a, d, H); W += d * H; F += d; for (int i = 0; i < d; i++) z[i] += a[i];
            lnorm(z, nz, d); matvec(W, F, nz, a, 2 * d, d); W += 2 * d * d; F += 2 * d;
            int i = 0;
            for (; i + 8 <= d; i += 8) {
                __m256 zi = _mm256_loadu_ps(z + i);
                __m256 ai = _mm256_loadu_ps(a + i);
                __m256 sg = sigm256_ps(_mm256_loadu_ps(a + d + i));
                _mm256_storeu_ps(z + i, _mm256_fmadd_ps(ai, sg, zi));
            }
            for (; i < d; i++) z[i] += a[i] * sigm(a[d + i]);
        }
        if (SK == 3) {
            float *s8 = ms, *s64 = ms + d, *s256 = ms + 2 * d, *zp = ms + 3 * d, *s4 = ms + 4 * d, *s1024 = ms + 5 * d, *zqc = ms + 6 * d;
            int is_qc = is_first || (x[110] < -5.0f);
            for (int i = 0; i < d; i++) {
                float zi = z[i];
                float d1 = is_first ? 0.f : (zi - zp[i]);
                zp[i] = zi;
                if (is_first) { s8[i] = zi; s64[i] = zi; s256[i] = zi; s4[i] = zi; s1024[i] = zi; }
                else {
                    s8[i] += 0.125f * (zi - s8[i]);
                    s64[i] += 0.015625f * (zi - s64[i]);
                    s256[i] += 0.00390625f * (zi - s256[i]);
                    s4[i] += 0.25f * (zi - s4[i]);
                    s1024[i] += 0.0009765625f * (zi - s1024[i]);
                }
                if (is_qc) zqc[i] = zi;
                hin[i] = zi;
                hin[d + i] = zi - s8[i];
                hin[2 * d + i] = s64[i] - zi;
                hin[3 * d + i] = s256[i] - zi;
                hin[4 * d + i] = d1;
                hin[5 * d + i] = zi - s4[i];
                hin[6 * d + i] = s1024[i] - zi;
                hin[7 * d + i] = zi - zqc[i];
            }
            for (int i = 0; i < NIr; i++) hin[8 * d + i] = rin[i];
            matvec(W, F, hin, lg, 2 * nb, 8 * d + NIr);
        } else if (SK == 2) {
            float *s8 = ms, *s64 = ms + d, *s256 = ms + 2 * d;
            for (int i = 0; i < d; i++) {
                float zi = z[i];
                if (is_first) { s8[i] = zi; s64[i] = zi; s256[i] = zi; }
                else {
                    s8[i] += 0.125f * (zi - s8[i]);
                    s64[i] += 0.015625f * (zi - s64[i]);
                    s256[i] += 0.00390625f * (zi - s256[i]);
                }
                hin[i] = zi;
                hin[d + i] = zi - s8[i];
                hin[2 * d + i] = s64[i] - zi;
                hin[3 * d + i] = s256[i] - zi;
            }
            for (int i = 0; i < NIr; i++) hin[4 * d + i] = rin[i];
            matvec(W, F, hin, lg, 2 * nb, 4 * d + NIr);
        } else if (SK) { for (int i = 0; i < d; i++) hin[i] = z[i]; for (int i = 0; i < NIr; i++) hin[d + i] = rin[i]; matvec(W, F, hin, lg, 2 * nb, d + NIr); }
        else matvec(W, F, z, lg, 2 * nb, d);
        F += 2 * nb;
        const float *m1 = F, *m0 = F + 2 * nb;
        for (int t = 0; t < 2; t++) {
            float p;
            if (nb == 40) {
                const float *lt = lg + t * 40, *m1t = m1 + t * 40, *m0t = m0 + t * 40;
                float mx1 = -1e30f; for (int c = 0; c < 15; c++) if (lt[c] > mx1) mx1 = lt[c];
                float se1 = 0.f, s11 = 0.f, s01 = 0.f;
                for (int c = 0; c < 15; c++) { float e = expf_fast(lt[c] - mx1); se1 += e; s11 += e * m1t[c]; s01 += e * m0t[c]; }
                float mx2 = -1e30f; for (int c = 15; c < 40; c++) if (lt[c] > mx2) mx2 = lt[c];
                float se2 = 0.f, s12 = 0.f, s02 = 0.f;
                for (int c = 15; c < 40; c++) { float e = expf_fast(lt[c] - mx2); se2 += e; s12 += e * m1t[c]; s02 += e * m0t[c]; }
                p = (s11 / se1) / (s01 / se1 + 1e-4f) + (s12 / se2) / (s02 / se2 + 1e-4f);
            } else {
                float mx = -1e30f; for (int c = 0; c < nb; c++) if (lg[t * nb + c] > mx) mx = lg[t * nb + c];
                float se = 0.f, s1 = 0.f, s0 = 0.f;
                for (int c = 0; c < nb; c++) { float e = expf_fast(lg[t * nb + c] - mx); se += e; s1 += e * m1[t * nb + c]; s0 += e * m0[t * nb + c]; }
                p = (s1 / se) / (s0 / se + 1e-4f);
            }
            if (t == 0) acc0 += p; else acc1 += p;
        }
    }
    out[0] = guard(acc0 / nm); out[1] = guard(acc1 / nm);
}
