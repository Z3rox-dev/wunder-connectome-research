#include <omp.h>
void compute_ms_c(const float *o, float *out, int B, int T, int D) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; b++) {
        const float *ob = o + (long)b * T * D;
        float *eb = out + (long)b * T * 3 * D;
        float s8[256], s64[256], s256[256];
        for (int i = 0; i < D; i++) {
            float v = ob[i];
            s8[i] = v; s64[i] = v; s256[i] = v;
            eb[i] = 0.f; eb[D + i] = 0.f; eb[2 * D + i] = 0.f;
        }
        for (int t = 1; t < T; t++) {
            const float *ot = ob + (long)t * D;
            float *et = eb + (long)t * 3 * D;
            for (int i = 0; i < D; i++) {
                float v = ot[i];
                s8[i] += 0.125f * (v - s8[i]);
                s64[i] += 0.015625f * (v - s64[i]);
                s256[i] += 0.00390625f * (v - s256[i]);
                et[i] = v - s8[i];
                et[D + i] = s64[i] - v;
                et[2 * D + i] = s256[i] - v;
            }
        }
    }
}

