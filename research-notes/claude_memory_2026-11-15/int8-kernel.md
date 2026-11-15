---
name: int8-kernel
description: Hybrid int8 C kernel (2026-11-06) cuts package time ~27% at equal score; RT80/RT81 packages; final re-score is a re-run so timing margin matters
metadata:
  type: project
---
2026-11-06: hybrid kernel = RT70a mgu16x.c with matvec replaced by int8 weights (per-row scale) x int16 activations (_mm256_madd_epi16, 15-bit), head (rows 2*nb) and small encoder matrices kept fp16; int8 cache keyed by pointer + 8 sampled values, `mg_q8_reset()` called after self-test. Source: scratchpad rt8x/mgu16x_q8.c, builder rt8x/build_rt8x.py. Official 40-seq check: same score (.765228 vs .765245), 52 -> 38 us/row. u8x7-bit (vpmaddubsw) variant is 2x faster but too noisy (corr .999); int8 head is the sensitive part.

Packages in /workspace: RT80 (= RT70a weights), RT81 3A+4B (53 us = RT70a time), RT81a 3A+3B (46), RT81b 2A+4B (43). Extra seeds PARF2OTK15E_s300 / QBRF2OTK25_s300.

**Why:** rules.md says chosen solutions are RE-RUN on the Final Dataset; site time varies ±25% (RT78 timed out at 62 min with 53 us local). Seed noise on site ~±.0005 (RT58 vs RT58b).
**How to apply:** recommend RT80-class kernels for final selection; keep packages ≤ ~46 us/row (interleaved per-regime timing weighted by valid regime fractions, scratchpad prof/tim.py). Related: [[period-decay-judge]], [[libro-nero]].
