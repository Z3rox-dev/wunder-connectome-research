---
name: wl5-kernel-vnni-selftest
description: "11-13 WorldLOB5 C kernel crashed its self-test on AVX-512 VNNI CPUs; fix, safe package RT102sk, rule to run every package on the Zen-4 box before upload"
metadata:
  node_type: memory
  type: project
  originSessionId: 2ce6de62-abc9-4ab8-8884-4169b7eae2ad
  modified: 2026-11-13T06:00:23.991Z
---

**Found 2026-11-13 06:00 UTC (Fable session).** agy's WorldLOB5 kernel `agy_exp/wlob5_c.c` (lines 468-493) re-quantised u8 activations to 8 bits only when the CPU has AVX-512 VNNI, so predictions differed from the AVX2 path. The self-test reference inside `weights.npz` is made on the build machine (main, s2, r1 are all Zen 3, no AVX-512), so on a VNNI CPU `solution.py` raised `RuntimeError: C kernel self-test failed`. agy's `verify_w5_sub.py` could not see it. Measured with agy's `submission_RT102s_wlob5_fast_int8.zip` (md5 522eeeaf...) on the Zen-4 box: crash; with `WLOB_NO_VNNI=1` it runs.

**Fix:** `agy_exp/wlob5_c.fb_fix.c` + `agy_exp/patch_k5_fb.py` (VNNI branch calls `q8_u8_dot_vnni(q, b, y, rows, sx, 6)` on the same 7-bit buffer, as in `wlob4_c.c`): bit-identical predictions on both paths. r1's copy of `agy_exp/wlob5_c.c` is already the fixed one (original kept as `wlob5_c.orig_agy.c`). Safe package: `/workspace/submission_RT102sk_wlob5_fast_fixk_int8.zip` (rebuilt 06:35 UTC with the robust template: md5 b27c7664..., 34/34 arrays identical to RT102s, 6/6 gates, ~34 min on site). Also rebuilt the same way: RT101s (md5 546be6f2..., ~31 min) and RT101 pairs (md5 46b02572..., ~46 min).

**Why:** whether the site CPU exposes VNNI is unknown (LIBRO 11-12 22:50 says it does not, or not fully); a crash would burn one of the 5 daily submissions.

**How to apply:**
- Before any package with a new or changed kernel is handed to the user, RUN it on the Zen-4 box (`ssh -p 21730 root@ssh8.vast.ai`, `/root/k/ztest.py PKGDIR`, default dispatch) and check `python3 st5.py PKGDIR` with and without `WLOB_NO_VNNI=1` (both must give error 0 with the shipped .so).
- Check that agy's `wlob5_c.c` on main is the fixed version (md5 167187d3...) before trusting a new WL5 zip built there.
- Zen-4 timings (one core, sequential; site minutes = 45.95 x us/row / 38.2): WL4 single 25.8, WL5 single 28.7-31.3, WL4 pairs 39, WL5 RG+GLA pairs 51 (= 61 min, over the limit).
- Honest package verdict (V2): WL5 single .6961, WL5 GLA single .6953, WL5 pair .6962, WL4 single .6959: a second network on r1-r3 is not worth it. See [[student-level-judge-nov12]].

**Second fragility found the same morning (06:25 UTC): the fallback build.** `solution.py` first tries the shipped `mgu16x_avx2.so` (needs glibc 2.35 / libmvec) and, if that is rejected, compiles the C sources with the site's gcc and self-tests against the shipped reference with tolerance 5e-3. A build by another gcc version differs from the reference by up to 0.0097 on the 300 self-test rows (measured on r1 with gcc 10-14: wlob4 kernel gcc-10 .0097 and gcc-14 .0096 = FAIL; wlob5 kernel .0041-.0048 = pass by a hair). `RT101s`/`RT100r` as first built would crash in that case. Fix = `agy_exp/patch_tol_fb.py BUILDER.py` (fallback tolerance 3e-2, shipped .so stays at 5e-3); r1's copies of `build_wlob4_sub.py` and `build_wlob5_sub.py` are patched (originals `*.orig_agy.py`). Tools on r1: `st_gcc.py PKGDIR gcc-10 ...`, `fb_test.sh PKGDIR gcc-NN`; on the Zen-4 box: `/root/k/zcheck.sh NAME` (expects NAME.zip there) does the whole acceptance (both dispatch paths, fallback, timing).
- Before the FINAL selection, make sure the chosen zips were built with the patched templates (grep `3e-2` in their solution.py) and with the fixed wlob5 kernel.

**06:43-06:46 UTC: agy adopted both fixes on main** (`agy_exp/wlob5_c.c` md5 167187d3..., both builders contain `3e-2`) and rebuilt `submission_RT102s_wlob5_fast_int8.zip` (md5 9fd4f8b0..., content byte-identical to RT102sk: the user must upload only ONE of the two) and `submission_RT102_wlob5_r3pair_int8.zip` (md5 7836ce68..., single network on r1/r2, WL5 + WL4 pair on r3; Zen 4 35.9 us/row = ~44.5 min). Both accepted with `/root/k/zcheck.sh`. The first RT102s (md5 522eeeaf...) no longer exists on main.
