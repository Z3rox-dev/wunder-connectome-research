---
name: exact-volume-decode
description: 11-10 exact decode of the 44 volume columns (per-regime quantile map + orthogonal un-mixing, integer sources): +.0017 at member level on small ticks; tools CX_QTD, kernel/packer RT85
metadata:
  type: project
---

Verified 2026-11-10 on float32 valid.parquet (details: /workspace/cx/LIBRO_NERO.md, entries of 11-10; code in /workspace/cx/qt/).

- The volume features are `z = Phi^-1(Q_r(u))`, `u = A n`: ONE quantile map `Q_r` per regime (100 quantiles, so `u` is piecewise linear in `p = Phi(z)` with knots at `Phi^-1(k/99)`; the two extreme bins are 85-500x wider) shared by all 44 volume columns of both instruments; `A` is an orthogonal 11x11 mixing per side (bid / ask), the same for i0 and i1; `n` are integer raw quantities (increments are exact integer multiples of a base unit).
- Earlier beliefs corrected: the gaussianisation is neither per column nor one map pooled over regimes; the old fitted Unmix (80 uniform knots in z) is only approximate (broken when a column sits in an extreme bin).
- Tools: `runs/qtd.pt` (maps, rotations, scales), `common.UnmixQ` behind `CX_QTD=1` (same 4x44 output layout as Unmix; needs the per-sequence regime index, plumbed in train.py and predict), `CX_V32=1` adds float32 residuals to the fp16 arrays, `job_qtd.sh`.
- Member-level verdict (2026-11-10): solo-train 3+3 seeds ALL +.0017 (4 sd), r0 +.0036 (14 sd), r1 +.0036, r2 +.0016, r3 0; in-period r0 +.0025, r1 +.0026, r2 0, r3 -.0008; a 50/50 mix of old and new members is positive almost everywhere. Weak spot: rows far from a quote change (level encoding; variants CX_QTD=2/3 exist for that).
- Training precision does not matter (fp16 = fp32; fp16-trained models are fine on float32 inputs), so production uses the normal fp16 arrays on both machines. The float32 TRAIN residuals fetched on s2 were deleted again; `fetch_tail32.py` re-fetches them from the official zip in ~35 min if ever needed (valid residuals remain in s2:/dev/shm/tmp32, RAM disk).
- Delivery chain: kernel `handoff/mgu16x_q9.c` (`unmixq`), `handoff/build_rt85.py` (per-regime tables written by `set_reg`, warm-up rows buffered and replayed once the regime is known), `pack_q.sh`; regression vs RT84xa bit-identical, kernel/torch parity corr .99997+. Teacher builder `mix_qtd.py`; production scripts `prod_q2_s2.sh`, `chain_main_q2.sh`.
- Packages built 2026-11-10 12:15 UTC, NOT yet scored on the site: `/workspace/submission_RT85_qtdA_int8.zip` (A side = 2 students with the exact decode, B side = RT80's), `RT85s` (second seed), `RT85m` (old TK15 + new TK25). Official scorer on 40 in-sample sequences .7686 vs RT84xa .7670; site time expected ~36-39 min.
- **Why:** first genuinely new input representation since the unmix; the site verdict of the first package (RT85, A side only) was still pending when this was written.
- **How to apply:** read the LIBRO_NERO 11-10 entries and ask the user for the RT85 site score before building further; checkpoints trained before 10:26 UTC of 11-10 (QD, QV, QDF, QW) do not record `qtd` in their cfg and need CX_QTD=1 (or qtd=1) to load. Related: [[exact-quote-decoder]], [[second-instance-s2]], [[connectome-challenge]].
