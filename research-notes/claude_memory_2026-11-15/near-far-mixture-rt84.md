---
name: near-far-mixture-rt84
description: 11-10 near/far mixture-teacher lever; site verdict RT84xa .66864 (+.0001, new record), B side does not transfer
metadata:
  node_type: memory
  type: project
  originSessionId: e286fa8a-4cbd-460c-96ef-38002a7b8a8c
  modified: 2026-11-10T04:48:25.020Z
---

**Lever found 2026-11-10 (details: /workspace/cx/LIBRO_NERO.md, section 2026-11-10).** The standard label members are inefficient on rows close to the next i0 quote change, because the coin-flip rows far from a change dominate the training weight. Fix = mixture teacher:
`T = w * a * NEAR + (1 - w) * FAR`, with NEAR = members trained with `train.py --tdb 0.25 --tdm 32` (label weights x0.25 on rows more than 32 rows before the next change), gate `w` from a hazard-head member (`--hzt 8,64`), FAR = the existing teacher. Builders: `cx/mix_teacher3.py` (train+valid), `cx/mix_xfit.py` (cross-fitted valid teacher).

Measured (students, same seeds): train-only pair .6940 vs .6932; **in-period pair on clean V2 .6931 vs .6922 (+.0009), every cell >= 0** (r0 +.0011, r1 +.0010, r2 +.0006, r3 +.0032 with c0/c1/c2 all positive).

**SITE VERDICT (user, 2026-11-10): RT84xa (A side only) = 0.66864 (36m47s) = new record, +.0001 over RT80 .66853; RT84x (A+B) = 0.66847; RT84x2 (A+B, seeds 300) = 0.66837.** So the A side is worth ~+.0001 (inside site noise; local judges predicted +.0008) and the new B side costs ~-.0002: keep only the A swap, B stays RT80's. Public rank with .66864: 37th (20th .6702, 10th .6734, 1st .6766 on 11-10). RT84x2a and RT84na (A-only replicates, checked with the official scorer) were proposed as the remaining two uploads of 11-10.

**Packages (built 2026-11-10 04:00 UTC):** `/workspace/submission_RT84x_mix_AB_int8.zip` (primary), `RT84xa` (A only), `RT84xb` (B only), `RT84n` / `na` / `nb` (same students, original F-step teacher). A second seed set (s300) is packaged as `RT84x2` / `RT84x2a` to separate the lever from site seed noise (±.0005). Same cost as RT80 (~35 min). Expected +.0005 to +.001 over RT80 .66853. Proposed upload order given to the user: RT84x, RT84x2, RT84xa, RT84xb, RT84n.

**Trap:** the F-step teacher of RT70a is cross-fitted (clean); mixing it with experts trained on the same valid turns it into memorised labels (.6952 -> .7033). Use cross-fitted experts (set V on train+V1 for V2 rows, set W on train+V2 for V1 rows) — that is variant X.

**How to apply:** do not invest more in this lever (teacher improvements near quote changes are below +.0002 on the site); RT84xa is the best package for the finals next to RT80. Scripts: `cx/prod_v1_s2.sh`, `prod_v1_fvar_s2.sh`, `pack_v1.sh`, job scripts `job_prod.sh` / `job_inp.sh` / `job_inw.sh`. Related: [[exact-quote-decoder]], [[connectome-challenge]], [[second-instance-s2]].
