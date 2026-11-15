---
name: r0-gate-research-round-nov13
description: "11-13 research round asked by the user (external scan, literature, notebook re-audit, code audits of both models): only real lever = age-gated WL5 partner on r0 (+.00035 honest global, no retraining); packages RT103/RT105; what was closed; leaderboard position"
metadata:
  node_type: memory
  type: project
  originSessionId: 2ce6de62-abc9-4ab8-8884-4169b7eae2ad
  modified: 2026-11-13T11:38:17.116Z
---

**User request (2026-11-13 ~09:15 UTC):** "launch more research, search every corner, without something big we do not reach 0.676"; re-check the notebook because many closed items may be viable now; new literature pass; audit the models for defects / bottlenecks. I ran five background agents (external scan, literature, LIBRO re-audit, WL5 code audit, r0 minGRU code audit). Details: /workspace/cx/LIBRO_NERO.md entries of 11-13 09:50, 10:25, 11:40 UTC and PLAN.md.

**Leaderboard (site API, 11-13 08:55 UTC):** 1st .67668, 4th .67586 (since Nov 1, 11 submissions in total), 9th .67511, 10th .67342, we 11th with .67274 (RT102 r3pair), 20th .67097. Nine teams above .675, then a step. Nothing public from the top 20; public write-ups say only validation-based fine-tuning transfers; test tick mix estimated 15/14/30/41% (r3 weighs even more than in V2).

**The one real lever found (r0 code audit, measured end to end):** age-gated WL5 partner on r0. The minGRU pair stays; within 100 rows of the last i0 quote change the UNMIRRORED WL5 student is mixed in at 50% (share decays to 0 between 100 and 300 rows). It is the `qmix` rule already in agy's solution.py / builder: `--WA r12.pt:0.0,1.0,1.0 r0partner.pt:1.0,0.0,0.0 --qmix_a "0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"` (script `r1:/workspace/cx/build_gate.sh`). Honest: r0 .82425 -> .82535 (+.0011 +- .0002), global +.00035 +- .00004; ungated the same mix is null. Cost: WL5 also runs on r0 rows (58 vs 27 us/row).
- Readout tweak, data only (`r1:/workspace/cx/patch_ro.py IN OUT T:3=1.1 W:2=0.0`): temperature 1.1 on the r3 per-bucket logits of the WL5 r3 net, `w15[2]=0` (z readout only) on r2. Honest through the kernel: r2 +.0008, r3 +.0011 (all sub-markets >= 0), global +.0002 +- .00017; outside c1 ~0, so weak.
- Packages on main `/workspace/` (same nets as the record RT102, Zen-4 accepted): `submission_RT103_wlob5_r3pair_r0gate_int8.zip` (~52 min), `submission_RT103s_wlob5_fast_r0gate_int8.zip` (~42 min), `submission_RT105_wlob5_r3pair_r0gate_ro_int8.zip` (gate + readout, ~52 min, md5 d8436384), `submission_RT105s_wlob5_fast_r0gate_ro_int8.zip` (~42 min, md5 4cd65928); also CT3-teacher builds `RT104` (pair) and `RT104s` (fast), 6/6 gates. Advice given to the user at 12:45 GMT+2: upload RT105, RT105s, RT103, RT102s in that order; the 52-minute layout is time-risky for the final. **Site 11-13 (uploaded 10:42 UTC): RT105 = 0.67294, new record (+.0002 over RT102 .67274); duration not reported.** RT105s / RT103 / RT102s not uploaded yet.

**Closed with data on 11-13 (do not redo):** position inside the sequence (flat); band-anchored barrier-queue representation on r3 (no information); order-by-order book features (zero in score units, all regimes); exact-time lead of i1 on r0; inputs rounded to fp16; second network on r1/r2; quiet-weighted student loss (`STW5Q`, worse even in quiet cells); double BPTT (`STW5C2`, null/negative; WL5 uses no memory beyond ~1000 rows, on r3 nothing beyond ~250 has net value); r0 students with the v4 volume table (v1 is only ~20% off on r0); r3 z-only readout (gain all in c1). The notebook re-audit found no closed item worth +.003, only +.0001-.0005 items. agy's WL6 at Gate 1 = WL5 (r3 -.0016); agy moved on to WL7.

**Still open / running when this was written (11:40 UTC):** `STW5K_s96` on r1 = separate KD on the two readouts (`agy_exp/train_wlob5k.py --kdsep 1.0`; mechanism from the WL5 audit: KD constrains only the blend, the y and z heads drift apart). Untested small items: r3 pair with the WL4 weight tapered to 0 beyond 1000 rows (+.0001...+.0004, needs age-dependent pair weights in the kernel); echo-free dominant-source one-hot and per-regime diff scale in the r0 minGRU front-end (<= +.0005, needs retraining).

**Why:** the user wants every corner searched; this is the map of what was searched and what came out.
**How to apply:** before proposing a lever check this list and the LIBRO entries; judge r0 ideas with the float32 path (the fp16-based path features in `/dev/shm/lvl/r0.npz` are corrupt on r0); binary-target gains on small ticks must be confirmed in score units (`sel5.py`). Related: [[data-forensics-nov13]], [[student-level-judge-nov12]], [[ct-teacher-rt99]].
