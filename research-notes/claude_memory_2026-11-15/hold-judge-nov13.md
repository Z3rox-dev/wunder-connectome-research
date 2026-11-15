---
name: hold-judge-nov13
description: "11-13 evening: train/valid are chains of consecutive pieces with random gaps; public test behaves like the TRAIN period; the 400 train 'hold' pieces are a local judge that reproduces site differences on 16 packages; tools on r1; packages RT104 / RT120; production nets are in-sample on hold"
metadata:
  node_type: memory
  type: project
  originSessionId: 5dc9a507-00c8-48c7-88ff-87852584a278
  modified: 2026-11-14T01:00:36.801Z
---

**CORRECTION 2026-11-14 (site):** `RT124s`, the package built on this note's "use WL5 before F, no mirror, readouts tuned on hold", scored 0.67192 = -0.0010 vs RT105. The claims below that rest on IN-SAMPLE hold comparisons between production nets (before/after F, mirrored or not, "RT123s = RT105 +43e-4", "judge tracks the site" for such changes) are refuted; "the public test behaves like the train period" is not a safe general rule. What survives: the chain structure of the data, the hold split as a CLEAN judge for honest nets, same-nets package comparisons. Use it only together with the valid-period judge: see [[two-clean-judges-nov14]].

Found 2026-11-13 ~18:00-18:50 UTC (session that took over from Fable; details in `/workspace/cx/LIBRO_NERO.md` entry "11-13, 18:50 UTC" and PLAN.md).

- **Data structure:** 73% of train sequences have their successor inside train (7,753 end->start links, 2,854 chains), 65% in valid (1,218 links); no train<->valid links; chain lengths are geometric = pieces were removed at random from continuous recordings (most likely the test sets). Scripts `r1:/workspace/cx/fx_chain1.py`, `fx_chain2.py`. Labels look beyond the end of a piece (no end-of-sequence effect).
- **Consequence:** the public test behaves like the train period, not like a period after valid. V2 (valid period) had been the only judge; it misjudged large-tick and "old row" changes.
- **New judge:** `splits()['hold']` (400 train pieces excluded from `fit`), soft mask (|y| * pm). Tools on r1: `fx_run_pkg_hold.py PKGDIR NAME` (package run like the site), `fx_infer_hold.py NAME=ckpt` (torch path, ~30 s per net), `fx_hj.py NAME... [G=A+B | A:w+B:w]` (per regime x age cell, paired bootstrap), `fx_hamp.py NAME`; predictions in `r1:/workspace/pred_hold/`. **Production nets are trained with `--subset data/subset_all.npy`, so hold is in-sample for them** (scores ~+.010 higher); honest students (`runs_h`, `runs_x`) are clean.
- **Validation:** hold differences track the site on 16 scored packages (RT107-RT105 -3.0e-4 vs site -2.9e-4; RT98 = RT99; RT56b and RT63 right sign; seed pair RT58b-RT58 -5.4 vs -5.0). Ratio site/hold ~1 for recent packages, ~0.65 for old ones.
- **What it says:** all WL5 student recipe variants are equal within +-.0005 on hold (their V2 losses were V1 memorisation); on the train period WL5 beats the minGRU pair on r0, the WL5+WL4 pair on r3 is worth nothing, RG+GLA pairs help (r3 +.0008, r1 +.0016), temperature 1.1 on r3 hurts, amplitude x0.9 on old r3 rows hurts; the honest teacher TQU is weaker than its WL5 student there.
- **Packages:** RT104 (CT3 students, never uploaded before) = RT102 +13e-4 on the judge; new `/workspace/submission_RT120_ct3_wlob5_r3pair_r0gatez_int8.zip` (md5 0576d33d...) = RT105 +17e-4, fast twin `submission_RT120s_ct3_wlob5_fast_r0gatez_int8.zip` (md5 5ceb9c94...); both Zen-4 accepted. Do not upload RT105q90 / RT105s / RT110 (negative or null on the judge). agy owns the name RT111; this session uses RT120+.
- **Line not crossed:** the chain structure would allow linking sequences to each other; the competition's "Rules for your model" forbid joining sequences or using anything but the current sequence, so it is not used and must not be built. (My first guess was that this explains the step to the top nine; after the evening's results a simpler reading is that they validate on train-period data while we tuned everything on the valid period - a hypothesis either way.)

**Later the same evening (19:20 UTC):** on the judge (a) the MIRRORED WL5 used on r1/r2 loses .0055 / .0083 to the unmirrored one; (b) the F step (valid-only fine-tune) of WL5 students costs ~.001 (clean check: honest STW5T + honest F = hold -14e-4 +- 4, V2 -8e-4) -> use WL5 checkpoints BEFORE F and no mirror. Best candidate `/workspace/submission_RT123s_ct3_wlob5_unmir_preFwl_fast_r0gatez_int8.zip` (md5 1db39d1b..., one unmirrored pre-F WL5 `PW5CT3_s197` for r1/r2/r3 + r0 partner, post-F minGRU pair on r0, ~38 min): judge = RT105 +43e-4. Also `submission_RT121s_...` (post-F, md5 21ad0ae9...). Trap met: a bench waiter using `pgrep -f zcheck.sh` waited on itself; launch zcheck directly.

**How to apply:** judge every candidate on hold (honest twins for recipe questions, paired production runs for layout/rule questions) AND on V2; prefer changes positive on hold. Related: [[handoff-fable-nov13]], [[top9-lever-hunt-nov13]], [[third-instance-r1]], [[student-level-judge-nov12]].
