---
name: bid-ask-mirror
description: "11-10/11 exact bid/ask mirror: confirmed locally (members +.0020, students via teacher +.0015) but worth ZERO on the site (RT86b .66934, RT91ab .66947 vs RT85 .66943); B side has no local judge; closed variants listed"
metadata:
  node_type: memory
  type: project
  originSessionId: e286fa8a-4cbd-460c-96ef-38002a7b8a8c
  modified: 2026-11-10T19:37:13.447Z
---

Found 2026-11-10 (details: /workspace/cx/LIBRO_NERO.md, entries of 11-10 15:55 to 17:26 UTC). Builds on [[exact-volume-decode]] and [[exact-price-trade-decode]].

**Full reconstruction of the 112 columns** (jointly with another session of the user, "workspace-65", code in `cx/qt4/`, `cx/qt6/`): per instrument the order book with 10 levels per side. Prices: mid echo + 10 level distances from the mid (half ticks, rank order). Volumes: echo of the best volume + volumes of ranks 1..10 in integer lots (>= 1); decode n = (G_r(p) + c0[r]) @ A[block], per-source ranks/signs in `runs/qtd_v4.pt` (v4 also fixes the tail widths). Trades: per side volume of the row and its one-row difference; trade prices (a, da, b, db). Extras a0-a7: time/event features, invariant under the mirror (re-checked). Tables verified on the train period too (no drift of the maps).

**Mirror:** `cx/mirror.py` (`Mirror` numpy reference, `MirrorT` GPU; tables `runs/mirror_tabs_v4.pt`; M∘M = identity), hook `train.py --mirror exact --pmirror 0.5 [--mirreg 1,2,3] [--maskwm pm2_mir]` (allowed in graph mode; ~30% slower per step, ~2.7 GB GPU per job). Labels swap (t0, t1). The inverse map must be EMPIRICAL (observed lattice value -> p).

**Verdicts (members):**
- solo-train QDM vs 6 QD: singles +.0014 (r0 -.0002, r1 +.0015, r2 +.0014, r3 +.0041), ensemble 3v3 +.0008.
- **in-period (production conditions) QDFM vs QDF on V2: singles +.0020 (5.7 sd), r1 +.0015, r2 +.0020, r3 +.0069 (c1 +.0222), r0 -.0004; ensemble +.0014.** First robust lever on the large tick.
- Two views at inference: mirror-trained members gain only +.0002 more, so a two-view teacher (mix_qtd.py CX_MIRTCH=1) is not needed.
- **r0 must be excluded**: the mirrored view scores -.003 in r0 because i1 of r0 (= i0 of r1, same instrument) is structurally asymmetric (bid depth ~0.7x ask, small frequent buys vs rare large sells; stable across periods). Use `--mirreg 1,2,3`.
- The evaluation mask is not mirror symmetric (driven by best-level volume imbalance, direction depends on the regime); mirrored-world weights exist on s2 only (`maskmodel2m.py` -> data/train_pm2_mir.npy, `--maskwm pm2_mir`).

**Closed the same day:** decoded prices (QP), decoded trades (QT), rank-ordered log2 volumes (QL) as inputs: all = QD. Test-time volume rescaling: gain with solo-train members (+.0010 at x0.7) vanishes with in-period members; it revealed a train -> valid DRIFT of volumes (valid depth up to x1.5-3.2 in some instruments). Lesson: levers touching the SCALE of inputs must be judged in-period (QDF/QDW), not solo-train. Per-regime additive offset: closed. `train.py --vscale R` (volume-scale augmentation) written, not judged.

**Production (started 17:30 UTC 11-10):** main `chain_main_m2.sh` (LQM s96/197/300, QDWM, cross-fitted F-teachers MQMF/MQMBF), s2 `prod_m2_s2.sh` (LQM s400-600, teachers MQM/MQMB, students MA15M/MA25M (A, CX_QTD=1) and MB15M/MB25M (B, CX_QTD=0, sx 256,2048), F-steps xMF without and xMG with the mirror). Status files `logs/chain_m2.status`, `logs/prod_m2.status`. Package: `handoff/build_rt85.py OUT --A ... [--Bswap 0:CK 1:CK]`.

**Also closed on 11-10 evening (do not retry):** volume-scale augmentation `--vscale 3` (solo-train QDS: singles -.0001, ensemble -.0006); 80 engineered "stateful" features on exact quantities (queue depletion time, flows, queue age, imbalances; GBM/ridge residual test on the in-period base, workspace-65 `qt7/`): no regime positive; exact role swap i0<->i1 (no shared windows, instruments are not clean partners, swapped view out of distribution; `qt8/`).

**Structure found by workspace-65 (`qt9/`):** sequences are CONSECUTIVE WINDOWS (end->start links, 7,742 links over 12,480 sequences); train and valid are separate time blocks, V1/V2 a random split inside valid; the test is not randomly interleaved with valid. Must NOT be used at test time (rules: no state across sequences). The in-period benefit does not come from adjacency; the mirror gain is positive on r3 in every adjacency group. Warning: r3 gains concentrated in cluster c1 (= "i1 active" state) have never transferred to the site (RT45, RT56b, RT65), and the mirror's r3 gain is mostly c1 (+.022; r3 without c1 +.0014).

**Diagnostic packages (site):** `/workspace/submission_RT85dA_onlyA_diag.zip` (answers only on small-tick sequences) and `RT85dB_onlyB_diag.zip` (only r3), built from RT85 (site .66943). Honest local reference on V2: full .6931, A only .5658, B only .4126. Their site scores tell where the valid->site gap (.693 -> .669) sits.

**SITE VERDICT (user, 2026-11-10 23:19 GMT+2): RT86b (RT85 + two B students retrained with the mirror) = 0.66934 vs RT85 0.66943 -> no transfer.** Locally (honest student-level judge STQM vs STQ0 on V2) the same change was worth r3 +.0053 (c1 +.017, r3 without c1 +.0012), pair +.0010; A side r0 -.0017 (uncertain), r1 +.0008, r2 +.0012, so RT86a is expected ~0. Confirms: local r3 gains (c1 above all) do not reach the site. Later the same night: mirror members prefer ~12 epochs (ensemble +.0019 vs +.0014 at 8; 16 epochs +.0014 but r3 without c1 grows +.0003 -> +.0033 -> +.0042 while r0 turns negative); mirrored-world mask weights (pm2_mir) = no gain in-period, closed.

**Composition insight (11-10 night):** re-weighting the r3 sequences of V2 by 1.35 with the SAME predictions moves the local score from .693 to ~.669, so the valid->site gap (-.025) may be pure regime composition (more large-tick weight in the test). The diagnostic packages measure it; expected A-only/B-only values per re-weighting factor are in LIBRO (23:12 UTC entry).

**SITE VERDICT 2 (user, 2026-11-11 10:09 GMT+2): RT91ab = 0.66947 vs RT85 0.66943 -> equal (site noise between retrained students ~+-.0005).** RT91ab carried every lever of the night (mirror only through the teacher, QE3 front-end in the members, 16-epoch members for the B side, better F-step teachers), worth +.0015 on the honest student-level judge (r3 +.0045, much of it OUTSIDE c1). So the mirror family (RT86-RT91) is worth zero on the site, and the "outside c1" rule does not rescue the B side: no local judge predicts the site for r3 (sixth case). Do not build more B-only packages before the site diagnostics (RT85dB first, then RT85dA) say what happens to r3 in the test.

**Closed 11-11 morning (do not retry):** mirror-domain flag (`train.py --mcond 1`, training-only indicator of mirrored sequences, identity at inference): r0 damage stays, members r0 -.0013 vs unflagged, students r0 -.0020 vs unmirrored (STQC vs STQU) -> the mirror stays in teacher members only, never on r0, never in students. Out-of-period amplitude calibration per regime (solo-train ensemble on valid): optimum at 1.0, cross-fitted gain +.0001 -> amplitude probes on the site (RT85x11) are not worth a slot. The naive only-A/only-B decomposition sqrt(a^2+b^2) is not a ceiling: the metric subtracts a large weighted mean (about -0.37), zeros on the other side are not neutral.

**Period drift, closed 11-11 midday (do not retry):** train -> valid shifts whole input groups by 1-2.5 sequence-sd, but different ones per side: small ticks = volume SCALE (depth x1.2-3.7), large tick = ACTIVITY (i0 trades, i0 prices, extras 109/110), volumes unchanged (`qt5/drift_audit.py`). Yet out-of-period models (solo-train QD on valid) are already robust and calibrated: per-sequence volume rescale to the train reference = 0 even as non-causal upper bound (`qt5/eval_vadapt.py`; only r2 +.001), shrink on out-of-distribution sequences = no pattern, r3 tail amplitude and level = optimum at 1. So the valid -> site gap (-.025) is not calibration; composition (large-tick share ~.575 vs .477, hypothesis of 10-30) or lower predictability remain, and only site diagnostics can tell. r3 fact: with |y| weights 42% of r3 weight sits on -3-tick rows; the model separates touch DIRECTION well but not run-vs-touch (mean prediction -1.44 vs -1.28 ticks).

**Noise-free site probes (no retraining, from RT85), built 11-11:** `/workspace/submission_RT85pBA_r3byAstudents_probe.zip` (large tick answered by the small-tick students), `RT85pB0/B1/B2_r3single*_probe.zip` (one B student at a time); builder `scratchpad v92/build_probe.py`. agy's RT92 family (ZHEAD + 12-spread readout; RT92b = exact decode on the B side) verified independently and ready. Trap: `pkill -f` with a pattern that appears elsewhere in the same shell command kills the shell itself; kill by PID.

**How to apply:** judge against QDF/QDW (in-period) and the 6-seed QD group (solo-train, ALL .6926 +- .0005). Check [[eval-oom-three-jobs]] before launching GPU jobs. A grep for a script name inside an ssh command line matches itself: list processes with a pattern that cannot appear in the command (e.g. `[.]/prod_m2`).
