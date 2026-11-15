---
name: top9-lever-hunt-nov13
description: "11-13 afternoon: user refuses 'cannot reach .676' and wants the hidden lever of the top 9 found; leaderboard forensics (baselinemax +.005 in one submission on 10-28), hypotheses ranked, what was measured and closed, target in honest-V2 terms (.700)"
metadata:
  node_type: memory
  type: project
  originSessionId: 2ce6de62-abc9-4ab8-8884-4169b7eae2ad
  modified: 2026-11-13T12:49:05.041Z
---

**User (2026-11-13 ~12:00 UTC):** "we cannot reach 0.676? out of the question... there must be something hidden, you must find it". Do not answer with "it cannot be done"; keep searching and report findings. Details: /workspace/cx/LIBRO_NERO.md entry 11-13 12:45 UTC, PLAN.md 12:44Z.

**Leaderboard forensics** (public API `api.wundernn.io/api/challenges/wnn33/participants/leaderboard?limit=300` gives best score, n_submissions, best/last submission time, team members; history in `/workspace/cx/lb_snapshots/` 10-27..11-01 and other sessions' scratchpads):
- `baselinemax` (= `G_alzi-Research`, "bitter lesson" DL person, one L40S ~20 h/week, 11 submissions in total): .66882 at submission 4 (10-24) -> **.67387 at submission 5 (10-28, +.0050 in one submission)** -> .67547 (10-29) -> .67577 (10-30) -> .67586 (11-01), then stopped.
- Five teams flat for weeks at .670-.672 (air_chair since 10-16, laol777 since 10-04, musya, blanc, opiumfive) rose +.003...+.006 between Nov 1 and Nov 12. Today nine teams at .6751-.6767 (1st Gargantua = ZaytsevIlya + vostankovich + arsenyinfo, 280 submissions), then a step of .0017, then a continuum .669-.6734 where we are second (.67274). Our gap to the leaders: .0065-.0075 on 10-31, .0039 now.
- In honest terms: site ~= honest in-period V2 - .024 (RT52 .6925 -> .6683; RT102-like .6965 -> .6727), same drop as other teams report. So the top 9 are worth ~.700 honest V2: **the target is +.0035 honest V2**, not a transfer problem.

**Hypotheses for the discrete lever (none proven):**
1. Learning during the test run across sequences with labels rebuilt from later rows (Jane Street 2024 style). Fits the one-submission jump and the fast diffusion; BUT our own measurements say period adaptation is small for strong models (in-period retraining +.0025, fine-tuning +.0013, head-only +.0005; cross-sequence readout ridge on the honest student with true labels and mask = NEGATIVE, `r1:/workspace/cx/ad1.py`). Forbidden by the data overview ("do not carry state across sequences", "a prediction may use only the current row and earlier rows of the same sequence"); the formal rules page says nothing. We do NOT use it (user confirmed earlier); only the user can ask the organisers (Discord, ops e-mail in docs/get_help.md).
2. They obtained the same information as our exact decode with bigger learned encoders ("bitter lesson"), starting from a base that was already .003 above ours in October. Then nothing is missing except base quality.
3. Unknown hint on Discord around 10-29..11-01 (login only; the user has been asked twice to search it).

**Measured and closed in this pass:** separate KD on the two WL5 readouts (`STW5K_s96`: r2 -.0020, r3 -.0018); age gate with minGRU partners on r1/r2 (WL5 wins every age cell; null) — the gate works only on r0 because there WL5 loses -.028 on rows far (>20 rows) from the next quote change and gains +.001 near it; soft-mask judge (weights |y|*pm instead of the true mask, `mk1.py`/`mk2.py`: scores drop .015 but model ordering and step sizes are unchanged, so a different test mask does not explain failed transfers); calibration slope by regime x age from train period to valid period (`scratchpad cal/cal1.py`: r2/r3 optimal amplitude -7%, regime-level scale on the test already measured by RT63); live FAQ/rules pages identical to the starter pack (no ruling on test-time learning). For train-only models the valid period is EASIER than the train period on small ticks (r0 .795 vs .720, r1 .757 vs .667) and harder on r3 (.408 vs .499).

**Operational fact from the API spec:** the final selection is a one-time irreversible call (`submit_final_selection`, example with 3 submission ids).

**Later the same day (site + r1):**
- Zero-cost row rules: the WL5 kernel reads the per-regime model weight (`Wf[m][reg]`) and the y/z readout mix `w15` (`Wf[m][4+reg]`) from the float weight array at every step, so `solution.py` can change them per row (tool `r1:/workspace/cx/mkrow2.py`). On r3 old rows (>= 100-300 rows since the last quote change) the z readout and switching off the second network gained honestly r3 +.0017 (global +.0004...+.0010 quiet-weighted) but all inside sub-market c1. **Site, noise-free: RT107 = .67265 (49m51s) vs RT105 .67294 -> -.0003.** Fifth c1-concentrated gain that fails on the site. Rule now: a gain must exist OUTSIDE c1; "no cell loses" is not enough. Do not upload RT106 / RT107s / RT108 / RT109 / RT105q90.
- Student recipe on WL5 is at its optimum: width 256, 4 layers, 12 epochs, KD rebalanced to small ticks (`--kdreg 16,4,1.5,2`), z-readout-only training, separate KD, quiet-weighted loss, double BPTT: none beats the baseline. Seed noise of identical recipes (STW5T s96 vs s197): r3 +-.004, r0 +-.003, r2 +-.0015 -> single-seed comparisons below that are meaningless.
- Site record stays RT105 = .67294; pair + gate layout runs 49m51s on the site. The platform had an outage of several hours on 11-13 afternoon.

**How to apply:** when the user asks again about the gap, start from this map; do not re-run the closed checks. Capacity tests of WL5 students started 12:20 UTC on r1 (`STW5E12_s96` 12 epochs, `STW5H256_s96`, `STW5L4_s96`). Related: [[r0-gate-research-round-nov13]], [[data-forensics-nov13]], [[student-level-judge-nov12]], [[score-only-no-probes]].
