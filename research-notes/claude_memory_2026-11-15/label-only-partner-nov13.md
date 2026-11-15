---
name: label-only-partner-nov13
description: "11-13 night: on the clean hold judge a labels-only WL5 net next to the distilled student is worth +.0027 (r3 +.0033), five times a second distilled seed; package RT126 (~51 min); cross-fitted teacher pipeline fx_oof1.sh on r1"
metadata:
  node_type: memory
  type: project
  originSessionId: 5dc9a507-00c8-48c7-88ff-87852584a278
  modified: 2026-11-14T01:00:40.235Z
---

Found 2026-11-13 ~21:15-21:45 UTC (details: `/workspace/cx/LIBRO_NERO.md` entry "11-13, 21:45 UTC").

- **Fact (all nets never saw the 400 hold pieces):** distilled student `STW5T_s96` + labels-only `WLOB5ST_s300` (agy's Gate-1 recipe: kd 0, fit only, mirrored, 7 epochs; checkpoint `r1:/workspace/cx/audit_wl5/WLOB5ST_s300.pt`, `main:/workspace/cx/agy_exp/runs/`) at 50/50 = hold **+26.6 +- 6.1** e-4 (r3 +33, r1 +45, r2 +35, r0 +14); with the GLA twin `WLOB5GST_s300` +29.2; three nets +34; two distilled seeds only +5.2. On V2 the pair is neutral overall, r3 +.0029. Package level (honest twins HP0/HP3/HP1 through the C kernel): r3 pair global +13.3 +- 4.9, with r1 +18.7.
- **Why it matters:** students of the same teacher make the same errors; diversity comes from a net trained on labels only. My own labels-only run with V1x3 and the student recipe (`STW5K0_s96`) was bad (-35): use agy's Gate-1 recipe for labels-only nets.
- **Cost:** every extra WL5 net is +25 us/row on the regime where it runs (kernel skips nets whose weight for the regime is 0, front-end shared). r3 pair = ~51 min on the site (RT105 was 49m51s), r3 + r1 ~55 min (do not upload).
- **Packages:** `/workspace/submission_RT126_ct3_wlob5_unmir_preFwl_ro13_r3lab_r0gatez_int8.zip` (md5 15576f16..., RT124s + partner 0.5 on r3; Zen-4 accepted, full V2 smoke clean). Production packages cannot be judged on hold when they mix an in-sample net with a clean one (RT126 looks -29 in-sample): trust the honest twins.
- **Open:** cross-fitted labels-only teacher (`r1:/workspace/cx/fx_oof1.sh`, members L5RA/L5RB/L5GA/L5GB_s300 on two halves of fit, teachers OQ1/OQ2/OQ3 in `/workspace/tch_oof/`, students STW5OQ*_s96, table `logs/fx_oof1_hj.log`): goal = the pair's gain inside one net at no time cost.
- Round-1 night results: student recipe flat on hold (no valid +2.8 +- 5.7, kd 10 +6.6 +- 8.4), r0 pair before F null.

- **Update 2026-11-14:** RT126 sits on RT124s, which the site scored 0.67192 (-0.0010 vs RT105): do not upload RT126 / RT129. The lever itself was re-measured on two clean judges ([[two-clean-judges-nov14]]): positive on the valid period too when the labels-only net has seen the period (`WL5V1_s96`: V2 +16.1 +- 6.0), but it HURTS next to a student whose teacher already contains labels-only WL5 nets (CT4 students: hold -13, V2 -37). New packages on the exact RT105 base: RT130 / RT131 / RT132.

**How to apply:** when adding a second net, pair the distilled student with a labels-only net, never with a second distilled seed, and only if the student's teacher does not already contain that kind of net; check time on the bench first. Related: [[hold-judge-nov13]], [[timing-quiet-machine]], [[third-instance-r1]].
