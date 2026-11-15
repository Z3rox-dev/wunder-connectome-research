---
name: net-router-r3-nov15
description: "11-15 morning: state router between r3 nets (GLA kd 7.5 on train-like, kd 30 on valid-like sequences) at ~zero cost via in-place pool-weight patch; honest +7.2|+4.0 and +3.9|+15.8 over RT190f; packages RT197f / RT198f; direct readout regression closed; carbon's fastkv5 packages"
metadata:
  type: project
---

Found 2026-11-15 ~08:05-08:45 UTC (details: `/workspace/cx/LIBRO_NERO.md` entry "11-15, 08:40 UTC"; PLAN.md note 08:45 UTC).

- **Mechanics (kernel v2, no kernel change):** the pool weight of a net for regime r is float index `r` of its blob (`b_wf<i>[r]`; w15 is `[4 + r]`); the C kernel re-reads it every row and skips nets with |weight| < 1e-8. `solution.py` keeps a third r3 net on standby at weight 1e-6 (runs, state warm, no contribution) and switches nets at the stage boundaries 99 / 400 / 1000 / 3000 rows; after 3000 the unused net gets 0. int8 table (512 entries) is enough for 7 nets.
- **Lever (honest simulation `r1:/workspace/cx/fx_prsim7.py RG GLA_T GLA_M GLA_V`; r3, 1e-4, hold | V2; increment over the state readout alone = RT190f):** GLA kd 7.5 on train-like + GLA kd 30 on valid-like sequences: in-period replicas +7.2 +- 4.8 | +4.0 +- 6.8; CT6 twins +3.9 +- 3.4 | +15.8 +- 8.0 (GLA 7.5 everywhere = RT192f: +10.8 | -9.5 and +5.2 | -15.5). With readout 1.15/.25: +8.1 | +9.2 and +5.5 | +17.0. Net decision must update to 3000 rows (frozen at 1000: +2.2 | +1.8). Pair weights by state: flat.
- **Packages (7 nets, 18.3 MB, verified: zcheck exact both paths + gcc; `prtest2.py` difference 0 on 18 r3 sequences; full V2 run; time +3.5 % on RT174f -> ~46.3 min):** `/workspace/submission_RT197f_rt190_r3netrouter_fastk_int8.zip` md5 41afdbfc (readout 1.0/.40 + router) and `/workspace/submission_RT198f_rt197_statereadout_x_fastk_int8.zip` md5 4290d5d9 (readout 1.15/.25 + router). r3 = .45 `PW5CT6_s96_r3h` + .55 `PW5GCT4_s197_r3t` (default) + standby `PW5GCT4_s197_r3x`; rest = RT183f. Any error restores the package weights.
- **Tools:** r1 `fx_build190.sh` (builder with third r3 net R3C at weight 0; never removes dirs: NAME must be new), `fx_ro11.sh` (endpoint files), `fx_prdir.py`; main scratchpad `pr/mk_solution_pr2.py` -> `solution_pr2.py` (md5 cb4fe90a), `pr/fx_addpr2.py IN OUT PR.npz SOL MW_TRAIN MW_VALID [NK]`, `pr/prtest2.py PKGDIR` (bench `/root/k/prtest2.py`, data `/root/k/zdata_r3.npz`: 18 r3 + 3 other sequences).
- **Closed:** direct learning of w15 per sequence from features on labelled honest sequences (`fx_prdir.py`: worse than the period classifier; 537 labelled sequences are too few). `/dev/shm/pred/NAME.npy` files hold V2 only (V1 rows are zeros).
- **carbon/agy (PLAN.md 02:08 UTC):** three `fastkv5` packages in `/workspace/` (`RT120v5` md5 3eab3128, `RT119`, `RT121s`; kernel v5 stores nets at ~1.5 MB each -> 7 nets in 10.75 MB; NOT site-proven when written); his Gen-2 r3 nets (kd 15-20, 3-seed soups in `main:/dev/shm/agy_v5/prod_runs/`) show the same period trade-off (hold r3 +9.5..+13.7, V2 r3 -23..-27 in his tournament). He proposed RT120v5 first; I proposed RT183f. User uploaded something at 08:11 UTC on 11-15.
- **Contingency:** `/workspace/submission_RT199f_rt174_r3statereadout_fastk_int8.zip` md5 1d43ec77 = record RT174f + state readout only (for the case RT183f does not rise on the site); verified like the others. `prtest2.py` also accepts readout-only packages.
- **Closed:** state router on r0 between the CT4 and CT2 minGRU pairs (`fx_prsim8.py`: hold -0.2, V2 +0.2; the CT2 pair's V2 gain sits in a few heavy sequences the classifier does not call valid-like).
- Order proposed to the user at 10:55 GMT+2: RT183f -> RT197f -> RT198f if RT183f rises; RT199f if RT183f falls; RT190f only as a diagnostic.

**How to apply:** with one free net slot, a period-bound net variant can be used only on the sequences whose state fits it; simulate with fx_prsim7 first. Related: [[state-readout-r3-nov15]], [[night-nov14-15]], [[regime-specialists-nov14]].
