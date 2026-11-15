---
name: final-uploads-nov15
description: "11-15 final day: 4 uploads done (last 18:37 UTC), 1 left; last-slot advice RT125v6 / RT122v6 (other session's Gen-7 packages, verified by me); builder dead-net defect and checks; notes files overwritten at 21:28 UTC and restored"
metadata:
  node_type: memory
  type: project
  originSessionId: 5dc9a507-00c8-48c7-88ff-87852584a278
  modified: 2026-11-15T21:51:39.423Z
---

Final day, 2026-11-15 (details: `/workspace/cx/LIBRO_NERO.md` entries "11-15, 17:30 UTC", "18:20 UTC", "21:55 UTC"; notes for carbon in PLAN.md). Site deadline 23:59 UTC.

- **State at 21:34 UTC:** leaderboard 107 submissions, last at 18:37:42 UTC, best still .67421 (11th) → 4 uploads done today (RT190f .67356 in the morning + three between 18:18 and 18:37 UTC, most likely my RT221f / RT199f / RT208f), 1 left. The user had NOT yet reported the three scores.
- **Last-slot advice given at 21:50 UTC (23:50 GMT+2):** `submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip` (md5 89dbc5fc, other session's Gen-7 nets + my two routes on r3, ~47.8 min) if RT221f did at least as well as RT208f or results are not out; `submission_RT122v6_ct7xf_k1000_r13pair_soup3_fastkv6_int8.zip` (md5 b83da509, same nets without state code, ~45.8 min) if RT221f is more than .0003 below RT208f. Both passed my gates (zcheck exact VNNI/AVX2/gcc, full V2 + hold runs on r1 through the float32 zero-copy path, 4 r3 nets alive, per-route timing with `pr/route_time.py`). Record RT174f stays the safe final selection.
- **Evidence behind Gen-7 is the other session's, not mine:** its clean OOS gate (`/dev/shm/agy_day/logs/gate1_final_boot.log`, `gate1_table.log`) says V2 +23.1 ± 3.5, hold −4.2 ± 4.4 vs the record recipe; two routes: hold r3 +26, V2 r3 −3. My own clean check of the same lever (kd 1000, teacher OQ2r, 16:40 UTC) gave +2 ± 10 on r3. Not reconciled. In-sample V2 of the packages is .7200 vs .7218 for the record.
- **Verified packages of mine in `/workspace/`:** RT221f md5 24513b7e (record + r3 two routes, fixed), RT199f md5 1d43ec77 (record + r3 state readout), RT208f md5 904fbb33 (all WL5 nets after a last valid-only pass), RT209f md5 c380331a (RT208f + state readout), RT216f md5 0d81f506 (r3 low kd, no state code).
- **Builder defect (18:20 UTC):** `agy_exp/build_wlob5_sub.py` packs a net whose pool weight in a regime is exactly 0 WITHOUT that regime's head, so a standby net switched on by the state code is dead. RT197f / RT198f / RT212f / RT215f / RT217f were defective, renamed `DIFETTOSO_NON_CARICARE_*`, never uploaded. Fix: build standby nets with weight 0.000001. Mandatory checks for any package with state code: `pr/deadnet.py PKGDIR` and `r1:/workspace/cx/fx_e2e.py ROUTED VALIDREF TRAINREF`; self-consistency tests cannot see a dead net.
- **Notes files overwritten:** at 21:28 UTC `LIBRO_NERO.md` and `PLAN.md` were rewritten with a version frozen at 02:10 UTC (probably a stale editor buffer saved); all my entries of the day were gone. Restored from the session transcript (heredoc appends) at 21:50 UTC; backup of the entries in scratchpad `notes_restore/pieces.json`. Before relying on these files, check that the newest entries are still there.
- **Old evidence re-read (from [[connectome-challenge]]):** valid inside training gave only +.0004 / +.0012 on the site, training on half of valid gives +.0007 on the other half; public-LB sampling noise between different nets of equal quality is about ±.0005.

**How to apply:** when the user reports site results, compare each with the record .67421, write them in LIBRO_NERO.md, and read RT221f vs RT208f as the site test of the state mechanism. Never promise .676. Related: [[next-period-judge-nov15]], [[net-router-r3-nov15]], [[state-readout-r3-nov15]].
