# Scout 2026-11-01 — probes run (read-only on data; scripts in this folder)
Base = plots/forensic_base.npy (8 LE8T solo-train, valid out-of-sample). Large tick = 697 valid seqs, 1.70M scored rows. 4 sequence folds.

1. comove.py / dec_check.py — cross-instrument with a VALID decoder.
   - The majority-sign decoder used in plots/cross_inst2.py is at CHANCE on i0 events (agreement .499 vs path) -> earlier co-movement numbers were not informative.
   - dir_w (i0 linear decoder) applied to the i1 price block is bimodal (|d|>.3 on 92-99% of i1 changes) -> blocks share the representation.
   - With it: i0~i1 block co-movement ~0 at 5/20/100/500/2000 rows in every regime (large tick |mean| <= .013, sd = sampling noise).
     Only i1->i0 lead at 20-row blocks: .469 +.031, .125 +.015, .241 +.011 (significant but tiny; large tick 0.000).
2. sr_diag.py + sr_ana.py + i1_ana*.py — absolute path channel (integrated decoded mid) on large tick:
   range position (2000/10000/all), oscillators (300/3000), level-keyed event direction (support/resistance memory), revisit counts, i1 drift.
   - Raw AUCs .48-.54; long-wait rows (age>60) all within .48-.53 except i1 drift (.42-.46, but already correlated with the model, corr -.10).
   - Held-out direction AUC gain over the model, all features: +.0015 (3/4 folds); in long waits +.0005.
   - i1_since metric-level correction: +.0014 large-tick corr (4/4 folds) ~ +.0004 global. i1_w2000: +.0014 mean but one fold -.0029.
3. ts_diag.py + ts_ana.py — long-memory order signs (Lillo-Farmer): proxy sign = which best queue shrank at a non-event trade row (agrees 82% with the following event).
   - EMAs in trade time hl 30/300/3000: raw AUC .54/.51/.50; held-out AUC gain +.0002 (2/4 folds); metric 0.0000. CLOSED.
4. CORRECTION to item 2: i1_since / i1_w* in sr_rows were built with the MAJORITY-SIGN statistic (not a direction).
   With the linear decoder (i1L_*): metric -.0007..-.0022, residual AUC ~.50 -> decoded i1 drift has NO residual value.
   The majority-sign statistic (some fixed projection of i1 shape changes, not direction) gives +.0014 large-tick corr in 4/4 folds (~+.0004 global): activity/context, tiny.
Files sr_rows.npz (316 MB) and ts_rows.npz (117 MB) can be deleted.
