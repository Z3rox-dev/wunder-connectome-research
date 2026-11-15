# Fixed hold400 confirmation of finetuning families

The frozen combined model does **not** beat the head-only control on hold400. The frozen B2P model beats ordinary full finetuning, but both B2P and combined remain below the strong static ensemble. These are diagnostic Train-hold results, not official masked challenge scores, and no method or coefficient was selected from them.

All eight checkpoints were locked before scoring. Their two original parents, LE8TM_s700_last and LE8TM_s800_last, exclude the 400 sequences under `common.splits().fit`; original logs show no subset, init, valid-only, fold, external Train, or sequence-count override, with kd=0 and vrep=0. The refits use all 936 Valid V1 sequences, a distinct namespace from Train hold400. STETT/student models are excluded because they saw all Train.

For each family, the pair prediction averages its two frozen parents. Blend is `static + alpha * (pair - static)`, using alpha=.25 for head-only and .5 for combined, B2P and full finetuning. No fitting, new alpha, gating, candidate selection, or Valid/V2 target access occurred.

| Prediction | Uniform | train_pm |
|---|---:|---:|
| static | 0.466971475 | 0.626314949 |
| head_only_pair | 0.461688310 | 0.622504617 |
| head_only_blend | 0.466996547 | 0.626097864 |
| combined_pair | 0.459351144 | 0.621157160 |
| combined_blend | 0.465168730 | 0.624842781 |
| full_ft_pair | 0.454013110 | 0.617704048 |
| full_ft_blend | 0.463527901 | 0.623803048 |
| b2p_pair | 0.456249551 | 0.619314769 |
| b2p_blend | 0.464250825 | 0.624350895 |

Primary and supplementary fixed comparisons, with 3,000 paired whole-sequence resamples (seed82103):

| Comparison | Metric | Delta | 95% CI | 97.5% CI |
|---|---|---:|---|---|
| combined_blend − head_only_blend | uniform | -0.001827817 | [-0.002711103, -0.001018176] | [-0.002810174, -0.000891428] |
| combined_blend − head_only_blend | train_pm | -0.001255083 | [-0.002067654, -0.000531469] | [-0.002212242, -0.000432499] |
| b2p_blend − full_ft_blend | uniform | +0.000722925 | [+0.000273227, +0.001143937] | [+0.000223201, +0.001211598] |
| b2p_blend − full_ft_blend | train_pm | +0.000547847 | [+0.000180754, +0.000913977] | [+0.000126598, +0.000962578] |

The 97.5% intervals provide the conservative per-endpoint intervals for two prespecified comparisons within each diagnostic. They do not correct the whole research history, all auxiliary comparisons, or both weight schemes together. Bootstrap uncertainty is conditional on fixed training and selection.

Against static, combined blend changes uniform by −0.001802744 and train_pm by −0.001472168; B2P changes them by −0.002720650 and −0.001964054. All four nominal 95% intervals exclude zero below. Head-only blend changes uniform by +0.000025072 and train_pm by −0.000217085, with intervals spanning zero.

The family-pair comparison also favors B2P over full finetuning: +0.002236441 uniform and +0.001610721 train_pm. Combined pair trails head-only pair: −0.002337166 and −0.001347457. Thus the relative B2P improvement is not explained solely by mixing different coefficients; B2P and full finetuning use the same alpha=.5.

Descriptive causal-regime differences of blends (no subgroup-selected change):

| Regime | N | Combined−head uniform | Combined−head train_pm | B2P−FT uniform | B2P−FT train_pm |
|---|---:|---:|---:|---:|---:|
| 0 | 43 | -0.001971099 | -0.000629858 | +0.000921383 | +0.000174875 |
| 1 | 51 | -0.002279163 | -0.002504540 | +0.000458163 | +0.000247719 |
| 2 | 115 | -0.004014681 | -0.002420055 | +0.000312853 | +0.000001431 |
| 3 | 191 | -0.002000141 | -0.001252883 | +0.001448311 | +0.001231407 |

Combined trails head-only in every regime. B2P improves over full finetuning in every regime, although its train_pm gain in regime2 is nearly zero and its largest gain is in regime3. B2P is below static in all four regimes for both diagnostics. These observations do not authorize conditional routing or retuning.

The first launch stopped before target access because live `common.py` had changed after the upstream checkpoint locks. The sole difference was dispatch in the unrelated `predict()` helper: `model(...)` became `Net.forward(model, ...)`. We recovered an exact byte-for-byte copy with the original SHA256 `59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1`, imported it as `common_frozen.py`, and left shared files and locks untouched. `common_frozen.recovery.json` and `common_live_change.diff` document recovery; protocol records the explicit runtime alias. All frozen dependency hashes match before and after inference.

Reconstructed static moments match the old round2 hold400 moments within 2.34e-08. Total wall time was 87.8s, including baseline cache reads and bootstrap; peak allocated GPU memory was 252.8MiB, below the 3GiB allocator cap. Batch8, chunk1000, BF16 inference, one CPU thread. No rental or submission was created.

The true Train scoring mask is unavailable. Uniform post-warmup and train_pm weighting are separate diagnostics over 7,960,400 rows. Hold400 was excluded from the current fitting but was historically reused, and static-cache provenance has legacy limitations. These findings support a relative B2P effect against full finetuning while exposing a Train-hold degradation against static; they do not establish leaderboard improvement or justify a new hold-based model choice.

Artifacts: `evaluate.py`, `protocol.json`, `results.json`, `moments.npz`, `hashes_after.json`, `run.log`. No production changes.

## Existing-moment follow-up: target populations, calibration and loss attribution

Only existing per-sequence moments and frozen V2 prediction arrays were read for this follow-up. No raw V2 labels, new inference, fitting, calibration, or model selection. `analyze_moments.py` and `moment_analysis.json` preserve the calculations.

All fixed blend changes against static:

| Blend | V2 official-mask delta (95% CI) | Hold uniform delta (95% CI) | Hold train_pm delta (95% CI) |
|---|---|---|---|
| head_only | +0.000204890 [-0.000126358, +0.000545044] | +0.000025072 [-0.000578190, +0.000658114] | -0.000217085 [-0.000645040, +0.000203237] |
| combined | +0.000408232 [-0.000347810, +0.001149285] | -0.001802744 [-0.003077676, -0.000579958] | -0.001472168 [-0.002676921, -0.000417657] |
| full_ft | +0.000610167 [-0.000515826, +0.001685852] | -0.003443574 [-0.005186039, -0.001686459] | -0.002511900 [-0.004258087, -0.000967928] |
| b2p | +0.000509998 [-0.000447922, +0.001421939] | -0.002720650 [-0.004323452, -0.001168953] | -0.001964054 [-0.003683673, -0.000531564] |

These populations are not scored equivalently: V2 has 937 sequences and 1,759,996 true masked rows; hold has 400 sequences and 7,960,400 post-warmup rows, with uniform or predicted train_pm weights. V2 regime counts are 199/162/229/347 versus hold 43/51/115/191. Regime3 has 37.0% of V2 sequences versus 47.8% of hold. Its target0 metric-weight share is 46.9% on V2, 50.8% on uniform hold and 53.1% on train_pm hold; regime0 is 28.4%, 9.0% and 17.8%, respectively.

| Population | Weighted target0 mean / SD | Weighted target1 mean / SD |
|---|---|---|
| V2_masked | -0.372977 / 1.341900 | -0.364651 / 1.354267 |
| uniform | -0.486388 / 1.318176 | -0.489661 / 1.316012 |
| train_pm | -0.410786 / 1.424516 | -0.343978 / 1.437436 |

Raw score levels cannot distinguish mask selection from a change in within-regime target distribution. Regime mixture alone is insufficient to explain the reversal: B2P blend is above static in V2 regimes0/1/2 and below static in regime3, but below static in every hold regime under both diagnostics. Global Pearson is not an additive average of regime scores, so the above shares are descriptive rather than an attribution decomposition.

Both targets share the main effects. Fixed blend target deltas:

| Comparison / population | Target0 | Target1 |
|---|---:|---:|
| combined_blend − head_only_blend / V2_masked | +0.000159164 | +0.000247519 |
| b2p_blend − full_ft_blend / V2_masked | -0.000076032 | -0.000124305 |
| combined_blend − head_only_blend / uniform | -0.002198545 | -0.001457089 |
| b2p_blend − full_ft_blend / uniform | +0.000599590 | +0.000846259 |
| combined_blend − head_only_blend / train_pm | -0.001016331 | -0.001493835 |
| b2p_blend − full_ft_blend / train_pm | +0.000504854 | +0.000590839 |

On V2, B2P pair improves over full FT by +0.000390313 target0 and +0.000083962 target1, but the blend is worse on both targets and all four regimes. On hold, B2P blend improves on both targets and all regimes; its train_pm regime2 change is effectively zero. Combined trails head-only on both hold targets and every hold regime. `moment_analysis.json` additionally stores all four leave-one-regime-out results and nominal target-wise intervals; none was used to route predictions. Removing regime3 almost eliminates the V2 B2P pair advantage (+0.000003132 versus +0.000237137 overall), whereas its blend still trails FT (−0.000098241). Removing regime3 retains a positive hold blend difference, reduced to +0.000255581 uniform and +0.000081550 train_pm. Thus the pair-level V2 signal is substantially regime3-driven, and it does not establish a useful ensemble addition.

Ordinary full FT already optimizes batch Pearson + weighted MSE + categorical CE. B2P replaces the batch Pearson term with a detached population-moment surrogate; CE and MSE remain identical. Its alpha=.001 is the moment EMA update rate, not the output blend coefficient or a new CE weight. Thus the controlled comparison tests the moment-based correlation objective; it does not test “Pearson versus CE.” No CE-only/MSE-only factorial arm exists, and the missing original-parent hold predictions also preclude attributing hold adaptation against that exact pair.

On V2, ordinary FT blend already gives +0.000610167 versus static. B2P-specific blend change is −0.000100169 versus FT (95% CI −0.000370384 to +0.000174061), and combined-specific change is −0.000201935 versus FT (CI −0.000700135 to +0.000320789). The positive change versus static therefore cannot be claimed as a B2P-specific improvement; adaptation and combination already account for at least an equally strong observed control. On hold, B2P preserves correlation better than FT, and anchoring preserves still more, but all remain below the static ensemble. This is consistent with a robustness tradeoff; it does not identify a causal mechanism.

Global positive affine calibration cannot change weighted Pearson when prediction clipping is inactive. All V2 pair predictions are inside ±2; the fixed categorical decoders also satisfy m0>=0 and |m1|<=2m0, bounding individual predictions before averaging. Therefore the B2P pair improvement is not solely an affine location/scale change. Calibration still affects a fixed ensemble because relative scales and means alter the blend. Regime-dependent calibration and nonlinear score changes are also not excluded by global affine invariance; this is not a complete calibration ablation.

The existing moments allow a descriptive variance/covariance calculation with the fixed alpha. No scale adjustment was fitted or applied. V2 results:

| Pair | SD / static SD, t0/t1 | Corr(pair, static), t0/t1 | Partial corr(target, pair given static), t0/t1 |
|---|---|---|---|
| head_only | 0.998037 / 1.008025 | 0.995776 / 0.996079 | 0.020947 / 0.025821 |
| combined | 1.000917 / 1.017165 | 0.995488 / 0.995449 | 0.031922 / 0.037407 |
| full_ft | 1.006419 / 1.011972 | 0.991913 / 0.992924 | 0.040964 / 0.045649 |
| b2p | 1.004482 / 1.018746 | 0.993496 / 0.993869 | 0.037253 / 0.041817 |

FT and B2P have similar marginal scale, while B2P is more correlated with static and has less conditional correlation with the target. That explains why a better individual pair can make a worse fixed blend: the FT errors are more complementary to static. This calculation is exact up to floating-point rounding and clipping: only one of 1,759,996 V2 static rows crosses2 (target0 max2.023702); no FT, B2P or combined pair/blend crosses2. Accordingly the target0 covariance decomposition is approximate, target1 has no clipping. It is a diagnostic explanation, not a fitted calibration or causal percentage attribution.

No promotion follows from these results. The economical follow-up is now documented, and further claims require an independently specified test rather than adapting coefficients or regime selection to these outcomes.
