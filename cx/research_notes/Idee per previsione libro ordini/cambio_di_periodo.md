# Robustness to temporal distribution shift, and training objectives aligned with a weighted-Pearson metric (state of the literature, November 2026)

Reading conventions for these notes:
- "ID" = held-out data from the same period(s) as training; "OOD" = a later, different period.
- **[NOT ALLOWED HERE]** marks anything that needs information carried across independent test sequences, or unlabeled access to the test set in advance.
- **[WITHIN-SEQUENCE OK]** marks adaptation that only uses rows (and delayed labels) of the current 20,000-row sequence.
- Everything under "Cited Findings" has a source. Everything under "Inferences" is my own reasoning or derivation and is not established by the literature; two items there were checked with a small synthetic simulation and are labelled as such.

---

## 1. Domain generalisation across environments/periods: which methods reliably beat ERM under temporal shift?

### Takeaway
No general-purpose domain-generalisation algorithm (IRM, V-REx, group DRO, CORAL, DANN-style, mixup variants) reliably beats plain ERM on real temporal shift; the three largest benchmark studies (DomainBed, WILDS, Wild-Time) and the tabular temporal benchmark TabReD all report this, with differences of about one point or less and frequent regressions. What does move results in these benchmarks is the base recipe (architecture, input embeddings, augmentation, ensembling, how recent the training data is), which matches the team's observation that representation and architecture gains transfer and same-period tricks do not.

### Cited Findings

**Wild-Time (Yao et al., NeurIPS 2022) — the benchmark built for temporal shift**
- 13 methods compared in five families: ERM; continual learning (fine-tuning, EWC, SI, A-GEM); invariant learning with time windows as domains (GroupDRO-T, mixup, LISA, CORAL-T, IRM-T); self-supervised (SimCLR, SwaV); ensemble (SWA). Domains for the invariant methods are built as time windows — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- Headline conclusion: "no existing invariant learning, continual learning, self-supervised, or ensemble learning approach is consistently more robust to temporal distribution shifts than ERM"; "Most invariant learning approaches (CORAL-T, GroupDRO-T, IRM-T, LISA, mixup) did not show clear improvements over ERM" — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- ERM ID to OOD drop (Eval-Fix): Yearbook 97.99 to 79.50, FMoW-Time 58.07 to 54.07, MIMIC-Readmission 73.00 to 61.33, MIMIC-Mortality AUC 90.89 to 72.89, Huffpost 79.40 to 70.42, arXiv 53.78 to 45.94. The paper summarises this as "an average performance drop of 20%"; the table itself averages about 11.5 absolute points (about 14.6% relative), so the 20% figure does not follow directly from the table — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- Isolated wins are dataset-specific and not repeatable: SWA best on Yearbook (84.25 vs ERM 79.50) but below ERM on MIMIC-Readmission (59.10 vs 61.33), MIMIC-Mortality (69.53 vs 72.89) and arXiv (44.36 vs 45.94); CORAL-T best on MIMIC-Mortality (77.98 vs 72.89); LISA 83.65 on Yearbook; several invariant methods score below ERM on Readmission and arXiv — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- Incremental fine-tuning on the latest timestamps is not a safe default: "incremental training tends to bias the trained model towards the last few timestamps"; fine-tuning scores 44.25 on FMoW (ERM 54.07) and 63.37 on Mortality (ERM 72.89), though 50.31 on arXiv (ERM 45.94). EWC / SI / A-GEM land close to plain fine-tuning — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- The Eval-Fix split was chosen to maximise the ERM ID/OOD discrepancy, so the benchmark is biased toward showing large shift — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238). Code: [github.com/huaxiuyao/Wild-Time](https://github.com/huaxiuyao/Wild-Time)

**DomainBed (Gulrajani and Lopez-Paz, ICLR 2021)**
- Under identical conditions no algorithm beats ERM by more than about one point. Average accuracy with training-domain validation: ERM 67.0, CORAL 67.2, Mixup 67.1. With leave-one-domain-out: ERM 63.8, MMD 64.7, MLDG 64.2. With the test-domain oracle: ERM 68.9, MMD 69.4 — [DomainBed, ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434)
- Recommendation: "A domain generalization algorithm should be responsible for specifying a model selection method"; results without a stated selection rule are not interpretable — [DomainBed, ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434)
- The authors suspect (without ablation) that ERM's strength comes from the larger architecture, strong augmentation and careful tuning — [DomainBed, ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434)
- Theory follow-up: Gouk, Bohdal, Li and Hospedales derive upper bounds for ERM and minimax lower bounds and conclude "it is not possible to significantly outperform ERM" in the DG settings they study, including standard covariate shift — [Gouk et al., arXiv 2202.00563](https://arxiv.org/abs/2202.00563)

**WILDS and WILDS 2.0**
- In the original WILDS study IRM and CORAL did not beat ERM on any dataset (as summarised by a clinical DG paper) — [Zhang et al., arXiv 2103.11163](https://arxiv.org/abs/2103.11163)
- WILDS 2.0 added unlabeled data to 8 of 10 datasets; domain-invariant, self-training and self-supervised methods using it were similar to or worse than ERM in many cases, and the authors call their success "limited". **[NOT ALLOWED HERE anyway: these methods need unlabeled target data]** — [Sagawa et al., arXiv 2112.05090](https://arxiv.org/abs/2112.05090)

**IRM / V-REx specifically**
- IRM can rely on a non-invariant feature more than ERM does, and this "is not a carefully-selected pathological example that would go away with more training environments" — [Kamath et al., arXiv 2101.01134](https://arxiv.org/abs/2101.01134)
- Sample complexity of IRM depends on number of environments, model complexity and penalty weight — [Ahuja et al., arXiv 2010.16412](https://arxiv.org/abs/2010.16412)
- "Improper selection of evaluation environments could give a false sense of invariance for IRM" — [Zhang et al., arXiv 2303.02343](https://arxiv.org/abs/2303.02343)
- With two environments, V-REx degrades more sharply than IRMv1 as the two environments' risks become similar (the variance signal vanishes) — [Pareto IRM, arXiv 2206.07766](https://arxiv.org/abs/2206.07766)

**TabReD (Rubachev et al., ICLR 2025) — industrial tabular data with time-based splits, the closest published analogue of "what transfers"**
- Time-based splits change method rankings versus random splits; score variance across seeds is larger on time-split test sets — [TabReD, arXiv 2406.19380](https://arxiv.org/html/2406.19380v4)
- Transfers to the later period: "Ensembling and Numerical Embeddings successfully transfer to TabReD". Does not transfer: "Better training recipes that leverage long pre-training on target datasets mostly do not transfer"; retrieval-based models (TabR, ModernNCA) lose their advantage; XGBoost's margin over MLPs "diminishes in correct evaluation setups", with the authors suggesting GBDTs exploit time-based leakage under random splits — [TabReD, arXiv 2406.19380](https://arxiv.org/html/2406.19380v4)
- Shift-robustness methods under temporal shift: DeepCORAL (timestamps bucketed into 9 domains) and DFR (last layer re-fitted on the latest 20% of training data) "do not improve upon the MLP baseline"; average ranks MLP 1.0, CORAL 1.4, DFR 1.4; CORAL is clearly worse on two datasets (Sberbank RMSE 0.2645 vs 0.2508; Weather 1.5591 vs 1.5470) — [TabReD, arXiv 2406.19380](https://arxiv.org/html/2406.19380v4)

**Limit-order-book models**
- LOBCAST benchmark of 15 deep LOB models: "all models exhibit a significant performance drop when exposed to new data" — [Prata et al., arXiv 2308.01915](https://arxiv.org/abs/2308.01915)

**Recipe with few periods (training-time only, allowed)**
- AdaRNN splits the training period into sub-periods with maximal distribution gap and matches RNN hidden-state distributions across them; the authors report 9.0% lower MSE on regression tasks versus prior methods (self-reported, 2021, no independent replication found) — [AdaRNN, arXiv 2108.04443](https://arxiv.org/abs/2108.04443)

### Inferences
- The team's empirical pattern (same-period improvements do not transfer; representation and recurrent-architecture improvements do) is the pattern these benchmarks report: algorithmic "robustness" add-ons are a wash, the base model recipe is what moves OOD numbers. Expected value of trying IRM / V-REx / group DRO / CORAL / DANN between the two labelled periods is low, and the evidence predicts noise-level effects with some regressions.
- One discrepancy with the team's experience: TabReD finds ensembling transfers, whereas the team found better teacher ensembles did not. A possible reconciliation (speculative): direct ensembling reduces variance, which helps in any period, whereas distilling a stronger same-period teacher mainly transfers same-period fit.
- With exactly two environments, penalty-based invariance is structurally weak: V-REx reduces to penalising the squared difference of two period risks, which is misleading when the periods have different irreducible noise (a quieter market has a different attainable loss), and IRM's penalty is estimated from two noisy gradients. Two periods are better spent on validation design (question 2) than on an invariance penalty.
- More pseudo-environments can be made by cutting the large train period into contiguous blocks (Wild-Time's construction), but the evidence above says to use these blocks for model selection, not for an invariance loss.

### Gaps
- Fishr: no DomainBed numbers or temporal-shift results were retrieved; I cannot say whether it differs from the other invariance methods.
- No DG benchmark was found on high-frequency financial sequence regression with a correlation metric; all conclusions are transferred from vision, text, clinical and tabular data.
- DANN specifically is not in Wild-Time's method list; its temporal-shift evidence comes only via DomainBed-style (non-temporal) benchmarks.

---

## 2. Model selection under shift: does in-distribution validation mislead, and how to build a validation metric that tracks an unseen later period?

### Takeaway
ID validation usually ranks models correctly in aggregate ("accuracy on the line"), but there are documented real-data cases where ID and OOD performance are inversely related, and under temporal shift a validation block that is closer in time to training than the test will be systematically optimistic, with different model families affected differently. The best-evidenced remedies are structural: validate across a time gap comparable to the train-to-test gap, validate in both temporal directions, and accept only changes whose benefit does not shrink as the gap grows.

### Cited Findings
- Accuracy on the line: OOD performance "is strongly correlated with in-distribution performance for a wide range of models and distribution shifts" — [Miller et al., arXiv 2107.04649](https://arxiv.org/abs/2107.04649)
- Failure of the line: "ID and OOD metrics can then vary independently and inversely to one another"; studies that select by ID performance "will necessarily miss the best-performing models"; the earlier positive-correlation findings may partly be an artefact of study design — [Teney et al., arXiv 2209.00613](https://arxiv.org/abs/2209.00613)
- Aggregation hides failures: subsets of standard OOD sets exist (sometimes over half of the set) on which higher ID accuracy predicts lower OOD accuracy — [Salaudeen et al., arXiv 2510.24884](https://arxiv.org/abs/2510.24884)
- Large-scale check (172 ID/OOD dataset pairs, 31k fine-tuned networks): ID and OOD accuracy tend to rise together but the relationship "is largely dataset-dependent" and "more nuanced and more complex than posited by previous, smaller scale studies" — [Wenzel et al., NeurIPS 2022](https://nips.cc/virtual/2022/poster/53190)
- DomainBed: the test-domain oracle beats training-domain validation by about 2 points for ERM (68.9 vs 67.0) and about 2.9 for group DRO, which is the size of what is lost to imperfect selection; training-domain validation beat leave-one-domain-out on average (ERM 67.0 vs 63.8), but the authors say this "does not mean that using a training domain validation set is the right way to tune hyperparameters" — [DomainBed, ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434)
- Conflict: the first version of the Hospedales-group paper ("Finding lost DG") argued that domain-wise cross-validation is a better selection objective than instance-wise, the opposite preference; its revised version no longer makes model-selection claims in the abstract — [arXiv 2202.00563v1](https://arxiv.org/pdf/2202.00563v1); contrast [DomainBed](https://ar5iv.labs.arxiv.org/html/2007.01434)
- Temporal-split design (Cai and Ye, ICML 2025), measured on TabReD:
  - Two distinct errors of the usual "train, then later validation, then later test" split: training lag (the most recent data is spent on validation instead of training) and validation bias (train-to-validation gap is smaller than train-to-test gap, so validation is optimistic) — [Cai and Ye, arXiv 2502.20260](https://arxiv.org/html/2502.20260v2)
  - Removing training lag gives +1.62% on average (ModernNCA +2.19%); removing validation bias gives +0.59% on average (TabM, an ensemble method, +0.83%, the most sensitive) — [Cai and Ye, arXiv 2502.20260](https://arxiv.org/html/2502.20260v2)
  - Their proposed split trains on the most recent data and takes validation from the opposite temporal direction, with a time interval matched to the test gap: +2.18% over the standard split, the same as a random split (+2.17%) but with far less instability (std up 16.69% vs 153.81% for random split) — [Cai and Ye, arXiv 2502.20260](https://arxiv.org/html/2502.20260v2)
- TabReD: time-based validation is "standard industry practice"; random splits "could present overly optimistic performance estimates" — [TabReD, arXiv 2406.19380](https://arxiv.org/html/2406.19380v4)
- Wild-Time tuned hyperparameters on ID held-out data (10% of each training timestamp) and none of its 13 methods closed the OOD gap — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- Finance practice: in a controlled synthetic study, combinatorial purged cross-validation had a lower probability of backtest overfitting and a higher deflated Sharpe statistic than walk-forward, which "exhibits notable shortcomings in false discovery prevention"; a single walk-forward path gives one out-of-sample estimate with unmeasured split variance — [Arian, Norouzi Mobarekeh and Seco, SSRN 4778909](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4778909); overview at [Wikipedia: Purged cross-validation](https://en.wikipedia.org/wiki/Purged_cross-validation)
- Practitioner evidence (Jane Street 2024 Kaggle, secondary notes on public write-ups): a two-fold time-series CV with 200-date validation windows "correlated well with the public LB", and one team additionally tested on the last 200 dates behind a 200-day gap to imitate the private period; one public-12th team fell to private 29th — [notes page](https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm); code at [github.com/evgeniavolkova/kagglejanestreet](https://github.com/evgeniavolkova/kagglejanestreet)

### Inferences
- With two labelled periods the literature supports a bidirectional cross-period judge: (a) train on "train", score on "valid" (forward); (b) train on "valid" plus the later part of "train", score on the earliest block of "train" across a gap (Cai and Ye's opposite-direction validation). A change is accepted only if it helps in both directions. The evidence that this tracks a third period is indirect (tabular data, gains of 0.6 to 2%).
- Gap-decay test (not from a paper, but follows from the validation-bias result): cut "train" into K contiguous blocks, train on early blocks, score on each later block, and plot the gain of a candidate change against the train-to-test gap. A gain that is flat in the gap behaves like a representation gain; a gain that shrinks with the gap is same-period fit and should not be expected on the hidden period. This would have flagged the team's non-transferring changes if they are of the second type.
- "Validation equivalence" can be approximated by reweighting the validation metric (not the training loss) toward what the test is believed to contain, for example up-weighting long quiet stretches. Reweighting an evaluation metric does not suffer from the deep-net importance-weighting problem in question 4, which concerns training.
- The inverse-line results warn specifically against the pooled view: a change can improve the pooled valid-period score while degrading the sub-population that grows in the test period. Reporting the metric per sub-regime and per quietness bucket next to the pooled number is the cheap safeguard.
- The oracle gap in DomainBed (about 2 points when the base accuracy is about 67) gives a scale for how much selection noise costs relative to algorithm differences (about 1 point): selection matters at least as much as the method.

### Gaps
- No study was found that validates "worst-period" selection specifically with only two periods; DomainBed's leave-one-domain-out result used 3 or more domains and was worse on average than pooled validation.
- No published evidence on which validation design best tracks a later period for sequence models on market data; the Jane Street and TabReD observations are the closest.
- The Cai and Ye result that reducing training lag is the largest single gain conflicts with the team's own observation that fine-tuning on the recent period did not transfer; the paper retrains from scratch on recent-inclusive data rather than fine-tuning, which may be the difference, but this is unresolved.

---

## 3. Time-series-specific shift handling and test-time adaptation with delayed labels

### Takeaway
Input-statistics normalisation (RevIN family) is cheap and streaming-compatible but its evidence is self-reported on long-horizon forecasting benchmarks and a 2026 ablation finds parts of RevIN redundant or harmful. For test-time adaptation with delayed labels, the most recent leakage-free audit (October 2026) finds that published methods gain at most 0.5% on four of five benchmarks, are sometimes significantly worse than the frozen model, and are matched or beaten by closed-form recursive least squares on the model's outputs; adapting the whole network at test time is the documented way to make things worse.

### Cited Findings

**Normalisation layers**
- Dish-TS reports gains over RevIN usually above 10% and up to 36% in univariate forecasting, attributing it to modelling the shift between input and output windows that RevIN ignores (self-reported) — [Dish-TS, arXiv 2302.14829](https://arxiv.org/abs/2302.14829)
- "On the Role of Reversible Instance Normalization" (March 2026): ablations show "several of its components are redundant or even detrimental"; the abstract separates temporal input shift, spatial input shift and conditional output shift — [Berthelier et al., arXiv 2603.11869](https://arxiv.org/abs/2603.11869)
- Later papers each claim to beat RevIN, Dish-TS and SAN (FAN: these miss evolving seasonal patterns; inner-instance normalisation: these miss shift inside one instance); all comparisons are by the proposing authors, and no independent head-to-head was found — [FAN, arXiv 2409.20371](https://arxiv.org/abs/2409.20371); [inner-instance normalisation, arXiv 2510.08657](https://arxiv.org/abs/2510.08657)
- DAIN (learned adaptive input normalisation, introduced on a limit-order-book dataset) is described as handling non-stationary and multimodal data — [DAIN, arXiv 1902.07892](https://arxiv.org/abs/1902.07892); contradicted in part by the bilinear input normalisation paper, which "could not achieve reasonable performances with DAIN" on FI-2010 with a TABL network because it "requires extensive tuning of three different learning rates" — [BIN, arXiv 2109.00983](https://arxiv.org/abs/2109.00983). An extension (EDAIN) reports gains on a large LOB benchmark — [EDAIN, arXiv 2310.14720](https://arxiv.org/abs/2310.14720)
- Practitioner note (Jane Street 2024, encoder-decoder GRU): signed log, Yeo-Johnson, quantile, EMA and other normalisation schemes "made little difference", with numerical stability as the main benefit — [notes page](https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm)

**Test-time adaptation with delayed labels — method papers**
- TAFAS (AAAI 2025): keeps the forecaster frozen and trains only small gated calibration modules on input and output, using partially observed and fully delayed ground truth. Reported MSE gains: 4.95% (iTransformer) and 5.20% (DLinear) at horizon 336; 5.76% and 6.30% at horizon 720 — [TAFAS, arXiv 2501.04970](https://arxiv.org/html/2501.04970v1)
- TAFAS ablation, the key risk number: adapting the whole forecaster instead of the calibration module makes ETTh1 MSE go from 0.786 (no adaptation) to 1.320, and Exchange from 0.844 to 0.979; adapting only the encoder (0.840) or all modules (0.832) is also worse than no adaptation on ETTh1, while the calibration module gives 0.704 — [TAFAS, arXiv 2501.04970](https://arxiv.org/html/2501.04970v1)
- PETSA (2025): same idea with small parameter-efficient calibration modules on input and output and a Huber + frequency + patch-structure loss; reports MSE competitive with or better than TAFAS — [PETSA, arXiv 2506.23424](https://arxiv.org/html/2506.23424v1)
- ELF (ICML 2025): leaves the model untouched; fits a linear forecaster online in closed form (Woodbury identity) and a weighter that mixes it with the model's output; runs on one CPU; authors report improvement in all their experiments — [ELF, arXiv 2502.12920](https://arxiv.org/abs/2502.12920)
- Proceed (KDD 2025): estimates drift between the latest labelled samples and the current test input and rescales parameters before predicting; reports 21.9% average error reduction over non-adapted models (TCN 42.3%, PatchTST 10.3%, iTransformer 12.9%) and 10.9% over online baselines — [Proceed, arXiv 2412.08435](https://arxiv.org/html/2412.08435v5)

**Test-time adaptation with delayed labels — audits and negative results**
- Delay matters a lot: using only delay-feasible feedback is worse than the leaky "immediate label" protocol by 107% on average; FSNet on ETTh2 at horizon 24 goes from MSE 0.687 to 3.079 (+348%); OneNet's gains "drastically diminish" and it becomes the worst method on ETTm1 and Traffic — [Proceed, arXiv 2412.08435](https://arxiv.org/html/2412.08435v5). OneNet's own appendix reports all methods degrade with delayed feedback and FSNet sometimes loses to a plain TCN at horizon 48 — [OneNet, arXiv 2309.12659](https://arxiv.org/abs/2309.12659)
- "Training on the Future: A Delay-Aware Audit of Test-Time Adaptation for Time-Series Forecasting" (8 October 2026, preprint): labels released only after a causal delay d of at least the horizon, enforced inside the released code of TAFAS, COSA, PETSA and DynaTTA on five benchmarks — [Fentazi et al., arXiv 2610.12232](https://arxiv.org/abs/2610.12232). Findings:
  - On four of five datasets the largest statistically significant gain of any published method over its frozen checkpoint is 0.5%, and on all four at least one method is significantly worse than frozen.
  - On ETTm1 every method helps, but a hyperparameter-free bank of recursive-least-squares filters (56 microseconds per step) beats three of four; only DynaTTA beats it, at about 2,500 times the cost. An ELF-style linear corrector beats all four.
  - Leaky next-step updates inflate apparent gains of simple adapters by up to 110%.
  - On ETTh2, longer label delays make every adapter that differs from frozen significantly harmful.
  - The backbone training recipe changes frozen online error by up to 25 times, more than any adaptation effect measured (paraphrase of the abstract).
- Label delay in online continual learning (NeurIPS 2024): accuracy of the naive learner falls monotonically with delay (CLOC: 20.2% at no delay to 11.7% at delay 100), and none of the tested self-supervised, semi-supervised or test-time-adaptation methods beats the naive approach; a rehearsal rule that replays labelled samples most similar to the newest unlabeled data is the least affected — [Csaba et al., arXiv 2312.00923](https://arxiv.org/abs/2312.00923)
- Information leakage in the standard online-forecasting protocol and a fast/slow dual-stream fix — [DSOF, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/46e624c244cff669223d488defd4e835-Abstract-Conference.html); the same criticism in [D3A, arXiv 2403.14949](https://arxiv.org/abs/2403.14949)

**Label-free adaptation (TENT style)**
- TTAB (ICML 2023): hyperparameter choice for test-time adaptation "is exceedingly difficult due to online batch dependency", common choices can be detrimental, effectiveness "varies greatly depending on the quality of the model being adapted", and no method handles all shift types — [Zhao et al., arXiv 2306.03536](https://arxiv.org/abs/2306.03536)
- TENT "suffers from severe performance degeneration when the batch size is small"; with very small batches, starting from the source normalisation statistics is better than re-estimating — [DELTA, arXiv 2301.13018](https://arxiv.org/abs/2301.13018); batch-size sensitivity confirmed between 1 and 16 in [online TTA survey, arXiv 2310.20199](https://arxiv.org/abs/2310.20199)

**Practitioner evidence on online updates of recurrent models with labels (Jane Street 2024; secondary notes on Kaggle write-ups, numbers unverified against the originals)**
- Public-6th GRU solution: one gradient step per newly labelled day at learning rate 0.0003, loss on the main target only; reported gain +0.008 CV. For an MLP, offline score was higher than the GRU's but online score lower — [notes page](https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm)
- Public-17th transformer: a single update on the latest day "barely helped"; training each day on the last 7 days for 7 epochs at 1e-4 (training rate was 1e-3) worked; creating a fresh optimizer each day gave about +0.001. Another team lowered Adam's betas so its memory was 2 to 5 days — [notes page](https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm)
- **[NOT ALLOWED HERE as implemented]**: these updates accumulate across days, i.e. across what would be independent test sequences in the team's setting. Only the within-sequence analogue is permitted.

### Inferences
- The consistent result across TAFAS's ablation, ELF and the October 2026 audit is that the safe and effective form of delayed-label adaptation is low-dimensional and acts on the output of a frozen model (affine or linear correction, recursive least squares with forgetting), not on recurrent weights. This is **[WITHIN-SEQUENCE OK]** if the corrector state is reset at each sequence start.
- The team's setting is more favourable than the forecasting benchmarks in one respect: labels are short-horizon and reconstructable after a short delay inside a 20,000-row sequence, so thousands of labelled rows accumulate within the sequence and the "delay at least the horizon" penalty is small. It is less favourable in another: the signal-to-noise ratio of the target is very low, so a per-sequence estimate of anything beyond one or two parameters will be dominated by noise. Shrinking the online estimate toward the training-period prior (start at slope 1, offset 0, with a prior weight worth several thousand rows) is the obvious guard; this is speculation, not measured.
- Because the metric is pooled over sequences and Pearson is invariant to one global affine map but not to per-sequence ones, a per-sequence output rescale changes the pooled score only through between-sequence calibration differences. The ceiling of this lever can be measured offline before building anything: on the valid period, fit the |y|-weighted regression slope of y on the prediction per sequence, rescale each sequence by its own (oracle) slope, and recompute the pooled metric. If the oracle gain is negligible, online output calibration cannot help.
- Label-free adaptation that is safe in streaming form is limited to causal running input statistics inside the sequence (online normalisation). Entropy-minimisation TENT has no direct regression analogue and its documented small-batch failures suggest avoiding it. Running statistics must restart per sequence. **[WITHIN-SEQUENCE OK]**
- For the measured input shift of 1 to 2.5 standard deviations in sequence-level feature means, per-sequence causal re-centring attacks exactly that component; but the practitioner note that normalisation variants "made little difference" for a GRU on market data, and the RevIN ablation, suggest the gain may be small if the recurrent model already tracks levels. Removing level information can also delete signal (a quiet regime is itself informative), so the level should be kept as an extra input rather than discarded (speculative).
- The audit's remark that backbone recipe changes dwarf adaptation effects is the same message as question 1: effort is better spent on the frozen model.

### Gaps
- No leakage-free evaluation of delayed-label adaptation was found for recurrent models on order-book or tick data, nor for correlation metrics; all benchmark numbers are MSE on ETT / Weather / Electricity / Traffic-style data with horizons of 24 to 720 steps.
- The Fentazi et al. audit is a one-month-old preprint, not peer reviewed; numbers are from its abstract.
- Non-stationary Transformers and SAN: nothing beyond second-hand descriptions was retrieved; no effect sizes to report.
- The Jane Street "+0.008 CV" figure comes from a personal notes page; the base score it is relative to was not given, and the original write-up could not be fetched.
- No evidence found on adapting batch-norm or layer-norm statistics inside small GRUs at test time.

---

## 4. Robust training under shift: SAM, SWA/SWAD, soups, WiSE-FT, early stopping, mixup for regression, importance weighting

### Takeaway
Weight averaging is the only member of this family with repeated positive evidence under distribution shift (SWAD about +1.6 points on DomainBed; DiWA; WiSE-FT), but on real temporal shift plain SWA is mixed (helps on one Wild-Time dataset, hurts on three). Importance weighting has little effect on unregularised deep networks trained to convergence, and mixup-type augmentation shows no consistent temporal-shift benefit.

### Cited Findings
- SWAD (dense stochastic weight averaging with the averaging window chosen by validation loss): +1.6 points average out-of-domain accuracy over five DomainBed benchmarks, and it combines with other DG methods — [SWAD, arXiv 2102.08604](https://arxiv.org/abs/2102.08604)
- Plain SWA on temporal shift: best on Yearbook (84.25 vs ERM 79.50), about equal on FMoW-Time, worse on MIMIC-Readmission (59.10 vs 61.33), MIMIC-Mortality (69.53 vs 72.89) and arXiv (44.36 vs 45.94) — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- DiWA: averaging weights of several independent fine-tuning runs improves DomainBed state of the art with no inference cost; their analysis says weight averaging succeeds when the variance term dominates, "which occurs when the marginal distribution changes at test time" — [DiWA, arXiv 2205.09739](https://arxiv.org/abs/2205.09739)
- WiSE-FT: interpolating weights of the pre-fine-tuning and fine-tuned models, (1 - a) * theta_before + a * theta_after, improves accuracy under distribution shift by 4 to 6 points on ImageNet-derived shifts while raising ID accuracy by 1.6 points, at no extra training or inference cost — [WiSE-FT, arXiv 2109.01903](https://arxiv.org/abs/2109.01903)
- SAM: theory gives an OOD generalisation bound based on sharpness — [arXiv 2412.05169](https://arxiv.org/abs/2412.05169); SWAD's authors report that among DG methods only flatness-aware ones improved consistently — [SWAD, arXiv 2102.08604](https://arxiv.org/abs/2102.08604)
- Early stopping: during fine-tuning, pretrained models show OOD performance above the usual ID/OOD trend ("effective robustness") that "vanishes at convergence" — [Andreassen et al., arXiv 2106.15831](https://arxiv.org/abs/2106.15831)
- C-Mixup (mix pairs with similar labels, for regression): authors report 6.56% ID, 4.76% task-generalisation and 5.82% OOD-robustness improvement over the best prior method on eleven datasets — [C-Mixup, arXiv 2210.05775](https://arxiv.org/abs/2210.05775); but in Wild-Time, mixup and LISA "did not show clear improvements over ERM" on temporal shift (LISA helped only on Yearbook) — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- Augmentation helps on some non-temporal shifts (WILDS Camelyon17: ERM with augmentation 82.0% vs 70.8%; figure taken from a secondary summary of the paper, not checked against its tables) — [WILDS 2.0, arXiv 2112.05090](https://arxiv.org/abs/2112.05090)
- Importance weighting in deep nets: it "impacts deep nets early in training" but "its effect diminishes over successive epochs" once the net can fit the training data; L2 regularisation and batch normalisation restore some effect, dropout does not; "our results call into question the standard application of importance weighting when applied to deep networks" — [Byrd and Lipton, arXiv 1812.03372](https://arxiv.org/abs/1812.03372)
- A long-pretraining recipe that helps on random-split tabular benchmarks mostly does not transfer to time-split evaluation; an augmentation-based recipe fell to 0.7453 ROC AUC from 0.8545 on one dataset — [TabReD, arXiv 2406.19380](https://arxiv.org/html/2406.19380v4)

### Inferences
- Weight averaging along one training trajectory (SWA / EMA of weights) is cheap, has no inference cost and fits small recurrent models; the evidence predicts a small, sign-uncertain effect on temporal shift (Wild-Time: one win, three losses). It should be judged on the cross-period metric, never on same-period validation, where it nearly always looks good.
- DiWA's condition (averaging helps when test-time change is mainly in the input marginal) matches the documented feature-mean shift here, which is a point in favour of trying uniform soups of several seeds started from one shared initial phase so they remain in one basin (speculative for GRUs trained from scratch; the evidence is for fine-tuned vision models).
- Byrd and Lipton's result does not strictly apply to low-signal regression where the model never interpolates the training data, so importance weighting toward the later period may retain an effect here; but density-ratio estimation toward the hidden test period is **[NOT ALLOWED HERE]** (needs test inputs), and weighting train toward valid optimises for the valid period, which the team has already seen not to transfer.
- The team's negative augmentation result is consistent with Wild-Time's mixup/LISA rows and TabReD's recipe result.
- Under-training as a robustness device is only evidenced for fine-tuning of large pretrained models; for from-scratch small GRUs there is no cited support.

### Gaps
- No empirical SAM result on real temporal shift or on recurrent models was found; the SAM evidence retrieved is theoretical or from vision DG.
- No study of SWA/SWAD or model soups on financial sequence regression was found.
- C-Mixup has not, to my knowledge from these searches, been independently evaluated on temporal shift.

---

## 5. Fine-tuning on a small recent period: when does it hurt out-of-period performance, and which regularisers help?

### Takeaway
Fine-tuning on the most recent slice reliably improves fit to that slice and can reduce performance on other periods; the documented mechanism is distortion of features that were not exercised by the small fine-tuning set. The remedies with measured benefit are structural rather than penalty-based: train the head first then fine-tune gently (LP-FT), interpolate weights with the pre-fine-tune model (WiSE-FT), or pull toward the starting point (L2-SP); EWC-style penalties did not beat plain fine-tuning on temporal benchmarks.

### Cited Findings
- Kumar et al. (ICLR 2022), across 10 distribution-shift datasets: full fine-tuning gets about 2% higher ID accuracy but about 7% lower OOD accuracy than training only the linear head; LP-FT (linear probe, then full fine-tune) is 1% better ID and 10% better OOD than full fine-tuning, and changes features 10 to 100 times less — [Kumar et al., arXiv 2202.10054](https://arxiv.org/abs/2202.10054)
- WiSE-FT recovers robustness after fine-tuning by weight interpolation (numbers in question 4) — [WiSE-FT, arXiv 2109.01903](https://arxiv.org/abs/2109.01903)
- L2-SP (penalise distance to the pre-fine-tune weights instead of to zero) consistently beats ordinary weight decay in transfer; adding Fisher-information weighting (the EWC ingredient) "does not improve accuracy on the target task" — [Li, Grandvalet and Davoine, arXiv 1802.01483](https://arxiv.org/abs/1802.01483)
- On temporal shift, sequential fine-tuning "tends to bias the trained model towards the last few timestamps", and EWC, SI and A-GEM score within about a point of plain fine-tuning on most Wild-Time datasets (for example FMoW 44.02 / 44.25 / 44.10 vs fine-tuning 44.25; arXiv 50.40 / 50.21 / 50.30 vs 50.31), with EWC ahead only on MIMIC-Readmission (66.40 vs 62.19) — [Wild-Time, ar5iv](https://ar5iv.labs.arxiv.org/html/2211.14238)
- Last-layer retraining on the latest 20% of training data (DFR) does not improve over the base MLP on time-split tabular data — [TabReD, arXiv 2406.19380](https://arxiv.org/html/2406.19380v4)
- Fine-tuning robustness is highest part-way through and "vanishes at convergence" — [Andreassen et al., arXiv 2106.15831](https://arxiv.org/abs/2106.15831)
- Retraining from scratch with the most recent data included (removing "training lag") is the largest single improvement in the tabular temporal study, +1.62% on average — [Cai and Ye, arXiv 2502.20260](https://arxiv.org/html/2502.20260v2)
- Practitioners updating recurrent models on recent data use learning rates 3 to 10 times below the training rate (0.0003; 1e-4 vs 1e-3) — [notes page](https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm)

### Inferences
- The team's failed fine-tune on the recent period is the expected outcome under Kumar et al.'s mechanism: the small period only exercises part of feature space (a quieter market, a different regime mix), full fine-tuning moves the recurrent features to suit it, and the hidden period, which differs again, lands where features were distorted.
- A WiSE-FT sweep is nearly free once a fine-tuned checkpoint exists: evaluate interpolations a in {0, 0.25, 0.5, 0.75, 1} between the pre- and post-fine-tune weights. Its weakness here is selection: the only judge of a for a third period is the backward-direction or block-gap validation of question 2, since the recent period itself will always prefer a = 1.
- A recurrent analogue of LP-FT is to refit only the output head (and possibly input normalisation constants) on the recent period with recurrent weights frozen; TabReD's DFR result says even this may yield nothing, so the prior should be modest.
- Mixing the recent period into training from scratch (Cai and Ye) is a different intervention from fine-tuning and is the better-supported way of using recent data; whether it helps on a third period can only be judged if some other block is held out across a gap, since the recent period can no longer serve as the judge.
- Distillation from the pre-fine-tune model as a regulariser is a function-space version of L2-SP; I found no measurement of it against L2-SP under temporal shift.

### Gaps
- All LP-FT / WiSE-FT / L2-SP numbers come from large pretrained vision models; no evidence was found for small recurrent networks trained from scratch on one period and fine-tuned on a later one.
- No source was retrieved that measures distillation-from-previous-model or EWC as fine-tuning regularisers on financial data.
- No published rule for choosing the interpolation coefficient without target-period data.

---

## 6. Objectives for correlation metrics: Pearson / weighted Pearson / CCC versus MSE, batch effects, the optimal predictor under |y| weights, distributional heads, heteroscedastic pitfalls, pooled-metric effects

### Takeaway
Published evidence says optimising a correlation-type loss directly tends to improve the correlation metric relative to MSE, with two practical costs: a free output scale that differs between seeds, and dependence on batch composition; there is also an anecdote of the opposite outcome. I found no paper that derives the optimal predictor for a Pearson metric with outcome-dependent weights; the derivation is short (see Inferences) and says the target is the conditional mean under a |y|-tilted distribution, which equals the minimiser of |y|-weighted squared error and differs from the ordinary conditional mean only when the conditional distribution is asymmetric.

### Cited Findings

**Correlation losses versus MSE**
- CCC loss gave better CCC than MSE or MAE losses in multitask dimensional speech-emotion regression — [Atmaja and Akagi, arXiv 2003.10724](https://arxiv.org/abs/2003.10724)
- A lower MSE does not imply a higher CCC; for a given MSE there is a range of attainable CCC values; the authors propose CCC-inspired losses such as |MSE / covariance| — [Pandit and Schuller, arXiv 1902.05180](https://arxiv.org/abs/1902.05180)
- Adding a correlation term to an MSE-type loss, with stratified mini-batches so rare large targets appear in every batch, improved both error and correlation in highly imbalanced regression; "the MSE loss does not consider the correlation between predicted and actual values" — [CISIR, arXiv 2509.16339](https://arxiv.org/abs/2509.16339)
- Counter-anecdote (forum post, single user): training with mini-batch Pearson as the loss gave Pearson 0.6 where MSE training gave 0.7; the offered explanation is that correlation has no scale — [Cross Validated question 301659](https://stats.stackexchange.com/questions/301659/mse-as-a-proxy-to-pearsons-correlation-in-regression-problems)

**Weighted Pearson in a financial competition (G-Research Crypto Forecasting, metric = weighted Pearson)**
- A silver-medal solution (private rank 28) trained with "minibatch negative weighted Pearson correlation" as the loss. Noted problem: Pearson is scale-invariant, so models trained with different seeds produce predictions on very different scales, which "could be problematic for ensemble"; fix was a BatchNorm layer with affine=False on the model's predictions. Single-model CV 0.073 to 0.078, 12-model ensemble 0.089; public LB 0.0202 vs private 0.0159 — [Patrick Yam, slides](https://docs.google.com/presentation/d/110XGGTDAQlnfa5psJPEi4r1EyB15_fEH/htmlpresent); competition summary at [G-Research](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/)

**Tail-weighted correlation metrics (Numerai)**
- Numerai's CORR raises the target to the power 1.5 before computing Pearson on rank-normalised predictions, so "your score depends more on the tails" — [Numerai docs](https://docs.numer.ai/numerai-tournament/scoring/correlation-corr)
- Directly optimising correlation with differentiable ranking is in use; losses that focus on the extreme top/bottom predictions overfit more easily the narrower the tail (TB200 less stable than TB500) — [Numerai forum: differentiable Spearman](https://forum.numer.ai/t/differentiable-spearman-in-pytorch-optimize-for-corr-directly/2287); [Numerai forum: TB scores](https://forum.numer.ai/t/optimizing-for-fnc-and-tb-scores/5132)

**Heteroscedastic heads**
- Gaussian negative log-likelihood training can produce poor but stable mean fits because points with high predicted variance get down-weighted gradients; beta-NLL (weight each point's loss by variance to the power beta, beta = 0.5 recommended in a secondary summary) improves RMSE and robustness to hyperparameters — [Seitzer et al., arXiv 2203.09168](https://arxiv.org/abs/2203.09168)

**Distributional (categorical) heads**
- Replacing MSE regression by cross-entropy over bins with Gaussian-smoothed targets (HL-Gauss, from Imani and White 2018) "substantially improves the performance, robustness, and scalability" of value regression in deep RL (about 30% better in one scaling experiment); benefits are attributed to robustness to noisy targets; the smoothing width needs tuning — [Farebrother et al., arXiv 2403.03950](https://arxiv.org/abs/2403.03950)

**Auxiliary targets**
- On the Jane Street task, auxiliary targets "can greatly boost both CV & LB"; one team's online updates used only the main target's loss — [notes page](https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm)

### Inferences
Assumed metric: weighted Pearson with weights w = |y|, weighted means subtracted, all rows pooled.

1. **Optimal predictor (derivation, not from a cited source).** A weighted Pearson with weights w(y) is the ordinary Pearson correlation between prediction and target under the tilted distribution Q with density proportional to w(y) times the data density. Among all functions of the inputs, correlation with the target is maximised by the conditional expectation, so the optimum is any positive affine map of
   f*(x) = E_Q[y | x] = E[ y·|y| | x ] / E[ |y| | x ].
   Consequences:
   - This is exactly the pointwise minimiser of the |y|-weighted squared error E[ |y| (y − f)² ]. So "MSE with sample weight |y|" is a per-sample surrogate whose optimum coincides with the metric's optimum, with no batch-statistic issues.
   - If the conditional distribution of y is symmetric around a small conditional mean m(x), then f*(x) ≈ 2·m(x) to first order, for any noise shape and any noise scale. In that case the plain MSE-optimal predictor is already metric-optimal and the weights buy nothing asymptotically.
   - The two differ when conditional asymmetry is predictable: f*(x) ≈ 2·m(x) + E[e·|e| | x] / E[|e| | x], with e = y − m(x). The metric rewards predicting which side the large moves will be on, even when the conditional mean is zero.
   - Synthetic check (2 million rows, my own simulation, not data from the task): with zero-mean noise whose skew depends on a feature, the ordinary conditional mean scored weighted Pearson 0.067 and the tilted mean 0.223; the unweighted Pearson ranked them the other way (0.049 vs 0.015). With symmetric heavy-tailed noise the conditional mean was optimal as predicted. The size of the effect on real data depends entirely on how predictable the conditional skew is, which is unknown; the |y|-weighted loss also has much higher gradient variance (cubic in the target), so a finite-sample loss of efficiency is likely and could outweigh the asymptotic gain.
2. **Readout for a categorical head.** With bin centres c_k and predicted probabilities p_k, the metric-matched readout is sum_k p_k·c_k·|c_k| / sum_k p_k·|c_k| instead of the mean sum_k p_k·c_k. This uses the predicted distribution's asymmetry and costs nothing at inference. It only helps if the head's tail probabilities are reliable, which the HL-Gauss smoothing width and tail-bin layout control (speculative as to net benefit).
3. **Pooled metric with heterogeneous groups.** Because the optimum is pointwise, the optimal pooled predictor needs no group-specific rescaling provided the model is calibrated in each group, meaning the |y|-weighted regression of y on the prediction has the same slope and intercept in every instrument/regime. Any group-dependent mis-scaling lowers the pooled score even though it leaves each within-group correlation unchanged. Synthetic check (four groups with different volatility and predictability): mis-scaling the extreme groups by factors of 2 and 0.5 cost 6 to 11% of the pooled weighted Pearson; standardising predictions by per-group volatility cost about 18%.
   - Practical diagnostic: per group and per quietness bucket, fit the |y|-weighted slope and intercept of y on the prediction on cross-period validation. Unequal slopes are free pooled-metric gain (rescale by group); slopes that differ between the train and valid periods identify calibration that is drifting with the period, the part a within-sequence output corrector (question 3) could address.
   - Under |y| weights the pooled numerator and denominator are dominated by groups and stretches with large moves. A test period with more long quiet stretches has fewer high-weight rows, so the score there is decided by the active stretches and is noisier; over-scaled predictions in quiet stretches add prediction variance without covariance, so predictions should shrink when predictability is low.
4. **Batch-level Pearson loss.** The loss is a ratio of batch statistics, so (a) its gradient is a biased and noisy estimate of the pooled-metric gradient and (b) it only sees within-batch structure. Synthetic check at true correlation 0.08: the batch correlation's standard deviation was 0.26 at batch 16, 0.13 at 64, 0.062 at 256, 0.032 at 1,024 and 0.016 at 4,096 (about 1/sqrt(batch)); bias was small (0.073 at batch 16). At correlations of this size the per-batch value is mostly noise below roughly a thousand effective independent rows, and with |y| weights the effective sample size is smaller still.
   - If each batch holds rows from one sequence or one regime, a batch Pearson loss optimises within-group correlation and leaves the between-group scale and offset unconstrained, which is exactly what the pooled metric penalises (point 3). Mixing regimes and sequences in every batch, or adding a small scale-anchoring term (plain or |y|-weighted MSE), addresses this; the scale drift across seeds seen in the G-Research solution is the same phenomenon.
   - The combination "|y|-weighted MSE (anchors scale, per-sample, metric-consistent optimum) plus a batch weighted-Pearson term" is consistent with the cited findings (CISIR, CCC literature) but its benefit over either alone is untested here.
5. **Heteroscedastic heads.** Seitzer et al.'s failure mode is acute in this setting: a Gaussian NLL head will learn large variance for volatile stretches and thereby down-weight exactly the rows that carry the metric's weight (large |y|). If a variance head is used at all, beta-NLL with beta near 1 (which restores MSE-like gradients for the mean) or a stop-gradient between the variance and mean branches avoids training the mean on the wrong weighting. A predicted scale is still useful as an input to the tilted readout in point 2.
6. **Shift-robustness of the objective (speculative).** A loss whose optimum depends on conditional tail asymmetry is fitted from the rarest rows and may be less stable across periods than the conditional mean; the Numerai observation that narrower-tail objectives overfit more easily points the same way. Any metric-matched objective should therefore be judged on the cross-period validation of question 2, not on same-period data.

### Gaps
- No published derivation or empirical study was found of the optimal predictor for Pearson with outcome-dependent weights; points 1 to 3 are my derivation plus a synthetic check and have not been validated on the task's data.
- No controlled study varying batch size for Pearson or CCC losses was found; the only numeric guidance retrieved came from an aggregator site and is not cited here. Point 4's numbers are from my simulation.
- Top solutions of the two Pearson-metric financial competitions (Ubiquant, G-Research first to third place) could not be retrieved; the only verified loss choice is one rank-28 solution.
- No results for the DRW 2025 Pearson-metric competition were found.
- No evidence was found on distributional heads for low signal-to-noise financial regression with a correlation metric; the HL-Gauss evidence is from reinforcement learning.
- No source addresses per-group calibration under a global correlation metric directly; point 3 rests on the derivation.
