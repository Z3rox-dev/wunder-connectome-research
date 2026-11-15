Hi! We're team GiovanniB (public LB 0.66830, #31) in the Alfa Connectome challenge. We'd like to explore a team merge before the Nov 1 23:59 UTC deadline.

Why we think a merge could pay off: our models are many seeds / variants of one family (stateful minGRU students distilled from an early-stopped ensemble), so they are ~99.7% correlated with each other and extra seeds add nothing. We measured that the remaining headroom for our model class alone is about +0.001. A system built by a different pipeline should add genuinely independent errors.

What we can offer:
- A compact package (2.7 MB) that runs in about 30 min of the 60-min site budget on 1 CPU core (C kernel, AVX2, no GPU), so there is room for a second system in the same submission.
- Predictions are averaged row by row, so the combination needs only a (t0, t1) output per row from each side.
- Regime routing from the first 99 rows (4 tick-size regimes), validated locally.

What we'd need from you: a system that scores at least ~0.668 public, runs in ~25-30 min on the site, and ideally uses a different model family or training signal than a GRU.

Merge budget rule from the rules page: the combined submissions of all members must not exceed 5 x days since start, so please check your submission count.

If this interests you, reply with your public score and rough runtime, and we can exchange ZIPs privately and test the blend on the validation set before deciding.

---
(Internal note, not for the partner) Value of a partner by score s2 (our scale, ours = 0.6937) and prediction correlation c with ours, non-negative blend weights:
 s2=.660: c.90 +.0048, c.93 +.0012, c.95+ 0 | s2=.670: +.0079, +.0033, +.0009, 0, 0 | s2=.680: +.0117, +.0065, +.0032, +.0006, 0 | s2=.690: +.0162, +.0107, +.0071, +.0036, +.0019 (c = .90/.93/.95/.97/.98).
Ask the partner for corr(their preds, ours) on a validation slice: that number decides.
