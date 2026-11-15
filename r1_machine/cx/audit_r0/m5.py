"""Where does the unexplained weighted variance of r0 sit?  honest pair (STQU s96+s197, trained readout) on V2 scored rows."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
np.set_printoptions(linewidth=250, precision=3, suppress=True)
A = "/workspace/cx/audit_r0/"
IDX = np.load(A + "IDX_STQU_s96.npy"); R = np.load(A + "rows_r0.npz"); PP = np.load(A + "pair_preds.npz"); AG = age_all()
v2 = np.isin(IDX[:, 0], V2); y = np.clip(R["y"].astype(np.float64), -2, 2)[v2]; p = np.clip(PP["tr"].astype(np.float64), -2, 2)[v2]; ex = R["ex"][v2]; ok = R["ok"][v2]
age = np.array([AG[s][r] for s, r in IDX[v2][::1]]) if False else None
seq = IDX[v2, 0]; row = IDX[v2, 1]; age = np.zeros(len(seq), np.int64)
for s in np.unique(seq):
    i = seq == s; age[i] = np.asarray(AG[s])[row[i]]
U = 0.12543313
def wstats(yk, pk, msk=None):
    w = np.abs(yk); my = (w * yk).sum() / w.sum(); mp = (w * pk).sum() / w.sum(); cyp = (w * (yk - my) * (pk - mp)).sum(); vy = (w * (yk - my) ** 2).sum(); vp = (w * (pk - mp) ** 2).sum()
    return cyp / np.sqrt(vy * vp), my, mp, cyp / vp
for k in (0, 1):
    yk = y[:, k]; pk = p[:, k]; w = np.abs(yk); c, my, mp, beta = wstats(yk, pk); res = (yk - my) - beta * (pk - mp); sse = (w * res ** 2).sum(); vy = (w * (yk - my) ** 2).sum()
    print("target %d: corr %.4f  R2 %.4f  slope(y on p) %.3f  weighted mean y %.3f p %.3f" % (k, c, 1 - sse / vy, beta, my, mp))
    u = np.rint(yk / U).astype(int); u = np.clip(u, -16, 16)
    print("   class(units) | weight%% | mean pred | sd pred | share of residual SSE%% | share of total var%%")
    groups = [("-16", u == -16), ("-15..-12", (u >= -15) & (u <= -12)), ("-11..-8", (u >= -11) & (u <= -8)), ("-7..-4", (u >= -7) & (u <= -4)), ("-3..-1", (u >= -3) & (u <= -1)), ("+1..+3", (u >= 1) & (u <= 3)), ("+4..+7", (u >= 4) & (u <= 7)), ("+8..+11", (u >= 8) & (u <= 11)), ("+12..+15", (u >= 12) & (u <= 15)), ("+16(clip)", u == 16)]
    for nm, g in groups:
        print("   %-10s %6.2f   %+.3f (true %+.3f)  %.3f   %6.2f   %6.2f" % (nm, 100 * w[g].sum() / w.sum(), (w[g] * pk[g]).sum() / w[g].sum(), (w[g] * yk[g]).sum() / w[g].sum(), np.sqrt((w[g] * (pk[g] - (w[g] * pk[g]).sum() / w[g].sum()) ** 2).sum() / w[g].sum()), 100 * (w[g] * res[g] ** 2).sum() / sse, 100 * (w[g] * (yk[g] - my) ** 2).sum() / vy))
    # sign structure: positive vs negative label rows
    pos = yk > 0
    print("   P(sign(p) == sign(y)) weighted: %.4f ; weight on y>0 rows %.3f ; AUC-like: mean p | y>0 %+.3f, | y<0 %+.3f" % ((w * (np.sign(pk) == np.sign(yk))).sum() / w.sum(), w[pos].sum() / w.sum(), (w[pos] * pk[pos]).sum() / w[pos].sum(), (w[~pos] * pk[~pos]).sum() / w[~pos].sum()))
    # oracle experiments: what if the SIGN were known / what if |y| were known given the model's sign
    for nm, q in (("oracle sign x model |p|", np.sign(yk) * np.abs(pk)), ("model sign x oracle |y|", np.sign(pk) * np.abs(yk)), ("oracle 'big move' (|y|>=1) flag: p * 1.5 if big else p * .6", pk * np.where(np.abs(yk) >= 1, 1.5, 0.6))):
        print("     %-60s corr %.4f" % (nm, wstats(yk, q)[0]))
# by exact spread and age: local correlation, weight
yy = y; ww = np.abs(y)
def sc(m): return 0.5 * (wstats(y[m, 0], p[m, 0])[0] + wstats(y[m, 1], p[m, 1])[0])
print("\nby exact spread (ticks): share of weight, local corr")
for s_ in range(1, 7):
    m = ok & (np.clip(ex, 1, 6) == s_); print("   spread %d%s: weight %.3f  corr %.4f" % (s_, "+" if s_ == 6 else "", ww[m].sum() / ww[ok].sum(), sc(m)))
print("by rows since the last i0 quote change (finer than the 5 cells):")
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 300), (300, 10 ** 9)):
    m = (age >= lo) & (age < hi); print("   age %4d-%-6s weight %.3f  rows %.3f  corr %.4f" % (lo, str(hi) if hi < 10 ** 8 else "inf", ww[m].sum() / ww.sum(), m.mean(), sc(m)))
# touch vs run rows (touch: y0 + y1 = -spread)
tch = ok & (np.abs((yy[:, 0] + yy[:, 1]) / U + ex) < 0.3); clipd = (np.abs(yy) >= 1.999).any(1)
print("touch rows (t0 + t1 = -spread): share of rows %.3f, of weight %.3f, corr %.4f ; other (run or clipped) rows: weight %.3f corr %.4f ; rows with a clipped label: weight %.3f corr %.4f" % (tch[ok].mean(), ww[tch].sum() / ww[ok].sum(), sc(tch), ww[ok & ~tch].sum() / ww[ok].sum(), sc(ok & ~tch), ww[clipd].sum() / ww.sum(), sc(clipd)))
