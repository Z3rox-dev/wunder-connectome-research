"""r0: cold-start by row position, per-sequence amplitude persistence, train vs valid label/mask statistics, hidden-state linear probes of exact quantities."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
np.set_printoptions(linewidth=250, precision=3, suppress=True)
A = "/workspace/cx/audit_r0/"
IDX = np.load(A + "IDX_STQU_s96.npy"); R = np.load(A + "rows_r0.npz"); PP = np.load(A + "pair_preds.npz")
v2 = np.isin(IDX[:, 0], V2); y = np.clip(R["y"].astype(np.float64), -2, 2); p = np.clip(PP["tr"].astype(np.float64), -2, 2); seq = IDX[:, 0]; row = IDX[:, 1]
def wst(yk, pk):
    w = np.abs(yk); my = (w * yk).sum() / w.sum(); mp = (w * pk).sum() / w.sum(); cyp = (w * (yk - my) * (pk - mp)).sum(); vy = (w * (yk - my) ** 2).sum(); vp = (w * (pk - mp) ** 2).sum()
    return cyp / np.sqrt(vy * vp), cyp / vp
def sc(m): return 0.5 * (wst(y[m, 0], p[m, 0])[0] + wst(y[m, 1], p[m, 1])[0])
print("== T10 cold start: local corr by row position in the sequence (V2 r0, honest pair)")
ww = np.abs(y).sum(1)
for lo, hi in ((99, 200), (200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 6400), (6400, 12800), (12800, 20000)):
    m = v2 & (row >= lo) & (row < hi); print("   rows %5d-%5d  weight share %.4f  corr %.4f  slope %.3f" % (lo, hi, ww[m].sum() / ww[v2].sum(), sc(m), wst(y[m, 0], p[m, 0])[1]))
print("== T4 per-sequence amplitude (slope of y on p, |y|-weighted, both targets pooled), first half vs second half of each V2 sequence's scored rows")
s1 = []; s2 = []; sl = []; wt = []
for s in np.unique(seq[v2]):
    i = np.flatnonzero(seq == s); h = len(i) // 2
    if h < 300: continue
    def slope(ii):
        yy = y[ii].ravel(); pp = p[ii].ravel(); w = np.abs(yy); return (w * yy * pp).sum() / (w * pp * pp).sum()
    s1.append(slope(i[:h])); s2.append(slope(i[h:])); sl.append(slope(i)); wt.append(ww[i].sum())
s1 = np.array(s1); s2 = np.array(s2); sl = np.array(sl); wt = np.array(wt)
print("   sequences %d: slope mean %.3f sd %.3f (10%%-90%%: %.3f-%.3f); corr(first-half slope, second-half slope) = %.3f ; Spearman %.3f" % (len(sl), sl.mean(), sl.std(), np.percentile(sl, 10), np.percentile(sl, 90), np.corrcoef(s1, s2)[0, 1], np.corrcoef(np.argsort(np.argsort(s1)), np.argsort(np.argsort(s2)))[0, 1]))
# ceiling of a per-sequence amplitude oracle: rescale p by the sequence's own slope
po = p.copy(); mp_ = {}
for s in np.unique(seq[v2]):
    i = seq == s; yy = y[i].ravel(); pp = p[i].ravel(); w = np.abs(yy); po[i] = p[i] * ((w * yy * pp).sum() / (w * pp * pp).sum())
print("   oracle per-sequence amplitude (non causal ceiling): corr %.4f -> %.4f" % (sc(v2), 0.5 * (wst(y[v2, 0], po[v2, 0])[0] + wst(y[v2, 1], po[v2, 1])[0])))
# per-sequence mean |y| on scored rows vs mean |p|: does the model know the sequence's scale?
ay = []; ap = []; c16 = []; pc16 = []
for s in np.unique(seq[v2]):
    i = seq == s
    if i.sum() < 300: continue
    ay.append(np.abs(y[i]).mean()); ap.append(np.abs(p[i]).mean()); c16.append((np.abs(y[i]) >= 1.999).mean())
ay = np.array(ay); ap = np.array(ap); c16 = np.array(c16)
print("   per sequence: mean|y| scored: mean %.3f sd %.3f (min %.3f max %.3f); corr(mean|y|, mean|p|) = %.3f ; share of clipped labels per sequence: mean %.3f sd %.3f, 10%%-90%% %.3f-%.3f" % (ay.mean(), ay.std(), ay.min(), ay.max(), np.corrcoef(ay, ap)[0, 1], c16.mean(), c16.std(), np.percentile(c16, 10), np.percentile(c16, 90)))
print("== T7/T8 train vs valid r0: labels on all rows and mask weights")
tu = np.load(D + "train_unit.npy"); TR = np.argmin(np.abs(tu[:, None] - UN[None]), 1); TY = np.load(D + "train_y.npy", mmap_mode="r"); PM = np.load(D + "train_pm.npy", mmap_mode="r")
Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r")
def lab(yy): yy = np.clip(yy, -2, 2); return np.abs(yy).mean(), (np.abs(yy) >= 1.999).mean(), (yy == 0).mean()
tr = np.flatnonzero(TR == 0)[::5][:200]; a = []; pmm = []; pmw = []; cw = []
for s in tr:
    yy = np.asarray(TY[s][WARM:]).astype(np.float32); pm = np.asarray(PM[s][WARM:]).astype(np.float32); a.append(lab(yy)); pmm.append(pm.mean()); w = np.abs(np.clip(yy, -2, 2)) * pm[:, None]; pmw.append(w.sum() / max(pm.sum() * 2, 1e-9)); cw.append((w * (np.abs(yy) >= 1.999)).sum() / max(w.sum(), 1e-9))
a = np.array(a); print("   TRAIN r0 (200 seqs): all rows mean|y| %.3f, P(|y|=2) %.3f, P(y=0) %.3f ; mean predicted P(scored) %.4f ; pm-weighted mean|y| %.3f ; weight share on clipped labels (pm-weighted) %.3f" % (a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), np.mean(pmm), np.mean(pmw), np.mean(cw)))
va = np.flatnonzero(RV == 0)[::2][:200]; a = []; pmm = []; pmw = []; cw = []
for s in va:
    yy = np.asarray(Y[s][WARM:]).astype(np.float32); m = np.asarray(M[s][WARM:]).astype(np.float32); a.append(lab(yy)); pmm.append(m.mean()); w = np.abs(np.clip(yy, -2, 2)) * m[:, None]; pmw.append(w.sum() / max(m.sum() * 2, 1e-9)); cw.append((w * (np.abs(yy) >= 1.999)).sum() / max(w.sum(), 1e-9))
a = np.array(a); print("   VALID r0 (200 seqs): all rows mean|y| %.3f, P(|y|=2) %.3f, P(y=0) %.3f ; true scored share %.4f ; mask-weighted mean|y| %.3f ; weight share on clipped labels %.3f" % (a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), np.mean(pmm), np.mean(pmw), np.mean(cw)))
print("== T3 linear probes: hidden state of STQU_s96 (192) -> exact quantities at scored rows (fit on V1 rows, R2 on V2 rows)")
HO = np.load(A + "HO_STQU_s96.npy", mmap_mode="r")
d = np.load("/dev/shm/lvl/r0.npz"); key = d["seq"].astype(np.int64) * 20000 + d["row"]; mykey = seq.astype(np.int64) * 20000 + row
o = np.argsort(key); pos = np.searchsorted(key[o], mykey); assert (key[o][pos] == mykey).all(); al = o[pos]
F = d["F"][al]; FN = [str(n) for n in d["names"]]
dl = np.load("/dev/shm/lvl/r0_ld.npz"); FL = dl["F"][al]; FLN = [str(n) for n in dl["names"]]
rng = np.random.RandomState(0); tr_i = np.flatnonzero(~v2); tr_i = tr_i[rng.permutation(len(tr_i))[:150000]]; te_i = np.flatnonzero(v2); te_i = te_i[rng.permutation(len(te_i))[:150000]]
Htr = np.asarray(HO[np.sort(tr_i)]).astype(np.float64); Hte = np.asarray(HO[np.sort(te_i)]).astype(np.float64); tr_i = np.sort(tr_i); te_i = np.sort(te_i)
mu = Htr.mean(0); sd = Htr.std(0) + 1e-6; Htr = np.c_[(Htr - mu) / sd, np.ones(len(Htr))]; Hte = np.c_[(Hte - mu) / sd, np.ones(len(Hte))]
G = Htr.T @ Htr + 10.0 * np.eye(Htr.shape[1]); Gi = np.linalg.inv(G)
def probe(t_tr, t_te):
    b = Gi @ (Htr.T @ t_tr); pr = Hte @ b; return 1 - ((t_te - pr) ** 2).sum() / ((t_te - t_te.mean()) ** 2).sum()
want = ["spread", "age", "lvb", "lva", "imb", "ep_e1", "ep_n1", "ep_trimb0", "ep_trimb1", "ep_dep", "mv1", "mv2", "net8", "net32", "lo20", "hi20", "lo100", "hi100", "loall", "hiall", "mlogdur", "nstay", "b_vis", "since_q"]
out = []
for n in want:
    j = FN.index(n); out.append((n, probe(F[tr_i, j].astype(np.float64), F[te_i, j].astype(np.float64))))
print("   " + "  ".join("%s %.2f" % (n, r) for n, r in out))
out = []
for j, n in enumerate(FLN): out.append((n, probe(FL[tr_i, j].astype(np.float64), FL[te_i, j].astype(np.float64))))
print("   lead features: " + "  ".join("%s %.2f" % (n, r) for n, r in out))
# exact spread classes and the label itself for reference
ex = R["ex"].astype(np.float64); print("   exact spread (my decode) R2 %.3f ; labels: y0 R2 %.3f y1 R2 %.3f ; |y0| R2 %.3f ; clipped-flag R2 %.3f" % (probe(np.clip(ex[tr_i], 1, 8), np.clip(ex[te_i], 1, 8)), probe(y[tr_i, 0], y[te_i, 0]), probe(y[tr_i, 1], y[te_i, 1]), probe(np.abs(y[tr_i, 0]), np.abs(y[te_i, 0])), probe((np.abs(y[tr_i]) >= 1.999).any(1).astype(float), (np.abs(y[te_i]) >= 1.999).any(1).astype(float))))
