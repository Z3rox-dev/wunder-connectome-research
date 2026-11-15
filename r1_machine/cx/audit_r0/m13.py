"""r0 honest V2: where is the WorldLOB student better than the minGRU pair?  local correlation by fine age cells, by exact spread, by label class."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
A = "/workspace/cx/audit_r0/"
IDX = np.load(A + "IDX_STQU_s96.npy"); v2 = np.isin(IDX[:, 0], V2); seq = IDX[v2, 0]; row = IDX[v2, 1]; AG = age_all(); Y = np.load(D + "valid_y.npy", mmap_mode="r"); R = np.load(A + "rows_r0.npz"); ex = R["ex"][v2]; ok = R["ok"][v2]
names = ["STQU_s96", "STQU_s197", "STW5T_s96_amp", "STW2C_s96", "STW4MT_s96", "CT4F"]
P = {n: np.zeros((len(seq), 2)) for n in names}; y = np.zeros((len(seq), 2)); age = np.zeros(len(seq)); mm = {n: np.load(PRED + n + ".npy", mmap_mode="r") for n in names}
for s in np.unique(seq):
    i = seq == s; r = row[i]; y[i] = np.asarray(Y[s])[r]; age[i] = np.asarray(AG[s])[r]
    for n in names: P[n][i] = np.asarray(mm[n][s])[r].astype(np.float64)
y = np.clip(y, -2, 2)
def wc(yk, pk):
    w = np.abs(yk); my = (w * yk).sum() / w.sum(); mp = (w * pk).sum() / w.sum(); return (w * (yk - my) * (pk - mp)).sum() / np.sqrt((w * (yk - my) ** 2).sum() * (w * (pk - mp) ** 2).sum())
def sc(q, m): q = np.clip(q, -2, 2); return 0.5 * (wc(y[m, 0], q[m, 0]) + wc(y[m, 1], q[m, 1]))
pair = 0.5 * (P["STQU_s96"] + P["STQU_s197"]); wl = P["STW5T_s96_amp"]; mix = 0.5 * pair + 0.5 * wl; ww = np.abs(y).sum(1)
print("%-14s %7s | %7s %7s %7s %7s | %7s %7s | corr(pair, WL5)" % ("age (rows)", "weight", "pair", "WL5", "WL2C", "WL4-mG", "mix.5", "CT4F"))
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 300), (300, 1e9)):
    m = (age >= lo) & (age < hi)
    print("%4d-%-9s %7.3f | %7.4f %7.4f %7.4f %7.4f | %7.4f %7.4f | %.4f" % (lo, "inf" if hi > 1e8 else str(int(hi)), ww[m].sum() / ww.sum(), sc(pair, m), sc(wl, m), sc(P["STW2C_s96"], m), sc(P["STW4MT_s96"], m), sc(mix, m), sc(P["CT4F"], m), np.corrcoef(pair[m].ravel(), wl[m].ravel())[0, 1]))
print("\nfresh rows only (age < 100): by exact spread")
fr = age < 100
for s_ in range(1, 7):
    m = fr & ok & (np.clip(ex, 1, 6) == s_); print("  spread %d%s  weight %.3f | pair %.4f  WL5 %.4f  mix %.4f  (mix - pair %+.4f)" % (s_, "+" if s_ == 6 else " ", ww[m].sum() / ww[fr].sum(), sc(pair, m), sc(wl, m), sc(mix, m), sc(mix, m) - sc(pair, m)))
print("fresh rows: mean prediction by label class (target 0), pair vs WL5 vs mix; and rms error contribution")
U = 0.12543313; u = np.clip(np.rint(y[:, 0] / U), -16, 16)
for nm, g in (("-16", u == -16), ("-15..-8", (u >= -15) & (u <= -8)), ("-7..-1", (u >= -7) & (u <= -1)), ("+1..+7", (u >= 1) & (u <= 7)), ("+8..+15", (u >= 8) & (u <= 15)), ("+16", u == 16)):
    g = g & fr; w = np.abs(y[g, 0]); f = lambda q: (w * q[g, 0]).sum() / w.sum(); e = lambda q: np.sqrt((w * (q[g, 0] - y[g, 0]) ** 2).sum() / w.sum())
    print("  %-8s weight %.3f  mean pred pair %+.3f WL5 %+.3f | rms err pair %.3f WL5 %.3f mix %.3f" % (nm, w.sum() / np.abs(y[fr, 0]).sum(), f(pair), f(wl), e(pair), e(wl), e(mix)))
print("amplitude: rms pred pair %.3f, WL5 %.3f ; slope y~p (fresh rows, t0): pair %.3f WL5 %.3f" % (np.sqrt((pair[fr] ** 2).mean()), np.sqrt((wl[fr] ** 2).mean()), (np.abs(y[fr, 0]) * y[fr, 0] * pair[fr, 0]).sum() / (np.abs(y[fr, 0]) * pair[fr, 0] ** 2).sum(), (np.abs(y[fr, 0]) * y[fr, 0] * wl[fr, 0]).sum() / (np.abs(y[fr, 0]) * wl[fr, 0] ** 2).sum()))
