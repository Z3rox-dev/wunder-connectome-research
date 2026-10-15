"""Column-by-column EDA aimed at preprocessing: scale, discreteness, saturation, sentinels, regime dependence, target relation (incl. non-monotonic)."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
X, Y = load('train'); UT = np.load(D + 'train_unit.npy'); reg = np.argmin(np.abs(UT[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
rng = np.random.default_rng(7); idx = np.sort(rng.choice(10607, 300, replace=False))
xs, ys, rs = [], [], []
for g in idx:
    x = np.asarray(X[g], dtype=np.float32); xs.append(x[99::10]); ys.append(np.clip(np.asarray(Y[g][99::10]), -2, 2)); rs.append(np.full(len(x[99::10]), reg[g]))
x = np.concatenate(xs); y = np.concatenate(ys); r = np.concatenate(rs)
names = [f'i0_p{k}' for k in range(22)] + [f'i0_v{k}' for k in range(22)] + [f'i0_dp{k}' for k in range(4)] + [f'i0_dv{k}' for k in range(4)] + [f'i1_p{k}' for k in range(22)] + [f'i1_v{k}' for k in range(22)] + [f'i1_dp{k}' for k in range(4)] + [f'i1_dv{k}' for k in range(4)] + [f'a{k}' for k in range(8)]
def wc(a, b, w): ma = (w * a).sum() / w.sum(); mb = (w * b).sum() / w.sum(); return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum() + 1e-12)
w = np.abs(y[:, 0])
rows = []
for j in range(112):
    c = x[:, j]; sd = c.std(); nu = len(np.unique(c)); sat = np.mean(np.abs(c) > 2.3); sen = np.mean(c < -5)
    top = np.unique(c, return_counts=True)[1]; topfrac = np.sort(top)[-5:].sum() / len(c)       # share of the 5 most frequent values
    lin = abs(wc(c, y[:, 0], w))
    q = np.quantile(c, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q[1:-1], c), 0, 9)       # non-linear: target mean per decile, explained part
    mt = np.array([(w[b == k] * y[b == k, 0]).sum() / max(w[b == k].sum(), 1e-9) for k in range(10)]); nl = abs(wc(mt[b], y[:, 0], w))
    rmeans = [c[r == k].mean() for k in range(4)]; rsd = [c[r == k].std() for k in range(4)]
    rows.append((names[j], sd, nu, topfrac, sat, sen, lin, nl, np.ptp(rmeans) / (sd + 1e-9), max(rsd) / (min(rsd) + 1e-9)))
print(f'{"colonna":8s} {"std":>6s} {"valori":>7s} {"top5%":>6s} {"satur":>6s} {"sentin":>6s} {"corr lin":>8s} {"corr NL":>8s} {"diff medie regimi/std":>21s} {"rapporto std regimi":>19s}')
for t in sorted(rows, key=lambda t: -t[7])[:25]: print(f'{t[0]:8s} {t[1]:6.3f} {t[2]:7d} {t[3]:6.2f} {t[4]:6.3f} {t[5]:6.3f} {t[6]:8.3f} {t[7]:8.3f} {t[8]:21.2f} {t[9]:19.2f}')
R = np.array([t[1:] for t in rows], dtype=float)
print('\nRIASSUNTO')
print(f'  colonne quasi discrete (5 valori piu frequenti >= 50% delle righe): {[t[0] for t in rows if t[3] >= 0.5]}')
print(f'  colonne con saturazione >5%: {[(t[0], round(t[4], 2)) for t in rows if t[4] > 0.05]}')
print(f'  colonne con valori sentinella (-5.199): {[(t[0], round(t[5], 2)) for t in rows if t[5] > 0]}')
print(f'  colonne dove la relazione non lineare supera nettamente quella lineare (NL > 1.5x lin e NL > 0.08): {[(t[0], round(t[6], 3), round(t[7], 3)) for t in rows if t[7] > 1.5 * t[6] and t[7] > 0.08]}')
print(f'  colonne la cui media cambia molto tra regimi (>1 std): {[(t[0], round(t[8], 1)) for t in rows if t[8] > 1]}')
print(f'  colonne con scala molto diversa tra regimi (rapporto std > 3): {[(t[0], round(t[9], 1)) for t in rows if t[9] > 3]}')
