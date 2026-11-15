"""State router between GLA versions on r3, on top of the state-dependent readout (honest simulation, hold + V2).
The state of a sequence = P(valid period) from the summary statistics of ITS OWN first 99 / 400 / 1000 / 3000 rows (classifier trained on fit vs V1 only), re-decided at each stage.
pair = WR * RG + WG * GLA_x, with x chosen by the state among T (train-like version), M (middle), V (valid-like version); prediction linear in w15 (files at .4 and 1.0).
usage: fx_prsim7.py RG GLA_T GLA_M GLA_V [WR WG]     e.g.  fx_prsim7.py IP2_n15 IPG_n7 IPG_n15 IPG_n30"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
RGN, GT, GM, GV = sys.argv[1:5]; WR = float(sys.argv[5]) if len(sys.argv) > 5 else .45; WG = float(sys.argv[6]) if len(sys.argv) > 6 else .55
Z = np.load('/dev/shm/fx_period3_r3.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv])
PT = np.zeros((len(NS), len(it))); PV = np.zeros((len(NS), len(iv)))
for k in range(len(NS)):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); PT[k] = m.predict_proba((FT[k] - mu) / sd)[:, 1]; PV[k] = m.predict_proba((FV[k] - mu) / sd)[:, 1]
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}
W0, W1 = 0.4, 1.0; L = 20000; WARM = 99; EDG = [0] + [int(n) for n in NS[1:]] + [L]; NK = len(NS)
def ld(pref, n, idx):
    lo = np.asarray(np.load(pref + n + '.npy', mmap_mode='r')[idx], np.float32); hi = np.asarray(np.load(pref + n + '_y10.npy', mmap_mode='r')[idx], np.float32); return lo, (hi - lo) / (W1 - W0)
# a policy maps the 4 stage probabilities to per-stage (w15, gla weights over [T, M, V])
T_, M_, V_ = np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.])
def mk(wt, wv, gt, gv, net_stages=4, ro_stages=4, soft0=False, fixw=None, wrt=None, wrv=None, nthr=.5, rthr=.5):
    def f(p):
        out = []
        for k in range(NK):
            kr = min(k, ro_stages - 1); kn = min(k, net_stages - 1); w = fixw if fixw is not None else (wv if p[kr] >= rthr else wt); g = gv if p[kn] >= nthr else gt
            if soft0 and k == 0: g = .5 * (gt + gv)
            out.append((w, g, (wrv if p[kn] >= nthr else wrt)))
        return out
    return f
pol = {
    'ref: fixed .68, GLA-M': mk(0, 0, M_, M_, fixw=.68),
    'readout 1.00/.40, GLA-M (=RT190f)': mk(1.0, .4, M_, M_),
    'readout 1.00/.40, GLA-T (=RT192f)': mk(1.0, .4, T_, T_),
    'readout 1.00/.40, GLA-V': mk(1.0, .4, V_, V_),
    'fixed .68, GLA-T': mk(0, 0, T_, T_, fixw=.68), 'fixed .68, GLA-V': mk(0, 0, V_, V_, fixw=.68),
    'fixed .68, router T/V': mk(0, 0, T_, V_, fixw=.68), 'fixed .68, router T/M': mk(0, 0, T_, M_, fixw=.68),
    'readout + router T/M': mk(1.0, .4, T_, M_), 'readout + router T/V': mk(1.0, .4, T_, V_), 'readout + router M/V': mk(1.0, .4, M_, V_),
    'readout + router T/V, net fixed at 1000': mk(1.0, .4, T_, V_, net_stages=3), 'readout + router T/V, net fixed at 400': mk(1.0, .4, T_, V_, net_stages=2),
    'readout + router T/V, net fixed at 99': mk(1.0, .4, T_, V_, net_stages=1), 'readout + router T/V, both nets up to 400': mk(1.0, .4, T_, V_, soft0=True),
    'readout + router T/M, net fixed at 1000': mk(1.0, .4, T_, M_, net_stages=3),
    'readout 1.15/.25 + router T/V': mk(1.15, .25, T_, V_), 'readout 1.15/.25, GLA-M (=RT196f)': mk(1.15, .25, M_, M_),
}
for a_, b_ in ((.25, .45), (.35, .45), (.55, .45), (.45, .35), (.45, .55), (.45, .65), (.35, .55), (.35, .35), (.25, .55)):
    pol['readout + router T/V, RG share T %.2f V %.2f' % (a_, b_)] = mk(1.0, .4, T_, V_, wrt=a_, wrv=b_)
for t_ in (.2, .35, .65, .8, .9, .97):
    pol['readout + router T/V, net threshold %.2f' % t_] = mk(1.0, .4, T_, V_, nthr=t_)
    pol['readout thr %.2f + router T/V (net .5)' % t_] = mk(1.0, .4, T_, V_, rthr=t_)
    pol['both thresholds %.2f' % t_] = mk(1.0, .4, T_, V_, nthr=t_, rthr=t_)
for a_ in ():
    for b_ in (.4, .25, .1):
        pol['readout %.2f/%.2f + router T/V' % (a_, b_)] = mk(a_, b_, T_, V_)

def acc(S, p, yy, ww):
    for k in (0, 1):
        w_ = ww[k]; pp = p[:, k].astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] += [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
def run(pref, idx, p4, yy, ww, out):
    rl, rd = ld(pref, RGN, idx); G = [ld(pref, n, idx) for n in (GT, GM, GV)]
    for n, f in pol.items():
        pr = np.zeros((L, 2), np.float32)
        for k, (w, g, wr_) in enumerate(f(p4)):
            wr = WR if wr_ is None else wr_; wg = WG if wr_ is None else 1.0 - wr_
            sl = slice(EDG[k], EDG[k + 1]); c = w - W0; x = wr * (rl[sl] + c * rd[sl])
            for gi in range(3):
                if g[gi] != 0: x = x + wg * g[gi] * (G[gi][0][sl] + c * G[gi][1][sl])
            pr[sl] = x
        S_ = np.zeros((2, 6)); acc(S_, np.clip(pr, -2, 2), yy, ww); out[n].append(S_)
SH = {n: [] for n in pol}; SV = {n: [] for n in pol}
yb, wb, _ = fx_hj.base()
for j in np.where(fx_hj.RH == 3)[0]:
    s = int(fx_hj.HOLD[j]); ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]; run('/workspace/pred_hold/T_', j, PT[:, posT[s]], yb[j], ww, SH)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2[fbm.RV[v2] == 3]:
    s = int(s); yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]; run(fbm.PRED, s, PV[:, posV[s]], yy, ww, SV)
SH = {n: np.array(v) for n, v in SH.items()}; SV = {n: np.array(v) for n, v in SV.items()}
R0 = 'ref: fixed .68, GLA-M'; R1 = 'readout 1.00/.40, GLA-M (=RT190f)'
print(f'RG {RGN} x{WR} + GLA x{WG}: T={GT} M={GM} V={GV} | ref level: hold r3 {fin(SH[R0].sum(0)):.5f}  V2 r3 {fin(SV[R0].sum(0)):.5f} | differences in 1e-4 on r3 (bootstrap sd)')
rs = np.random.RandomState(3); B = 300; nh = len(SH[R0]); nv = len(SV[R0]); ih = rs.randint(0, nh, (B, nh)); ivb = rs.randint(0, nv, (B, nv))
def dl(S, n, r, ix):
    d = fin(S[n].sum(0)) - fin(S[r].sum(0)); bs = np.array([fin(S[n][ix[b_]].sum(0)) - fin(S[r][ix[b_]].sum(0)) for b_ in range(B)]); return 1e4 * d, 1e4 * bs.std()
print(f"  {'policy':44s} {'vs ref: hold':>16s} {'V2':>14s}   | {'vs RT190f-like: hold':>20s} {'V2':>14s}")
for n in pol:
    h, hs = dl(SH, n, R0, ih); v, vs = dl(SV, n, R0, ivb); h1, hs1 = dl(SH, n, R1, ih); v1_, vs1 = dl(SV, n, R1, ivb)
    print(f'  {n:44s} {h:+8.1f} ({hs:4.1f}) {v:+8.1f} ({vs:4.1f})   | {h1:+12.1f} ({hs1:4.1f}) {v1_:+8.1f} ({vs1:4.1f})', flush=True)
