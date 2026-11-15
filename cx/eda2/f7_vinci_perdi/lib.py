import numpy as np
T = None
def load():
    global T
    if T is None:
        z = np.load('/workspace/cx/eda2/f7_vinci_perdi/tab.npz'); T = {k: z[k] for k in z.files}
    return T
def prep(y, p):
    y = np.clip(y.astype(np.float64), -2, 2); p = np.clip(p.astype(np.float64), -2, 2); return y, p, np.abs(y)
def wp(y, p):
    y, p, w = prep(y, p); s = w.sum(); my = (w * y).sum() / s; mp = (w * p).sum() / s
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
def score(t, sel=None, pk=('p0', 'p1')):
    sel = slice(None) if sel is None else sel
    return np.mean([wp(t[f'y{j}'][sel], t[pk[j]][sel]) for j in range(2)])
def decomp(t, segs, pk=('p0', 'p1')):
    """segs: int array of segment ids for every row. Returns per segment: weight share, contribution to global rho (sum = rho),
    internal corr, sensitivity d(global)/d(rho_s)*0.05, share of unexplained y variance. Averaged over the 2 targets."""
    ids = np.unique(segs); out = {i: np.zeros(5) for i in ids}
    for j in range(2):
        y, p, w = prep(t[f'y{j}'], t[pk[j]]); s = w.sum(); my = (w * y).sum() / s; mp = (w * p).sum() / s
        Syy = (w * (y - my) ** 2).sum(); Spp = (w * (p - mp) ** 2).sum(); den = np.sqrt(Syy * Spp)
        c = w * (y - my) * (p - mp) / den
        ws = np.bincount(np.searchsorted(ids, segs), weights=w, minlength=len(ids))
        cs = np.bincount(np.searchsorted(ids, segs), weights=c, minlength=len(ids))
        for n, i in enumerate(ids):
            k = segs == i; ww = w[k]; sw = ww.sum()
            if sw <= 0: continue
            yy, pp = y[k], p[k]; a = (ww * yy).sum() / sw; b = (ww * pp).sum() / sw
            vy = (ww * (yy - a) ** 2).sum(); vp = (ww * (pp - b) ** 2).sum(); rs = (ww * (yy - a) * (pp - b)).sum() / np.sqrt(vy * vp + 1e-30)
            out[i] += np.array([ws[n] / s, cs[n], rs, .05 * np.sqrt(vy * vp) / den, vy * (1 - rs ** 2) / Syy]) / 2
    return out
