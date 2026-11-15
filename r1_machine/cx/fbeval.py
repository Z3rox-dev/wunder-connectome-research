"""Cell-level honest evaluation helpers (valid, true mask).  Cells: regime x rows since the last i0 quote change (age), r3 market states c0/c1/c2."""
import numpy as np, os, sys
D = '/workspace/cx/data/'; PRED = '/dev/shm/pred/'; L, WARM, CLIP = 20000, 99, 2.0
UN = np.array([.125, .241, .469, .657])
RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); N = len(RV)
def splits():
    r = np.random.RandomState(0); p = r.permutation(10607); vp = r.permutation(1873)
    return dict(fit=np.sort(p[400:]), hold=np.sort(p[:400]), v1=np.sort(vp[:936]), v2=np.sort(vp[936:]))
SP = splits(); V2 = SP['v2']; V1 = SP['v1']
_c = {}
def Y():
    if 'y' not in _c: _c['y'] = np.clip(np.load(D + 'valid_y.npy', mmap_mode='r')[:].astype(np.float32), -CLIP, CLIP)
    return _c['y']
def M():
    if 'm' not in _c:
        m = np.load(D + 'valid_m.npy', mmap_mode='r')[:].astype(np.float32); m[:, :WARM] = 0; _c['m'] = m
    return _c['m']
def AGE():
    if 'age' not in _c:
        f = '/dev/shm/pred/_age.npy'
        if os.path.exists(f): _c['age'] = np.load(f)
        else:
            X = np.load(D + 'valid_x.npy', mmap_mode='r'); age = np.zeros((N, L), np.int32); pos = np.arange(L)
            for s in range(N):
                ev = np.asarray(X[s, :, 110]).astype(np.float32) < -5; last = np.maximum.accumulate(np.where(ev, pos, -1)); age[s] = np.where(last >= 0, pos - last, 99999)
            np.save(f, age); _c['age'] = age
    return _c['age']
def CL():
    return np.load(D + 'lt_cluster_valid.npy')
def P(name):
    return np.load(PRED + name + '.npy', mmap_mode='r')
def ens(names, w=None):
    w = np.ones(len(names)) / len(names) if w is None else np.asarray(w, np.float64)
    acc = 0
    for n, ww in zip(names, w): acc = acc + ww * np.asarray(P(n)[:], np.float32)
    return acc
def wc(p, y, w):
    """mean over the two targets of the weighted Pearson; p, y (..., 2), w (...) extra row weights (mask etc.)."""
    r = []
    for k in (0, 1):
        yy = y[..., k].astype(np.float64).ravel(); pp = np.clip(p[..., k].astype(np.float64), -CLIP, CLIP).ravel(); q = np.abs(yy) * w.astype(np.float64).ravel(); s = q.sum()
        if s <= 0: return float('nan')
        my = (q * yy).sum() / s; mp = (q * pp).sum() / s
        r.append((q * (yy - my) * (pp - mp)).sum() / np.sqrt((q * (yy - my) ** 2).sum() * (q * (pp - mp) ** 2).sum() + 1e-30))
    return float(np.mean(r))
ABINS = ((0, 20), (20, 100), (100, 300), (300, 1000), (1000, 10 ** 9))
def table(p, idx=None, qw=(1, 3, 5), extra=True):
    """p: (N, L, 2) full-valid predictions.  Returns dict of scores on sequences idx (default V2)."""
    idx = V2 if idx is None else idx; y = Y()[idx]; m = M()[idx]; pp = np.asarray(p[idx], np.float32); rv = RV[idx]; out = {}
    out['ALL'] = wc(pp, y, m)
    for r in range(4): out[f'r{r}'] = wc(pp[rv == r], y[rv == r], m[rv == r])
    if extra:
        cl = CL()[idx]; age = AGE()[idx]
        for c in (0, 1, 2):
            s = (rv == 3) & (cl == c); out[f'c{c}'] = wc(pp[s], y[s], m[s])
        s = (rv == 3) & (cl != 1); out['r3n'] = wc(pp[s], y[s], m[s])
        QW = np.where(age >= 1000, qw[2], np.where(age >= 300, qw[1], qw[0])).astype(np.float32)
        out['QW'] = wc(pp, y, m * QW)
        for r in range(4):
            s = rv == r
            for lo, hi in ABINS:
                mm = m[s] * ((age[s] >= lo) & (age[s] < hi)); out[f'r{r}a{lo}'] = wc(pp[s], y[s], mm)
    return out
def show(rows, keys=('ALL', 'QW', 'r0', 'r1', 'r2', 'r3', 'r3n', 'c0', 'c1', 'c2'), base=None):
    print(f"{'':28s}" + ''.join(f'{k:>8s}' for k in keys))
    for n, t in rows.items():
        if base is not None and n != base: print(f'{n:28s}' + ''.join(f'{(t[k] - rows[base][k]) * 1e4:+8.1f}' for k in keys))
        else: print(f'{n:28s}' + ''.join(f'{t[k]:8.4f}' for k in keys))
def agekeys(r): return tuple(f'r{r}a{lo}' for lo, hi in ABINS)
