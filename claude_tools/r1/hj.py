"""Train-period holdout judge: 400 held-out train pieces (never seen by honest students), soft mask (weights |y| * pm, pm = causal mask probability).
per-piece x age-cell second moments like fbm.py; prints per regime / cell scores and paired bootstrap differences to the first name.
usage: hj.py NAME [NAME ...]      (files /dev/shm/pred_hold/NAME.npy)"""
import numpy as np, sys, os, hashlib
D = '/workspace/cx/data/'; PH = '/dev/shm/pred_hold/'; L, WARM = 20000, 99
UN = np.array([.125, .241, .469, .657]); EDG = [20, 100, 300, 1000]; NC = 5; CELLN = ['0-20', '20-100', '100-300', '300-1k', '>=1k']
r_ = np.random.RandomState(0); p_ = r_.permutation(10607); HOLD = np.sort(p_[:400])
RH = np.argmin(np.abs(np.load(D + 'train_unit.npy')[HOLD][:, None] - UN[None]), 1); CLU = np.load(D + 'lt_cluster_train.npy')[HOLD] if os.path.exists(D + 'lt_cluster_train.npy') else None
def base():
    f = PH + '_base.npz'
    if os.path.exists(f): z = np.load(f); return z['y'], z['w'], z['cell']
    X = np.load(D + 'train_x.npy', mmap_mode='r'); Y = np.load(D + 'train_y.npy', mmap_mode='r'); PMk = np.load(D + 'train_pm.npy', mmap_mode='r')
    y = np.zeros((400, L, 2), np.float32); w = np.zeros((400, L), np.float32); cell = np.zeros((400, L), np.int8); pos = np.arange(L)
    for j, s in enumerate(HOLD):
        y[j] = np.clip(np.asarray(Y[s]).astype(np.float32), -2, 2); w[j] = np.asarray(PMk[s]).astype(np.float32); w[j, :WARM] = 0
        ev = np.asarray(X[s, :, 110]).astype(np.float32) < -5; last = np.maximum.accumulate(np.where(ev, pos, -1)); cell[j] = np.digitize(np.where(last >= 0, pos - last, 99999), EDG)
    np.savez(f, y=y, w=w, cell=cell); return y, w, cell
def moments(names):
    y, w, cell = base(); K = len(names); MOM = np.zeros((400, NC, 2, K + 2, K + 2))
    hm = os.environ.get('HJ_MASK', '')
    if hm.startswith('thr:'): w = (w >= float(hm[4:])).astype(np.float32)
    elif hm.startswith('pow:'): w = w ** float(hm[4:])
    elif hm.startswith('top:'):
        q = np.quantile(w[:, WARM:], 1 - float(hm[4:]), axis=1, keepdims=True); w2 = (w >= q).astype(np.float32); w2[:, :WARM] = 0; w = w2
    Ps = [np.load(PH + n + '.npy', mmap_mode='r') for n in names]
    for j in range(400):
        P = np.stack([np.clip(np.asarray(p[j]).astype(np.float64), -2, 2) for p in Ps], -1)        # (L, 2, K)
        for k in (0, 1):
            Xc = np.concatenate([P[:, k], y[j][:, k:k + 1].astype(np.float64), np.ones((L, 1))], 1); ww = np.abs(y[j][:, k]).astype(np.float64) * w[j]
            for cc in range(NC):
                q = (cell[j] == cc) & (ww > 0)
                if q.any(): MOM[j, cc, k] = (Xc[q] * ww[q, None]).T @ Xc[q]
    return MOM
def corr(A, v):
    r = []
    for k in (0, 1):
        a = A[k]; K = a.shape[0] - 2; u = np.zeros(K + 2); u[:K] = v; s = a[K + 1, K + 1]
        if s <= 0: return float('nan')
        sp_ = u @ a[:, K + 1]; sy = a[K, K + 1]; spp = u @ a @ u; syy = a[K, K]; syp = u @ a[:, K]
        cov = syp / s - sp_ * sy / s ** 2; vp = spp / s - (sp_ / s) ** 2; vy = syy / s - (sy / s) ** 2; r.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.mean(r))
if __name__ == '__main__':
    args = sys.argv[1:]; singles = [a for a in args if '=' not in a]; groups = [a for a in args if '=' in a]
    names = list(dict.fromkeys(singles + [n.split(':')[0] for g in groups for n in g.split('=')[1].split('+')])); K = len(names); ix = {n: i for i, n in enumerate(names)}; MOM = moments(names)
    def gv(ns):
        v = np.zeros(K)
        for n in ns:
            if ':' in n: nn, w = n.split(':'); v[ix[nn]] += float(w)
            else: v[ix[n]] += 1.0 / len(ns)
        return v
    rows = [(n, gv([n])) for n in singles] + [(g.split('=')[0], gv(g.split('=')[1].split('+'))) for g in groups]
    print('hold pieces per regime:', np.bincount(RH, minlength=4).tolist(), '  weight shares:', np.round([MOM[RH == r][:, :, 0, K + 1, K + 1].sum() / MOM[:, :, 0, K + 1, K + 1].sum() for r in range(4)], 3).tolist())
    for r in range(4):
        A = MOM[RH == r]; tot = A.sum((0, 1)); print(f'\n== r{r} hold (cell weight share ' + ' '.join(f'{A[:, c, 0, K + 1, K + 1].sum() / tot[0, K + 1, K + 1]:.3f}' for c in range(NC)) + ')')
        print(f"{'':16s}{'all':>8s}{'QW':>8s} | " + ' '.join(f'{c:>8s}' for c in CELLN) + ('  |    noc1      c0      c1      c2' if r == 3 and CLU is not None else ''))
        for n, v in rows:
            line = f'{n:16s}{corr(tot, v):8.4f}{corr(np.einsum("sckij,c->kij", A, [1, 1, 1, 3, 5.0]), v):8.4f} | ' + ' '.join(f'{corr(A[:, c].sum(0), v):8.4f}' for c in range(NC))
            if r == 3 and CLU is not None:
                cl = CLU[RH == 3]; line += '  | ' + f'{corr(A[cl != 1].sum((0, 1)), v):8.4f}' + ''.join(f'{corr(A[cl == c].sum((0, 1)), v):8.4f}' for c in range(3))
            print(line)
    G = MOM.sum(1); print('\n== global hold: ' + '  '.join(f'{n} {corr(G.sum(0), v):.5f}' for n, v in rows))
    rs = np.random.RandomState(5); Bn = 1000; R = len(rows); d = np.zeros((Bn, 5, R))
    for b in range(Bn):
        ii = rs.randint(0, 400, 400); g = G[ii]; rr = RH[ii]
        d[b, 4] = [corr(g.sum(0), v) for n, v in rows]
        for r in range(4): d[b, r] = [corr(g[rr == r].sum(0), v) for n, v in rows]
    print(f'paired bootstrap over hold pieces: difference to {rows[0][0]} in 1e-4 (sd; P>0)')
    for i, lab in enumerate(['r0', 'r1', 'r2', 'r3', 'global']):
        dd = d[:, i, 1:] - d[:, i, :1]; print(f'  {lab:7s}' + '  '.join(f'{rows[k + 1][0]} {dd[:, k].mean() * 1e4:+6.1f} ({dd[:, k].std() * 1e4:4.1f}; {np.mean(dd[:, k] > 0):.2f})' for k in range(R - 1)))
