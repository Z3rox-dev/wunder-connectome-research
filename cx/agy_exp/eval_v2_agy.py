"""Local Valid-Period Clean Judge (`eval_v2_agy.py`), exact twin of `fx_vj.py` (`fbm.py`):
Evaluates the 937 unseen V2 sequences (TRUE mask `valid_m.npy`, same age-cell bins and cluster slices,
same paired bootstrap RandomState(5), Bn=1000) reading compact `(937, 20000, 2)` float16 files from
`/dev/shm/pred_v2/<NAME>.npy` (or full `(1873, 20000, 2)` files in `/dev/shm/pred/<NAME>.npy` if present).

Usage:
  eval_v2_agy.py BASE NAME... [G=A+B | G=A:w+B:w]
"""
import hashlib
import os
import sys
import numpy as np

sys.path.insert(0, '/workspace/cx')
D = '/workspace/cx/data/'
V2_DIR = '/dev/shm/pred_v2/'
FULL_DIR = '/dev/shm/pred/'
L, WARM, CLIP = 20000, 99, 2.0
UN = np.array([0.125, 0.241, 0.469, 0.657])
RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
CLU = np.load(D + 'lt_cluster_valid.npy')
EDG = [20, 100, 300, 1000]
NC = 5
CELLN = ['0-20', '20-100', '100-300', '300-1k', '>=1k']


def v2_indices():
    from common import splits
    return np.sort(splits()['v2'])


V2 = v2_indices()
N_V2 = len(V2)
RV2 = RV[V2]
CLU2 = CLU[V2]


def age_v2():
    os.makedirs(V2_DIR, exist_ok=True)
    f = V2_DIR + '_age_v2.npy'
    if os.path.exists(f):
        return np.load(f, mmap_mode='r')
    X = np.load(D + 'valid_x.npy', mmap_mode='r')
    age = np.zeros((N_V2, L), np.int32)
    pos = np.arange(L)
    for j, s in enumerate(V2):
        ev = np.asarray(X[s])[:, 110].astype(np.float32) < -5
        last = np.maximum.accumulate(np.where(ev, pos, -1))
        age[j] = np.where(last >= 0, pos - last, 99999)
    np.save(f, age)
    return age


def load_v2_pred(name):
    p_v2 = os.path.join(V2_DIR, f'{name}.npy')
    if os.path.exists(p_v2):
        arr = np.load(p_v2, mmap_mode='r')
        assert arr.shape == (N_V2, L, 2), f'{p_v2}: {arr.shape}'
        return arr, False
    p_full = os.path.join(FULL_DIR, f'{name}.npy')
    assert os.path.exists(p_full), f'Missing V2 prediction for {name} in {V2_DIR} or {FULL_DIR}'
    arr = np.load(p_full, mmap_mode='r')
    assert arr.shape == (1873, L, 2), f'{p_full}: {arr.shape}'
    return arr, True


def moments_v2(names):
    key = hashlib.md5(('|'.join(names) + '|v2').encode()).hexdigest()[:10]
    f = os.path.join(V2_DIR, f'_mom_{key}.npy')
    if os.path.exists(f):
        return np.load(f)
    Y = np.load(D + 'valid_y.npy', mmap_mode='r')
    M = np.load(D + 'valid_m.npy', mmap_mode='r')
    AG = age_v2()
    loaded = [load_v2_pred(n) for n in names]
    K = len(names)
    MOM = np.zeros((N_V2, NC, 2, K + 2, K + 2))
    for j, s in enumerate(V2):
        m = np.asarray(M[s]).copy()
        m[:WARM] = False
        if not m.any():
            continue
        y = np.clip(np.asarray(Y[s])[m].astype(np.float64), -CLIP, CLIP)
        c = np.digitize(np.asarray(AG[j])[m], EDG)
        P = np.stack([
            np.clip(np.asarray(arr[s if is_full else j])[m].astype(np.float64), -CLIP, CLIP)
            for arr, is_full in loaded
        ], -1)
        for k in (0, 1):
            X = np.concatenate([P[:, k], y[:, k:k + 1], np.ones((len(y), 1))], 1)
            w = np.abs(y[:, k])
            for cc in range(NC):
                sel_c = c == cc
                if sel_c.any():
                    Xc = X[sel_c]
                    MOM[j, cc, k] = (Xc * w[sel_c, None]).T @ Xc
    np.save(f, MOM)
    return MOM


def corr(A, wv):
    wv = np.asarray(wv, float)
    r = []
    for k in (0, 1):
        a = A[k]
        K = a.shape[0] - 2
        v = np.zeros(K + 2)
        v[:K] = wv if wv.ndim == 1 else wv[k]
        s = a[K + 1, K + 1]
        if s <= 0:
            return float('nan')
        sp_ = v @ a[:, K + 1]
        sy = a[K, K + 1]
        spp = v @ a @ v
        syy = a[K, K]
        syp = v @ a[:, K]
        cov = syp / s - sp_ * sy / s ** 2
        vp = spp / s - (sp_ / s) ** 2
        vy = syy / s - (sy / s) ** 2
        r.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.mean(r))


def sel2(reg=None, clu=None, notclu=None):
    m = np.ones(N_V2, bool)
    if reg is not None:
        m &= RV2 == reg
    if clu is not None:
        m &= CLU2 == clu
    if notclu is not None:
        m &= CLU2 != notclu
    return m


def main():
    args = [a for a in sys.argv[1:] if a != '-cells']
    singles = [a for a in args if '=' not in a]
    groups = [a for a in args if '=' in a]
    names = list(dict.fromkeys(singles + [n.split(':')[0] for g in groups for n in g.split('=')[1].split('+')]))
    K = len(names)
    ix = {n: i for i, n in enumerate(names)}
    MOM = moments_v2(names)

    def gv(ns):
        v = np.zeros(K)
        for n in ns:
            if ':' in n:
                nn, w = n.split(':')
                v[ix[nn]] += float(w)
            else:
                v[ix[n]] += 1.0 / len(ns)
        return v

    rows = [(n, gv([n])) for n in singles] + [(g.split('=')[0], gv(g.split('=')[1].split('+'))) for g in groups]
    G = MOM.sum(1)
    c1 = sel2(3, clu=1)
    inV2 = sel2(None)
    GS = {
        'r0': sel2(0),
        'r1': sel2(1),
        'r2': sel2(2),
        'r3': sel2(3),
        'r3noc1': sel2(3, notclu=1),
        'global': inV2,
        'glob_noc1': inV2 & ~c1,
    }
    wt = G[:, 0, K + 1, K + 1]
    print('V2 pieces per regime:', [int(GS[f'r{r}'].sum()) for r in range(4)],
          '  weight shares:', np.round([wt[GS[f'r{r}']].sum() / wt[inV2].sum() for r in range(4)], 3).tolist())

    for r in range(4):
        A = MOM[GS[f'r{r}']]
        print(f'== r{r} V2 by age cell: ' + ' '.join(f'{c:>8s}' for c in CELLN))
        for n, v in rows:
            print(f'{n:22s}' + ' '.join(f'{corr(A[:, c].sum(0), v):8.4f}' for c in range(NC)))

    print('\n' + ' ' * 22 + ''.join(f'{g:>10s}' for g in GS))
    for n, v in rows:
        print(f'{n:22s}' + ''.join(f'{corr(G[m].sum(0), v):10.5f}' for g, m in GS.items()))

    idx = np.flatnonzero(inV2)
    rs = np.random.RandomState(5)
    Bn = 1000
    R = len(rows)
    d = {g: np.zeros((Bn, R)) for g in GS}
    for b in range(Bn):
        s = idx[rs.randint(0, len(idx), len(idx))]
        g_ = G[s]
        for g, m in GS.items():
            A = g_[m[s]].sum(0)
            d[g][b] = [corr(A, v) for _, v in rows]

    print(f'\npaired bootstrap over V2 pieces: difference to {rows[0][0]} in 1e-4 (sd; P>0)')
    for g in GS:
        dd = d[g][:, 1:] - d[g][:, :1]
        print(f'  {g:10s}' + '  '.join(
            f'{rows[k + 1][0]} {dd[:, k].mean() * 1e4:+6.1f} ({dd[:, k].std() * 1e4:4.1f}; {np.mean(dd[:, k] > 0):.2f})'
            for k in range(R - 1)
        ))


if __name__ == '__main__':
    main()
