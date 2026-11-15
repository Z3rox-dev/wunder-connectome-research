"""Fast honest evaluation through per-sequence x age-cell second moments (valid, true mask).
basis per target: [P_1 .. P_K, y, 1], weights |y| * mask.  MOM[seq, cell, target, K+2, K+2] (float64).
Any regime / cluster / cell / re-weighted / bootstrapped score of any linear mix of the K predictions is then a few flops."""
import numpy as np, os, sys, hashlib
D = '/workspace/cx/data/'; PRED = '/dev/shm/pred/'; L, WARM, CLIP = 20000, 99, 2.0
UN = np.array([.125, .241, .469, .657]); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); N = len(RV)
def splits():
    r = np.random.RandomState(0); p = r.permutation(10607); vp = r.permutation(1873)
    return dict(fit=np.sort(p[400:]), hold=np.sort(p[:400]), v1=np.sort(vp[:936]), v2=np.sort(vp[936:]))
SPL = splits(); V2 = SPL['v2']; V1 = SPL['v1']; CLU = np.load(D + 'lt_cluster_valid.npy')
EDG = [20, 100, 300, 1000]; NC = 5; CELLN = ['0-20', '20-100', '100-300', '300-1k', '>=1k']
def age_all():
    f = PRED + '_age.npy'
    if os.path.exists(f): return np.load(f, mmap_mode='r')
    X = np.load(D + 'valid_x.npy', mmap_mode='r'); age = np.zeros((N, L), np.int32); pos = np.arange(L)
    for s in range(N):
        ev = np.asarray(X[s])[:, 110].astype(np.float32) < -5; last = np.maximum.accumulate(np.where(ev, pos, -1)); age[s] = np.where(last >= 0, pos - last, 99999)
    np.save(f, age); return age
def moments(names, tag=None, extra=None, mask='true'):
    """extra: dict name -> array-like (N, L, 2) for predictions not stored under PRED."""
    key = hashlib.md5(('|'.join(names) + '|v1' + ('' if mask == 'true' else '|' + mask)).encode()).hexdigest()[:10]; f = PRED + f'_mom_{tag or key}.npy'      # mask: 'true' (is_scored), 'all' (every row >= WARM), 'off' (only rows NOT scored)
    if os.path.exists(f) and not extra: return np.load(f)
    Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); AG = age_all()
    Ps = [(extra[n] if extra and n in extra else np.load(PRED + n + '.npy', mmap_mode='r')) for n in names]; K = len(names)
    MOM = np.zeros((N, NC, 2, K + 2, K + 2))
    for s in range(N):
        m = np.asarray(M[s]).copy()
        if mask == 'all': m[:] = True
        elif mask == 'off': m = ~m
        m[:WARM] = False
        if not m.any(): continue
        y = np.clip(np.asarray(Y[s])[m].astype(np.float64), -CLIP, CLIP); c = np.digitize(np.asarray(AG[s])[m], EDG)
        P = np.stack([np.clip(np.asarray(p[s])[m].astype(np.float64), -CLIP, CLIP) for p in Ps], -1)      # (n, 2, K)
        for k in (0, 1):
            X = np.concatenate([P[:, k], y[:, k:k + 1], np.ones((len(y), 1))], 1); w = np.abs(y[:, k])
            for cc in range(NC):
                sel = c == cc
                if sel.any(): Xc = X[sel]; MOM[s, cc, k] = (Xc * w[sel, None]).T @ Xc
    if not extra: np.save(f, MOM)
    return MOM
def agg(MOM, seqs=None, cells=None, cw=None):
    """sum moments over sequences (index array / bool) and cells (list) with optional cell weights cw (len NC) -> (2, K+2, K+2)"""
    A = MOM if seqs is None else MOM[seqs]
    w = np.ones(NC) if cw is None else np.asarray(cw, float)
    if cells is not None:
        z = np.zeros(NC); z[list(cells)] = 1; w = w * z
    return np.einsum('sckij,c->kij', A, w)
def corr(A, wv):
    """A (2, K+2, K+2) aggregated moments; wv (K,) mix weights over the K predictions (or (2,K) per target) -> mean weighted Pearson of the mix"""
    wv = np.asarray(wv, float); r = []
    for k in (0, 1):
        a = A[k]; K = a.shape[0] - 2; v = np.zeros(K + 2); v[:K] = wv if wv.ndim == 1 else wv[k]
        s = a[K + 1, K + 1]
        if s <= 0: return float('nan')
        sp_ = v @ a[:, K + 1]; sy = a[K, K + 1]; spp = v @ a @ v; syy = a[K, K]; syp = v @ a[:, K]
        cov = syp / s - sp_ * sy / s ** 2; vp = spp / s - (sp_ / s) ** 2; vy = syy / s - (sy / s) ** 2
        r.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.mean(r))
def sel(reg=None, split=V2, clu=None, notclu=None):
    m = np.zeros(N, bool); m[split] = True
    if reg is not None: m &= RV == reg
    if clu is not None: m &= CLU == clu
    if notclu is not None: m &= CLU != notclu
    return m
def onehot(K, i): v = np.zeros(K); v[i] = 1; return v
def compose_score(MOM, wreg, split=V2, cw=None):
    """global score when regime r uses mix weights wreg[r] (K,) or cell-dependent wreg[r] (NC, K): moments add across regimes after applying the mix."""
    K = MOM.shape[-1] - 2; tot = np.zeros((2, 3, 3))      # reduced basis [p, y, 1]
    for r in range(4):
        W = np.asarray(wreg[r], float); W = np.tile(W, (NC, 1)) if W.ndim == 1 else W
        for cc in range(NC):
            A = agg(MOM, sel(r, split), [cc], cw)
            T = np.zeros((3, K + 2)); T[0, :K] = W[cc]; T[1, K] = 1; T[2, K + 1] = 1
            tot += np.einsum('ai,kij,bj->kab', T, A, T)
    return corr(tot, np.array([1.0]))
def boot_delta(MOM, wregA, wregB, n=1970, B=300, seed=0, split=V2):
    """bootstrap over sequences of score(A) - score(B) for a test of n sequences drawn from the split."""
    K = MOM.shape[-1] - 2
    def red(wreg):
        R = np.zeros((N, 2, 3, 3))
        for r in range(4):
            W = np.asarray(wreg[r], float); W = np.tile(W, (NC, 1)) if W.ndim == 1 else W; ss = np.flatnonzero(sel(r, split))
            for cc in range(NC):
                T = np.zeros((3, K + 2)); T[0, :K] = W[cc]; T[1, K] = 1; T[2, K + 1] = 1
                R[ss] += np.einsum('ai,skij,bj->skab', T, MOM[ss, cc], T)
        return R
    RA, RB = red(wregA), red(wregB); idx = np.flatnonzero(sel(None, split)); rng = np.random.RandomState(seed); d = []
    for _ in range(B):
        ii = idx[rng.randint(0, len(idx), n)]; d.append(corr(RA[ii].sum(0), np.array([1.0])) - corr(RB[ii].sum(0), np.array([1.0])))
    return corr(RA[idx].sum(0), np.array([1.0])) - corr(RB[idx].sum(0), np.array([1.0])), float(np.std(d))
