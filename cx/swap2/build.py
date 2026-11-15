"""Role-swap v2, CPU part: timers a5/a6 of the SECOND instrument (i1) rebuilt like i0's (event classifiers on the i1 block + timing map fitted on i0).
Output data/{train,valid}_swa.npy (N,L,2) fp16 = [a5', a6'] for the swapped view x' = [i1 block, i0 block, a0..a4, a5', a6', a7].
Usage: python swap2/build.py train|valid [check]   ('check' = rebuild i0's own timers on 40 seqs and report agreement)."""
import numpy as np, lightgbm as lgb, sys, os
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); from common import D, L
S = -5.19
def feats(x, b):
    cur = x[:, b]; prv = np.r_[cur[:1], cur[:-1]]; prv2 = np.r_[cur[:2], cur[:-2]]
    ch = np.r_[False, (np.diff(cur, axis=0) != 0).any(1)]; chp = np.r_[False, ch[:-1]]
    return np.c_[cur, prv, cur - prv, prv - prv2, chp], ch
def tfeat(a0, e):
    n = len(a0); F = np.zeros((n, 4), np.float32); acc = np.zeros(3); k = 0; seen = False
    E = np.exp(np.outer(a0.clip(-6, 6), np.array([2., 3., 4.])))
    for t in range(n):
        if e[t]: acc[:] = 0; k = 0; seen = True
        else: acc += E[t]; k += 1
        F[t, :3] = np.log(acc + 1e-12) if k else -30; F[t, 3] = k if seen else -1
    return F
def lastval(x, e):
    idx = np.where(e, np.arange(len(e)), 0); idx = np.maximum.accumulate(idx); return x[idx][:, [106, 107, 111]]
G = {}
def init():
    G['c6'] = lgb.Booster(model_file='/workspace/cx/swap2/clf_a6.txt'); G['c5'] = lgb.Booster(model_file='/workspace/cx/swap2/clf_a5.txt')
    G['m6'] = lgb.Booster(model_file='/workspace/cx/swap2/map_a6.txt'); G['m5'] = lgb.Booster(model_file='/workspace/cx/swap2/map_a5.txt')
def timers(x, off):
    out = np.zeros((len(x), 2), np.float32); evs = []
    for j, (b, c, m) in enumerate(((slice(off + 44, off + 52), 'c5', 'm5'), (slice(off, off + 22), 'c6', 'm6'))):
        f, ch = feats(x, b); e = np.zeros(len(x), bool)
        if ch.any(): e[ch] = G[c].predict(f[ch], num_threads=1) > .5
        A = x[:, [104, 105, 106, 107, 108, 111]]; F = np.c_[tfeat(x[:, 104], e), A, lastval(x, e)]
        v = G[m].predict(F, num_threads=1); v[e] = -5.199; out[:, j] = v; evs.append(e)
    return out, evs
def work(args):
    name, i0, i1, check = args
    X = np.load(D + f'{name}_x.npy', mmap_mode='r')
    if check:
        r = []
        for i in range(i0, i1):
            x = np.asarray(X[i]).astype(np.float32); t, _ = timers(x, 0)
            r.append([np.corrcoef(t[:, 0], x[:, 109])[0, 1], np.corrcoef(t[:, 1], x[:, 110])[0, 1], np.mean((t[:, 1] < S) == (x[:, 110] < S)), np.mean((t[:, 0] < S) == (x[:, 109] < S))])
        return r
    O = np.load(D + f'{name}_swa.npy', mmap_mode='r+'); st = []
    for i in range(i0, i1):
        x = np.asarray(X[i]).astype(np.float32); t, (e5, e6) = timers(x, 52); O[i] = t.astype(np.float16)
        st.append([e5.mean(), e6.mean(), (x[:, 109] < S).mean(), (x[:, 110] < S).mean()])
    O.flush(); return st
if __name__ == '__main__':
    name = sys.argv[1]; check = len(sys.argv) > 2
    X = np.load(D + f'{name}_x.npy', mmap_mode='r'); N = 40 if check else len(X)
    if not check: np.lib.format.open_memmap(D + f'{name}_swa.npy', mode='w+', dtype=np.float16, shape=(N, L, 2)).flush()
    step = 1 if check else 8; jobs = [(name, i, min(i + step, N), check) for i in range(0, N, step)]
    with Pool(30, initializer=init) as p: res = [v for r in p.imap(work, jobs) for v in r]
    res = np.array(res); print(name, 'check' if check else 'built', res.shape, 'means', res.mean(0).round(4), 'min', res.min(0).round(4), flush=True)
