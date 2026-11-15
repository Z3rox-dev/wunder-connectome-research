"""Row table on all scored valid rows: labels in ticks, label type, episode position, event ages, base pred (8 LE8T train-only),
half-ensemble preds (4+4), lagged base preds. Saves tab.npz (descriptive only; everything out of sample since members are train-only)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from path import path, reg as REG, U
D = '/workspace/cx/data/'
VM = np.load(D + 'valid_m.npy', mmap_mode='r'); PM = np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')
C = np.load(D + 'lt_cluster_valid.npy')
B = np.load('/workspace/cx/plots/forensic_base.npy', mmap_mode='r')
HA = sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'].astype(np.float32) for s in (300, 400, 500, 600)) / 4
HB = sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'].astype(np.float32) for s in (700, 800, 900, 1000)) / 4
LAGS = np.array([-50, -20, -10, -5, -2, -1, 1, 2, 5, 10, 20, 50])
cols = {k: [] for k in 'seq row reg clu y0 y1 yt0 yt1 p0 p1 a0 a1 b0 b1 sp age agetr a7 pm typ side k los epos elen esince nxt lastdir ndir mom10'.split()}
lagp = []
for s in range(len(U)):
    x, yt, sp, ev, bid, ask = path(s)
    y = np.asarray(np.load(D + 'valid_y.npy', mmap_mode='r')[s], np.float32)
    m = np.asarray(VM[s]).astype(bool); m[:99] = False; r = np.flatnonzero(m)
    T = len(y); idx = np.arange(T)
    e = np.flatnonzero(ev)
    last = np.maximum.accumulate(np.where(ev, idx, -10**6)); age = idx - last
    trd = x[:, 109] < -5; lt = np.maximum.accumulate(np.where(trd, idx, -10**6)); agetr = idx - lt
    nx = np.minimum.accumulate(np.where(ev, idx, 10**7)[::-1])[::-1]; nxt = nx - idx
    # label class: 0 touch-up (0,-1)/(P=ask), 1 touch-down (-1,0), 2 touch-still (both<0 other), 3 run up (t0>0), 4 run down (t1>0)
    t0, t1 = yt[:, 0], yt[:, 1]
    typ = np.where(t0 > 0, 3, np.where(t1 > 0, 4, np.where((t0 == 0) & (t1 < 0), 0, np.where((t1 == 0) & (t0 < 0), 1, 2))))
    k = np.where(t0 > 0, t0, np.where(t1 > 0, t1, 0)); los = np.where(t0 > 0, t1, np.where(t1 > 0, t0, 0))
    # episodes: contiguous rows with the same typ
    ch = np.r_[True, typ[1:] != typ[:-1]]; eid = np.cumsum(ch) - 1; st = np.flatnonzero(ch); ln = np.diff(np.r_[st, T])
    esince = idx - st[eid]; elen = ln[eid]; epos = esince / np.maximum(elen, 1)
    # direction of last quote change (from decoded mid path), number of same-direction consecutive changes, momentum over last 10 changes
    m2 = bid + ask; dm = np.zeros(T); dm[e] = np.sign(m2[e] - m2[e - 1])
    evd = dm[e]; lastdir = np.zeros(T); ndir = np.zeros(T); mom = np.zeros(T)
    if len(e):
        run = np.zeros(len(e)); 
        for j in range(len(e)):
            run[j] = run[j - 1] + 1 if j and evd[j] == evd[j - 1] and evd[j] != 0 else 1
        cs = np.cumsum(evd); m10 = cs - np.r_[np.zeros(10), cs[:-10]]
        pos = np.searchsorted(e, idx, side='right') - 1; ok = pos >= 0
        lastdir[ok] = evd[pos[ok]]; ndir[ok] = run[pos[ok]] * evd[pos[ok]]; mom[ok] = m10[pos[ok]]
    b = np.asarray(B[s], np.float32)
    for nm, v in (('seq', np.full(len(r), s)), ('row', r), ('reg', np.full(len(r), REG[s])), ('clu', np.full(len(r), C[s])), ('y0', y[r, 0]), ('y1', y[r, 1]),
                  ('yt0', t0[r]), ('yt1', t1[r]), ('p0', b[r, 0]), ('p1', b[r, 1]), ('a0', HA[s, r, 0]), ('a1', HA[s, r, 1]), ('b0', HB[s, r, 0]), ('b1', HB[s, r, 1]),
                  ('sp', sp[r]), ('age', age[r]), ('agetr', agetr[r]), ('a7', x[r, 111]), ('pm', PM[s, r]), ('typ', typ[r]), ('side', np.sign(t0[r] - t1[r])), ('k', k[r]), ('los', los[r]),
                  ('epos', epos[r]), ('elen', elen[r]), ('esince', esince[r]), ('nxt', nxt[r]), ('lastdir', lastdir[r]), ('ndir', ndir[r]), ('mom10', mom[r])):
        cols[nm].append(np.asarray(v, np.float32))
    lg = np.clip(r[:, None] + LAGS[None], 99, T - 1); lagp.append(b[lg].astype(np.float16))
    if s % 200 == 0: print(s, flush=True)
np.savez('tab.npz', lags=LAGS, lagp=np.concatenate(lagp), **{k: np.concatenate(v) for k, v in cols.items()})
print('done', sum(len(v) for v in cols['seq']))
