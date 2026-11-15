"""Small-tick (r0/r1/r2) per-row tables (scored rows >= 99 of all valid seqs of a regime), built in memory (disk is nearly full).
Groups: meta (y, p, half, tonext, next dir), ORACLE groups (non-causal: next-change dx, next-2/path, future queues/book at t+k),
CAUSAL groups (book, unmixed queues, velocities, trades, last change, i1 lead-lag, timers).
Reuses the label-free bid/ask path (eda2/f5_regola/path.py) and common.Unmix like precursor/build.py."""
import sys, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from common import D, L, Unmix, splits
from path import path, reg, U, DW, SW
torch.set_num_threads(1)
SC = '/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/'
P8 = np.load(SC + 'fresh/ens8_valid.npy', mmap_mode='r')
M = np.load(D + 'valid_m.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r')
sp_ = splits(); HALF = np.full(1873, -1, np.int8); HALF[sp_['v1']] = 0; HALF[sp_['v2']] = 1
KF = [1, 2, 5, 10]
um = None
def lagd(v, k):
    o = np.zeros_like(v); o[k:] = v[k:] - v[:-k]; return o
def boxsum(v, k):
    c = np.cumsum(v, 0); o = c.copy(); o[k:] = c[k:] - c[:-k]; return o
def since_cum(v, last):
    c = np.cumsum(v, 0); return c - c[np.clip(last, 0, None)]
def build(s):
    global um
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    g = reg[s]
    x, yt, sp, ev, bid, ask = path(s)
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0].astype(np.float64)
    S0 = np.c_[u[:, 0:11], u[:, 44:55]]                    # unmixed i0 volume components (both blocks)
    S1 = np.c_[u[:, 88:99], u[:, 132:143]]                 # i1
    qb, qa = -u[:, 4], -u[:, 54]
    ev[0] = False; idx = np.arange(L)
    last = np.maximum.accumulate(np.where(ev, idx, -1)); lp = np.clip(last, 0, None)
    age = np.where(last >= 0, idx - last, idx + 1).astype(np.float64)
    evi = np.flatnonzero(ev); ne = len(evi)
    k = np.searchsorted(evi, idx, 'right')                 # events <= t ; next events evi[k], evi[k+1], ...
    def nxt(n):                                            # index of the n-th next event (n=0 -> first strictly after t)
        kk = k + n; ok = kk < ne; return np.where(ok, evi[np.clip(kk, 0, ne - 1)], L - 1), ok
    dx = np.zeros((L, 22)); dx[1:] = x[1:, :22] - x[:-1, :22]
    dm = np.zeros(L); dm[evi] = np.c_[dx[evi], np.ones(ne)] @ DW[g, 1]         # real-valued decoded mid change (ticks)
    dsd = np.zeros(L); dsd[evi] = np.c_[dx[evi], np.ones(ne)] @ DW[g, 0]
    cm = np.cumsum(dm); m2 = (bid + ask).astype(np.float64)
    j1, ok1 = nxt(0); j2, ok2 = nxt(1)
    tonext = np.where(ok1, j1 - idx, 99999).astype(np.float64)
    ndir = np.where(ok1, np.sign(m2[j1] - m2), 0); ndirr = np.where(ok1, cm[j1] - cm, 0)
    # ---- trades
    dv = np.round(x[:, 48:52], 3); uq, inv, cnt = np.unique(dv, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    trd = ((inv != cnt.argmax()) | (x[:, 109] < -5)).astype(np.float64)
    dp_ = np.round(x[:, 44:48], 3); pu, pinv, pc = np.unique(dp_, axis=0, return_inverse=True, return_counts=True)
    dpc = (x[:, 44:48] - pu[pc.argmax()]) * trd[:, None]; dvc = (x[:, 48:52] - uq[cnt.argmax()]) * trd[:, None]
    dqb = np.r_[0, np.diff(qb)]; dqa = np.r_[0, np.diff(qa)]; dqb[ev] = 0; dqa[ev] = 0
    trb, tra = np.minimum(dqb, 0) * trd, np.minimum(dqa, 0) * trd
    canb, cana = np.minimum(dqb, 0) * (1 - trd), np.minimum(dqa, 0) * (1 - trd)
    addb, adda = np.maximum(dqb, 0), np.maximum(dqa, 0)
    # ---- i1
    i1e = np.r_[False, (x[1:, 52:74] != x[:-1, 52:74]).any(1)].astype(np.float64)
    di1 = np.zeros(L); e1 = np.flatnonzero(i1e); di1[e1] = np.c_[x[e1, 52:74] - x[e1 - 1, 52:74], np.ones(len(e1))] @ DW[g, 1]
    i1t = ((np.round(x[:, 100:104], 3) != np.round(np.median(x[:, 100:104], 0), 3)).any(1)).astype(np.float64)
    evf = ev.astype(np.float64)
    prevwait = np.zeros(L); okk = k >= 2; prevwait[okk] = evi[k[okk] - 1] - evi[k[okk] - 2]
    def mom(n): return np.where(k > n, cm - cm[evi[np.clip(k - n - 1, 0, ne - 1)]] if ne else 0, cm)
    m = np.asarray(M[s]).astype(bool).copy(); m[:99] = False; r = np.flatnonzero(m)
    y = np.asarray(VY[s], np.float64); p = np.asarray(P8[s], np.float64)
    G = {}
    G['meta'] = np.c_[np.full(L, s), idx, np.full(L, HALF[s]), y, p, yt, tonext, ndir, ndirr, sp, age][r]
    # ---------------- ORACLES (non-causal)
    rk = r
    o_dir = np.c_[ndir, ndirr][rk]
    o_dx1 = np.c_[ndirr, np.where(ok1[:, None], dx[j1], 0), np.where(ok1, dsd[j1], 0), np.log1p(np.minimum(tonext, 20000))][rk]
    cmn = [np.where(nxt(n)[1], cm[nxt(n)[0]] - cm, 0) for n in range(8)]
    o_path = np.c_[np.stack(cmn, 1), np.max(np.stack(cmn, 1), 1), np.min(np.stack(cmn, 1), 1),
                   np.where(ok2[:, None], dx[j2], 0), np.log1p(np.minimum(np.where(ok2, j2 - idx, 99999), 20000)),
                   *[cm[np.minimum(idx + H, L - 1)] - cm for H in (5, 20, 100)]][rk]
    NN = [0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47, 63]
    cml = np.stack([np.where(nxt(n)[1], cm[nxt(n)[0]] - cm, np.nan) for n in range(64)], 1)
    o_path2 = np.c_[cml[:, NN], np.nanmax(np.fmax(cml, -1e9), 1), np.nanmin(np.fmin(cml, 1e9), 1),
                    np.maximum.accumulate(np.nan_to_num(cml, nan=-1e9), 1)[:, [7, 15, 31, 63]], np.minimum.accumulate(np.nan_to_num(cml, nan=1e9), 1)[:, [7, 15, 31, 63]],
                    *[cm[np.minimum(idx + H, L - 1)] - cm for H in (5, 20, 50, 100, 200, 500, 1000)]][rk]
    o_path2 = np.nan_to_num(np.clip(o_path2, -1e4, 1e4), nan=0)
    o_q = {}
    for kf in KF:
        jj = np.minimum(idx + kf, L - 1)
        o_q[kf] = np.c_[qb[jj] - qb, qa[jj] - qa, S0[jj] - S0][rk]
        o_q[f'book{kf}'] = np.c_[qb[jj] - qb, qa[jj] - qa, S0[jj] - S0, x[jj, :22] - x[:, :22], cm[jj] - cm][rk]
    # ---------------- CAUSAL
    c_book = np.c_[x[:, :22], S0, sp, np.r_[0, np.diff(sp)]][rk]
    c_q = np.c_[qb, qa, qb - qa, *[lagd(qb, kk) for kk in (1, 3, 10, 30)], *[lagd(qa, kk) for kk in (1, 3, 10, 30)],
                lagd(S0, 3), lagd(S0, 10), u[:, 11:22], u[:, 55:66], qb - qb[lp], qa - qa[lp], (qb - qb[lp]) / (age + 1), (qa - qa[lp]) / (age + 1)][rk]
    c_tr = np.c_[trd, *[boxsum(trd, kk) for kk in (3, 10, 30)], boxsum(dpc, 3), boxsum(dvc, 3), boxsum(dpc, 10), boxsum(dvc, 10), dpc, dvc,
                 boxsum(trb, 3), boxsum(tra, 3), boxsum(trb, 10), boxsum(tra, 10), since_cum(trb, last), since_cum(tra, last),
                 since_cum(canb, last), since_cum(cana, last), since_cum(addb, last), since_cum(adda, last), since_cum(trd, last)][rk]
    c_last = np.c_[age, np.log1p(age), dx[lp], dm[lp], dsd[lp], prevwait, boxsum(evf, 20), boxsum(evf, 100), boxsum(evf, 1000),
                   mom(0), mom(2), mom(9), mom(29), cm - cm[np.maximum(idx - 100, 0)], cm - cm[np.maximum(idx - 1000, 0)]][rk]
    c_i1 = np.c_[*[boxsum(di1, kk) for kk in (1, 2, 5, 10, 20, 100)], *[boxsum(i1e, kk) for kk in (1, 5, 20, 100)], *[boxsum(i1t, kk) for kk in (1, 5, 20)],
                 x[:, 52:74], S1, lagd(S1[:, [4, 15]], 5), since_cum(di1, last), since_cum(i1e, last)][rk]
    c_tm = x[rk, 104:112]
    for nm, v in (('o_dir', o_dir), ('o_dx1', o_dx1), ('o_path', o_path), ('o_path2', o_path2), ('c_book', c_book), ('c_q', c_q), ('c_tr', c_tr), ('c_last', c_last), ('c_i1', c_i1), ('c_tm', c_tm)):
        G[nm] = v
    for kf, v in o_q.items(): G[f'o_q{kf}'] = v
    return {kk: np.asarray(v, np.float32) for kk, v in G.items()}
MCOL = ['seq', 'row', 'half', 'y0', 'y1', 'p0', 'p1', 'yt0', 'yt1', 'tonext', 'ndir', 'ndirr', 'sp', 'age']
def table(g, nproc=16):
    ids = np.flatnonzero((reg == g) & (HALF >= 0))
    with Pool(nproc) as pool: out = pool.map(build, ids, chunksize=2)
    T = {kk: np.concatenate([o[kk] for o in out]) for kk in out[0]}
    return T
# ---------------- metric helpers
def wc(y, p):
    y = np.clip(y, -2, 2).astype(np.float64); p = np.clip(p, -2, 2).astype(np.float64); w = np.abs(y); W = w.sum()
    if W == 0: return np.nan
    ym = (w * y).sum() / W; pm = (w * p).sum() / W; return (w * (y - ym) * (p - pm)).sum() / np.sqrt((w * (y - ym) ** 2).sum() * (w * (p - pm) ** 2).sum() + 1e-30)
def wc2(y, p, sel=None):
    if sel is not None: y, p = y[sel], p[sel]
    return np.mean([wc(y[:, kk], p[:, kk]) for kk in range(2)])
_O = None
def others(g):
    """scored rows of all OTHER regimes per half (ens8 preds) for the global pooled metric."""
    sp = splits(); RG = reg; ys, ps, hs = [], [], []
    for h, key in ((0, 'v1'), (1, 'v2')):
        for s in sp[key]:
            if RG[s] == g: continue
            m = np.asarray(M[s]).astype(bool).copy(); m[:99] = False
            ys.append(np.asarray(VY[s], np.float32)[m]); ps.append(np.asarray(P8[s], np.float32)[m]); hs.append(np.full(m.sum(), h, np.int8))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(hs)
CELLS = [(1, 2), (2, 5), (5, 20), (20, 100), (100, 10 ** 9)]; CN = ['1', '2-4', '5-19', '20-99', '100+']
class Ev:
    def __init__(self, T, g):
        self.g = g; mt = T['meta']; self.H = mt[:, 2].astype(int); self.Y = mt[:, 3:5].astype(np.float64); self.P = mt[:, 5:7].astype(np.float64)
        self.TON = mt[:, 9]; self.seq = mt[:, 0].astype(int)
        self.yo, self.po, self.ho = others(g)
    def glob(self, h, pr):
        s = self.ho == h; r = self.H == h
        return wc2(np.r_[self.yo[s], self.Y[r]], np.r_[self.po[s], pr])
    def report(self, tag, h, pr, base=None):
        r = self.H == h; y = self.Y[r]; t = self.TON[r]
        s = '%-30s h%d r%d %.4f' % (tag, h, self.g, wc2(y, pr))
        for (lo, hi), n in zip(CELLS, CN): c = (t >= lo) & (t < hi); s += '  %s %.4f' % (n, wc2(y, pr, c))
        gl = self.glob(h, pr); s += '  glob %.5f' % gl
        if base is not None: s += ' (d %+.5f)' % (gl - self.glob(h, base))
        print(s, flush=True); return gl
