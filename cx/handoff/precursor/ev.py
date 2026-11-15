"""Shared: r3 table, non-r3 scored rows per half (for the global pooled metric), metric helpers."""
import sys, os, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import splits
OUT = '/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/precursor/'
D = '/workspace/cx/data/'
R = np.load(OUT + 'r3rows.npy'); COLS = open(OUT + 'cols.txt').read().split('\n'); CI = {c: i for i, c in enumerate(COLS)}
def col(n, rows=None): return R[:, CI[n]] if rows is None else R[rows, CI[n]]
HALFV = col('half').astype(int); TON = col('tonext'); Y = R[:, [CI['y0'], CI['y1']]].astype(np.float64); P = R[:, [CI['p0'], CI['p1']]].astype(np.float64)
CELLS = [(0, 20), (20, 100), (100, 500), (500, 10 ** 9)]; CN = ['0-19', '20-99', '100-499', '500+']
def other():
    f = OUT + 'other.npz'
    if os.path.exists(f): z = np.load(f); return z['y'], z['p'], z['h']
    sp = splits(); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    PP = np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy', mmap_mode='r')
    U = np.load(D + 'valid_unit.npy'); RG = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
    ys, ps, hs = [], [], []
    for h, ids in ((0, sp['v1']), (1, sp['v2'])):
        for s in ids:
            if RG[s] == 3: continue
            m = np.asarray(VM[s]).astype(bool).copy(); m[:99] = False
            ys.append(np.asarray(VY[s], np.float32)[m]); ps.append(np.asarray(PP[s], np.float32)[m]); hs.append(np.full(m.sum(), h, np.int8))
    y, p, h = np.concatenate(ys), np.concatenate(ps), np.concatenate(hs); np.savez(f, y=y, p=p, h=h); return y, p, h
def wc(y, p):
    y = np.clip(y, -2, 2).astype(np.float64); p = np.clip(p, -2, 2).astype(np.float64); w = np.abs(y); W = w.sum()
    ym = (w * y).sum() / W; pm = (w * p).sum() / W; return (w * (y - ym) * (p - pm)).sum() / np.sqrt((w * (y - ym) ** 2).sum() * (w * (p - pm) ** 2).sum())
def wc2(y, p, sel=None):
    if sel is not None: y, p = y[sel], p[sel]
    return np.mean([wc(y[:, k], p[:, k]) for k in range(2)])
_O = None
def glob(h, p3):
    """global pooled metric on half h with r3 rows of that half predicted by p3 (rows ordered as R[HALFV==h])."""
    global _O
    if _O is None: _O = other()
    yo, po, ho = _O; s = ho == h; r = HALFV == h
    return wc2(np.r_[yo[s], Y[r]], np.r_[po[s], p3])
def report(tag, h, p3, base=None):
    r = HALFV == h; y = Y[r]; t = TON[r]
    s = '%-34s h%d r3 %.4f' % (tag, h, wc2(y, p3))
    for (lo, hi), n in zip(CELLS, CN): c = (t >= lo) & (t < hi); s += '  %s %.4f' % (n, wc2(y, p3, c))
    g = glob(h, p3); s += '  glob %.5f' % g
    if base is not None: s += ' (d %+.5f)' % (g - glob(h, base))
    print(s, flush=True); return g
