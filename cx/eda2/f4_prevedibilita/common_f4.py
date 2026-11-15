import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import splits
D = '/workspace/cx/data/'
NAMES = ['reg', 'spread', 'lastdir', 'lastsp', 'mom10', 'age', 'bb', 'ba', 'bbdep', 'badep', 'ntr', 'ev200', 'i1act', 'y0', 'y1', 'w', 'seq', 'row']
UNITS = np.array([.125, .241, .469, .657])
def load_valid():
    S = np.load('state_valid.npy'); c = {n: S[:, k] for k, n in enumerate(NAMES)}
    seq = c['seq'].astype(np.int64); row = c['row'].astype(np.int64)
    B = np.load('/workspace/cx/plots/forensic_base.npy', mmap_mode='r')
    o = np.argsort(seq * 20000 + row, kind='stable')   # rows already sorted by seq then row; keep generic
    p = np.empty((len(seq), 2), np.float32)
    for s in np.unique(seq):
        k = np.flatnonzero(seq == s) if False else None
    # vectorised gather per sequence block
    bounds = np.flatnonzero(np.diff(seq)) + 1; starts = np.r_[0, bounds]; ends = np.r_[bounds, len(seq)]
    for a, b in zip(starts, ends): p[a:b] = np.asarray(B[seq[a], row[a:b]], np.float32)
    cl = np.load(D + 'lt_cluster_valid.npy'); sp = splits(); half = np.zeros(1873, np.int8); half[sp['v2']] = 1
    c['p0'], c['p1'] = p[:, 0], p[:, 1]; c['cl'] = cl[seq]; c['half'] = half[seq]; c['seqi'] = seq
    c['unit'] = UNITS[c['reg'].astype(int)]
    return c
def add_derived(c):
    c['imb'] = (c['bb'] - c['ba']) / (np.abs(c['bb']) + np.abs(c['ba']) + 1)
    c['touch'] = (np.maximum(c['y0'], c['y1']) <= 0)
    return c
def wp1(y, p, w=None):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); ww = np.abs(y) if w is None else w
    s = ww.sum(); my = (ww * y).sum() / s; mp = (ww * p).sum() / s
    return (ww * (y - my) * (p - mp)).sum() / np.sqrt((ww * (y - my) ** 2).sum() * (ww * (p - mp) ** 2).sum() + 1e-30)
def wp(c, P0, P1, sel=None):
    """metric in raw units; c y0/y1 are in ticks -> multiply by unit"""
    if sel is None: sel = np.ones(len(P0), bool)
    u = c['unit'][sel]
    return .5 * (wp1(c['y0'][sel] * u, P0[sel]) + wp1(c['y1'][sel] * u, P1[sel]))
