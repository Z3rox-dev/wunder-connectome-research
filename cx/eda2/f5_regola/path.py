"""Label-free reconstruction of i0 bid/ask path in ticks (decoders from f4: spread_w, dir_w) for tick-grande sequences, then test candidate label rules."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import splits
D = '/workspace/cx/data/'
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); U = np.load(D + 'valid_unit.npy')
reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy'); DW = np.load('/workspace/cx/eda2/f4_prevedibilita/dir_w.npy')
def path(s):
    g = reg[s]; x = np.asarray(X[s], np.float32); y = np.round(np.asarray(Y[s], np.float32) / U[s]).astype(int)
    sp = np.maximum(1, np.round(np.c_[x[:, :22], np.ones(len(x))] @ SW[g])).astype(int)
    ev = np.zeros(len(x), bool); ev[1:] = x[1:, 110] < -5
    dm = np.zeros(len(x)); e = np.flatnonzero(ev)
    dm[e] = np.c_[x[e, :22] - x[e - 1, :22], np.ones(len(e))] @ DW[g, 1]
    # mid2 = bid+ask in ticks; at event d(mid2) = 2*dmid rounded, parity must match spread change
    d2 = np.zeros(len(x), int); ds = np.r_[0, np.diff(sp)]
    r = np.round(2 * dm[e]).astype(int)
    fix = (r - ds[e]) % 2 != 0
    r[fix] = r[fix] + np.where(2 * dm[e][fix] > r[fix], 1, -1)
    d2[e] = r
    m2 = np.cumsum(d2) + sp[0]
    bid = (m2 - sp) // 2; ask = bid + sp
    return x, y, sp, ev, bid, ask
