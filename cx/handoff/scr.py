"""r3 focus screen: do simple causal signals add to the train-only 8xLE8T ensemble on r3, especially in long waits?
LightGBM corrector [p] vs [p + feature group], fit V1 -> eval V2 and V2 -> V1. Report pooled r3 corr and per next-change bucket."""
import sys, numpy as np, torch, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from common import splits
D = '/workspace/cx/data/'; sp = splits()
VX = np.load(D + 'valid_x.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); RG = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
P = np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy', mmap_mode='r')
UM = []
for lo, hi in ((22, 33), (33, 44), (74, 85), (85, 96)):
    d = torch.load(f'/workspace/cx/runs/pnl_{lo}_{hi}.pt'); C = hi - lo; K = d['K']
    UM.append((lo, hi, C, K, d['a'], d['b'], d['theta'].expand(C, K).float(), d['W'].float(), d['mu'].float(), d['sd'].float()))
def unmix(x):
    out = []
    for lo, hi, C, K, a, b, th, W, mu, sd in UM:
        z = torch.tensor(x[:, lo:hi]); sl = torch.nn.functional.softplus(th) + 0.02; cum = torch.cat([torch.zeros(C, 1), torch.cumsum(sl, 1)], 1) * (b - a) / K
        u = ((z - a) / (b - a) * K).clamp(0, K - 1e-4); i = u.floor().long(); fr = u - i; ar = torch.arange(C)[None].expand_as(i)
        g = cum[ar, i] + fr * sl[ar, i] * (b - a) / K; out.append((((g @ W.T) - mu) / sd).numpy())
    return np.concatenate(out, 1)          # 44: i0 bid(11) i0 ask(11) i1 bid(11) i1 ask(11)
def since_last(ev, v):
    """v accumulated since the last event row (inclusive reset at event)."""
    c = np.cumsum(v, 0); last = np.maximum.accumulate(np.where(ev, np.arange(len(ev)), 0)); return c - c[last]
G = {}
def feats(s, i):
    x = np.asarray(VX[s], np.float32); m = np.asarray(VM[s]).astype(bool)
    ev = x[:, 110] < -5                                      # i0 quote change row (a6 sentinel)
    idx = np.flatnonzero(ev); t = np.arange(20000); nx = np.searchsorted(idx, t, side='right'); nxt = np.where(nx < len(idx), idx[np.minimum(nx, len(idx) - 1)], 10 ** 8) - t
    um = unmix(x); dx = np.r_[np.zeros((1, 112), np.float32), np.diff(x, axis=0)]; dum = np.r_[np.zeros((1, 44), np.float32), np.diff(um, axis=0)]
    i1ch = (dx[:, 52:74] != 0).any(1).astype(np.float32); trd = (dx[:, 44:52] != 0).any(1).astype(np.float32)
    rows_since = since_last(ev, np.ones(20000, np.float32))
    f_base = np.asarray(P[i], np.float32)                     # 2
    f_ax = x[:, 104:112]                                      # 8 extras (a0..a7)
    f_q = np.c_[um[:, :22], um[:, 0:11] - um[:, 11:22]]       # i0 unmixed book + bid-ask imbalance per component (33)
    f_qd = since_last(ev, dum[:, :22])                        # i0 book change since last i0 quote change (22)
    f_i1 = np.c_[since_last(ev, dx[:, 52:74]), since_last(ev, i1ch)[:, None], um[:, 22:44]]   # i1 price moves since last i0 change + i1 book (45)
    f_tr = np.c_[since_last(ev, trd)[:, None], since_last(ev, dx[:, 44:52]), rows_since[:, None]]   # i0 trades since last change (10)
    return m, nxt[m], np.asarray(VY[s], np.float32)[m], dict(base=f_base[m], ax=f_ax[m], q=f_q[m], qd=f_qd[m], i1=f_i1[m], tr=f_tr[m])
def build(ids):
    out = [feats(s, s) for s in ids]
    return np.concatenate([o[1] for o in out]), np.concatenate([o[2] for o in out]), {k: np.concatenate([o[3][k] for o in out]) for k in out[0][3]}
r3 = np.flatnonzero(RG == 3); A = np.intersect1d(r3, sp['v1']); B = np.intersect1d(r3, sp['v2'])
NA = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6
A, B = A[:NA], B[:NA]; print('r3 seqs V1', len(A), 'V2', len(B), flush=True)
dA = build(A); dB = build(B); print('rows', len(dA[0]), len(dB[0]), flush=True)
def wc(y, p):
    y = np.clip(y, -2, 2).astype(np.float64); p = np.clip(p, -2, 2).astype(np.float64); w = np.abs(y); W = w.sum()
    ym = (w * y).sum() / W; pm = (w * p).sum() / W; return (w * (y - ym) * (p - pm)).sum() / np.sqrt((w * (y - ym) ** 2).sum() * (w * (p - pm) ** 2).sum())
BK = [(0, 20), (20, 100), (100, 10 ** 9)]
def report(tag, nxt, y, p):
    s = '%-26s ALL %.4f' % (tag, np.mean([wc(y[:, k], p[:, k]) for k in range(2)]))
    for lo, hi in BK:
        c = (nxt >= lo) & (nxt < hi); s += '  [%d,%s) %.4f' % (lo, hi if hi < 10 ** 8 else 'inf', np.mean([wc(y[c, k], p[c, k]) for k in range(2)]))
    print(s, flush=True)
prm = dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=16)
GROUPS = [('base',), ('base', 'ax'), ('base', 'q'), ('base', 'qd'), ('base', 'i1'), ('base', 'tr'), ('base', 'ax', 'q', 'qd', 'i1', 'tr')]
for (fit, ev, nm) in ((dA, dB, 'V1->V2'), (dB, dA, 'V2->V1')):
    report(nm + ' raw ensemble', ev[0], ev[1], ev[2]['base'])
    for g in GROUPS:
        Xf = np.concatenate([fit[2][k] for k in g], 1); Xe = np.concatenate([ev[2][k] for k in g], 1); pr = np.zeros_like(ev[1])
        for k in range(2):
            yk = np.clip(fit[1][:, k], -2, 2); w = np.abs(yk); pf = fit[2]['base'][:, k].astype(np.float64); pe = ev[2]['base'][:, k].astype(np.float64)
            c = (w * yk * pf).sum() / (w * pf * pf).sum()      # residual boosting on top of the scaled ensemble (init_score), shallow + heavily regularised
            bst = lgb.train(prm, lgb.Dataset(Xf, yk, weight=w, init_score=c * pf), 150); pr[:, k] = c * pe + bst.predict(Xe)
        report(nm + ' ' + '+'.join(g), ev[0], ev[1], pr)
