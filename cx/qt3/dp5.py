"""dp block: fit the pooled map of a regime from NO-TRADE states with semantic integer coordinates (dask_t, dbid_t, spread_t).
   dask/dbid: exact quote-move decoder (xdec2), modal value per dp state.  spread: integer potential on the state graph, sigma(s_t) = sigma(s_{t-1}) + dask - dbid, sigma(rest) = 1.
   Linear LS: interp(G; P_j(s)) = c_j + la_j*dask + lb_j*dbid + ls_j*sigma, knots tied on plateaus, gauge G(rest col0) = 0, G(rest col3) = 1.   usage: python dp5.py REGIME [NSEQ]"""
import numpy as np, sys, torch, pickle, pyarrow.parquet as pq
from scipy.special import ndtr
from collections import Counter, defaultdict
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as dt
torch.set_num_threads(3); np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
_d = torch.load('/workspace/cx/runs/xdec2_w512.pt', map_location='cpu'); K = int(_d['K']); Wd = [(_d['sd'][f'{li}.weight'].float(), _d['sd'][f'{li}.bias'].float()) for li in (0, 2, 4, 6)]
@torch.no_grad()
def moves(px):
    x = torch.from_numpy(px.astype(np.float32)); xp = torch.cat([x[:1], x[:-1]]); h = torch.cat([x, xp], -1)
    for w, b in Wd[:3]: h = torch.nn.functional.gelu(torch.nn.functional.linear(h, w, b))
    dq = torch.nn.functional.linear(h, *Wd[3]).view(-1, 2, 2 * K + 1).argmax(-1) - K; return (dq * (x != xp).any(-1, keepdim=True)).numpy()
r = int(sys.argv[1]); NSQ = int(sys.argv[2]) if len(sys.argv) > 2 else 16
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); rs = np.random.RandomState(1); idx = np.sort(np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NSQ]]); streams = []
for s in idx:
    for inst in (0, 1):
        o = 52 * inst; cols = list(range(o, o + 22)) + list(range(o + 44, o + 52)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols])
        dq = moves(z[:, :22]); X = dt.volumes(np.round(dt.decode_dv(z[:, 26:30], r))); streams.append((np.ascontiguousarray(z[:, 22:26]), dq, (X > 0).astype(int)))
allz = np.concatenate([s[0] for s in streams]); key = allz.view([('', allz.dtype)] * 4).ravel(); uk, inv = np.unique(key, return_inverse=True); S = uk.view(allz.dtype).reshape(-1, 4).astype(np.float64); P = ndtr(S) * 99; n = len(S)
ids = np.split(inv, np.cumsum([len(s[0]) for s in streams])[:-1]); DQ = np.concatenate([s[1] for s in streams]); TR = np.concatenate([s[2] for s in streams]); cnt = np.bincount(inv, minlength=n)
def modal(v):
    vv, vi = np.unique(v, axis=0, return_inverse=True); M = np.zeros((n, len(vv)), np.int32); np.add.at(M, (inv, vi.ravel()), 1); return vv[M.argmax(1)], M.max(1) / np.maximum(cnt, 1)
mq, pq_ = modal(DQ); mt, pt_ = modal(TR); rest = int(cnt.argmax()); clean = (pq_ >= .98) & (pt_ >= .98); notrade = clean & (mt == 0).all(1)
print(f'regime {r}: {len(streams)} streams, dp states {n}; clean states {clean.sum()} (rows {cnt[clean].sum() / cnt.sum():.3f}); clean no-trade states {notrade.sum()} (rows {cnt[notrade].sum() / cnt.sum():.3f}); rest P {P[rest]}', flush=True)
# spread potential: sigma(s') = sigma(s) + delta(s'), delta = modal dask - dbid of s'
delta = mq[:, 0] - mq[:, 1]; pred = defaultdict(Counter)
for s in ids:
    a = s[:-1]; b = s[1:]
    for x, y in zip(a.tolist(), b.tolist()): pred[y][x] += 1
succ = defaultdict(list)
for y, c in pred.items():
    for x in c: succ[x].append(y)
sig = {rest: 1}; queue = [rest]; conflicts = 0; checked = 0
while queue:
    x = queue.pop()
    for y in succ[x]:
        if not (clean[y] and clean[x]): continue
        v = sig[x] + int(delta[y])
        if y not in sig: sig[y] = v; queue.append(y)
votes = Counter()
for y, c in pred.items():
    for x, m in c.items():
        if x in sig and y in sig: votes[sig[y] - sig[x] == int(delta[y])] += m
print(f'spread potential assigned to {len(sig)} states; transition rows consistent with sigma(t) = sigma(t-1) + dask - dbid: {votes[True] / max(sum(votes.values()), 1):.4f} ({sum(votes.values())} rows)', flush=True)
sg = np.array([sig.get(i, -999) for i in range(n)]); use = np.flatnonzero(notrade & (sg > -999) & (cnt >= 3)); print('spread values among used states (state counts):', dict(sorted(Counter(sg[use].tolist()).items())), '| moves:', dict(sorted(Counter(map(tuple, mq[use].tolist())).items())[:12]))
# plateaus
vals = np.unique(np.round(P.ravel(), 7)); kp = np.arange(100)
def kf(a):
    while kp[a] != a: kp[a] = kp[kp[a]]; a = kp[a]
    return a
for i, v in enumerate(vals):
    if abs(v * 2 - round(v * 2)) > 2e-6: continue
    lo = vals[i - 1] if i > 0 else 0.0; hi = vals[i + 1] if i + 1 < len(vals) else 99.0; v2 = round(v * 2) / 2; w = min(v2 - (np.floor(lo + 1e-6) + 1), (np.ceil(hi - 1e-6) - 1) - v2)
    if w >= 0.5:
        for k in range(int(round(v2 - w)), int(round(v2 + w))):
            ra, rb = kf(k), kf(k + 1)
            if ra != rb: kp[ra] = rb
ku, kidx = np.unique([kf(k) for k in range(100)], return_inverse=True); nk = len(ku)
# LS
nv = nk + 16; A = np.zeros((4 * len(use), nv)); 
for e, si in enumerate(use):
    for j in range(4):
        p = P[si, j]; k = min(int(np.floor(p)), 98); f = p - k; A[4 * e + j, kidx[k]] += 1 - f; A[4 * e + j, kidx[k + 1]] += f
        A[4 * e + j, nk + 4 * j: nk + 4 * j + 4] = -np.array([1.0, mq[si, 0], mq[si, 1], sg[si]])
k0 = kidx[min(int(np.floor(P[rest, 0])), 98)]; k3 = kidx[min(int(np.floor(P[rest, 3])), 98)]; free = np.array([v for v in range(nv) if v not in (k0, k3)]); usedc = np.abs(A[:, free]).sum(0) > 0; free = free[usedc]; rhs = -A[:, k3]
keepm = np.ones(len(use), bool)
for it in range(14):
    rowm = np.repeat(keepm, 4); fr = free[np.abs(A[rowm][:, free]).sum(0) > 0]; th = np.zeros(nv); th[k3] = 1; sol, *_ = np.linalg.lstsq(A[rowm][:, fr], rhs[rowm], rcond=None); th[fr] = sol; res = (A @ th).reshape(-1, 4); wres = np.abs(res).max(1)
    # states whose knots are all determined by the kept set
    det = (np.abs(A[:, np.setdiff1d(free, fr)]).sum(1).reshape(-1, 4) == 0).all(1)
    if it % 3 == 0 or it == 13: print(f'  trim iter {it}: kept states {keepm.sum()} (equations {4 * keepm.sum()}, unknowns {len(fr)}); max res among kept {wres[keepm].max():.2e}; all states with determined knots fitted within 1e-4: {np.mean(wres[det] < 1e-4):.3f} of {det.sum()} (row-weighted {cnt[use][det & (wres < 1e-4)].sum() / cnt[use].sum():.4f})', flush=True)
    if wres[keepm].max() < 1e-5: break
    thr = max(np.quantile(wres[keepm], .85), 1e-5); keepm = keepm & (wres <= thr)
print(f'FINAL: kept {keepm.sum()} states, equations {4 * keepm.sum()} vs unknowns {len(fr)}; states fitted within 1e-4 (of those with determined knots): {np.mean(wres[det] < 1e-4):.3f}')
L = th[nk:].reshape(4, 4); print('per column [c, la, lb, ls]:\n', L); G = th[:nk][kidx]; print('G knots:', np.round(G, 4))
bad = np.argsort(-wres)[:8]; print('worst states (P, modal moves, sigma, count, res):')
for b in bad: print('   ', np.round(P[use[b]], 3), mq[use[b]], sg[use[b]], cnt[use[b]], np.round(res[b], 4))
pickle.dump(dict(G=G, kidx=kidx, L=L, P=P, cnt=cnt, mq=mq, mt=mt, sg=sg, clean=clean, notrade=notrade, use=use, res=res, rest=rest), open(f'/workspace/cx/qt3/dp5_r{r}.pkl', 'wb'))
