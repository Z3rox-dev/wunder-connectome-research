"""Which market quantities are FUNCTIONS of the dp state?  (no map needed)  Candidates: exact decoded quote moves (xdec2) at t and t-1, reconstructed spread, trade indicators from the dv decode.
   For every candidate: share of rows whose value equals the modal value of their dp state (1.000 = determined by the state)."""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as dt
torch.set_num_threads(2); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
_d = torch.load('/workspace/cx/runs/xdec2_w512.pt', map_location='cpu'); K = int(_d['K']); W = [(_d['sd'][f'{li}.weight'].float(), _d['sd'][f'{li}.bias'].float()) for li in (0, 2, 4, 6)]
@torch.no_grad()
def moves(px):
    x = torch.from_numpy(px.astype(np.float32)); xp = torch.cat([x[:1], x[:-1]]); h = torch.cat([x, xp], -1)
    for w, b in W[:3]: h = torch.nn.functional.gelu(torch.nn.functional.linear(h, w, b))
    dq = torch.nn.functional.linear(h, *W[3]).view(-1, 2, 2 * K + 1).argmax(-1) - K; return (dq * (x != xp).any(-1, keepdim=True)).numpy()
r = int(sys.argv[1]); NSQ = int(sys.argv[2]) if len(sys.argv) > 2 else 8; inst = int(sys.argv[3]) if len(sys.argv) > 3 else 0; o = 52 * inst
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); rs = np.random.RandomState(1); idx = np.sort(np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NSQ]]); rows = []
for s in idx:
    cols = list(range(o, o + 22)) + list(range(o + 44, o + 52)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols])
    dq = moves(z[:, :22]); da, db = dq[:, 0], dq[:, 1]; sp = np.cumsum(da - db); sp = sp - sp.min() + 1; w = np.round(dt.decode_dv(z[:, 26:30], r)).astype(int); X = dt.volumes(w)
    lag = lambda v: np.r_[v[:1] * 0, v[:-1]]
    rows.append(np.column_stack([z[:, 22:26].view(np.int32).astype(np.int64) @ np.array([1, 1000003, 1000000007, 998244353]), da, db, lag(da), lag(db), sp, lag(sp), X[:, 0] > 0, X[:, 1] > 0, X[:, 2] > 0, X[:, 3] > 0, np.minimum(X[:, 0], 3), np.minimum(X[:, 2], 3), np.full(len(z), s)])[2:])
R = np.concatenate(rows); key = R[:, 0]; uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); print(f'regime {r} instrument {inst}: rows {len(R)}, dp states {len(uk)}; spread distribution (reconstructed): {np.round(np.bincount(np.clip(R[:, 5], 0, 12).astype(int)) / len(R), 3)}')
names = ['dask_t', 'dbid_t', 'dask_t-1', 'dbid_t-1', 'spread_t', 'spread_t-1', 'buy_t', 'buy_t-1', 'sell_t', 'sell_t-1', 'buyvol_t(cap3)', 'sellvol_t(cap3)']
def det(v):
    """share of rows equal to the modal value of their state"""
    vv, vi = np.unique(v, axis=0, return_inverse=True); M = np.zeros((len(uk), len(vv)), np.int32); np.add.at(M, (inv, vi.ravel()), 1); return M.max(1).sum() / len(v), M
for i, nm in enumerate(names): print(f'   {nm:16s} determined by the dp state: {det(R[:, 1 + i:2 + i])[0]:.4f}   (baseline = share of the modal value overall {np.unique(R[:, 1 + i], return_counts=True)[1].max() / len(R):.4f})')
for nm, cols in (('(dask_t, dbid_t)', [1, 2]), ('(dask, dbid) at t and t-1', [1, 2, 3, 4]), ('moves t, t-1 + spread_t', [1, 2, 3, 4, 5]), ('moves t,t-1 + spread + trade flags t,t-1', [1, 2, 3, 4, 5, 7, 8, 9, 10]), ('spread_t + spread_t-1 + dask_t + trade flags', [5, 6, 1, 7, 8, 9, 10])):
    d_, M = det(R[:, cols]); nst = (M > 0).sum(0); print(f'   joint {nm:45s}: determined by state {d_:.4f}; distinct joint values {M.shape[1]}; and the reverse (state determined by the joint value): {M.max(0).sum() / len(R):.4f}')
# per-state table
P4 = {}
for s in idx[:3]:
    cols = list(range(o + 44, o + 48)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z4 = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]); k4 = z4.view(np.int32).astype(np.int64) @ np.array([1, 1000003, 1000000007, 998244353])
    for kk, zz in zip(k4, z4): P4.setdefault(int(kk), ndtr(zz.astype(np.float64)) * 99)
order = np.argsort(-cnt)[:int(sys.argv[4]) if len(sys.argv) > 4 else 30]; print('state | share | P | modal (dask_t, dbid_t, dask_t-1, dbid_t-1 | buy_t, buy_t-1, sell_t, sell_t-1) and purity of each')
for si in order:
    m = inv == si; desc = []
    for c in (1, 2, 3, 4, 7, 8, 9, 10):
        v, c_ = np.unique(R[m, c], return_counts=True); desc.append(f'{int(v[c_.argmax()]):+d}({c_.max() / m.sum():.2f})')
    print(f'  {cnt[si] / len(R):.4f} P {np.round(P4.get(int(uk[si]), np.full(4, np.nan)), 2)} | ' + ' '.join(desc[:4]) + ' | ' + ' '.join(desc[4:]))
