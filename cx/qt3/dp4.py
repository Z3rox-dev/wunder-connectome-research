"""Check the spread reconstruction from the exact quote-move decoder: spread_t = s0 + cumsum(dask - dbid).  Where does it drift?"""
import numpy as np, sys, torch, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
torch.set_num_threads(2); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
_d = torch.load('/workspace/cx/runs/xdec2_w512.pt', map_location='cpu'); K = int(_d['K']); W = [(_d['sd'][f'{li}.weight'].float(), _d['sd'][f'{li}.bias'].float()) for li in (0, 2, 4, 6)]
@torch.no_grad()
def moves(px):
    x = torch.from_numpy(px.astype(np.float32)); xp = torch.cat([x[:1], x[:-1]]); h = torch.cat([x, xp], -1)
    for w, b in W[:3]: h = torch.nn.functional.gelu(torch.nn.functional.linear(h, w, b))
    dq = torch.nn.functional.linear(h, *W[3]).view(-1, 2, 2 * K + 1).argmax(-1) - K; return (dq * (x != xp).any(-1, keepdim=True)).numpy()
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
for r in (3, 1):
    for inst in (0, 1):
        o = 52 * inst
        for s in np.flatnonzero(rv == r)[:3]:
            t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(o, o + 22)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(o, o + 22)]); dq = moves(z); sp = np.cumsum(dq[:, 0] - dq[:, 1]); mid2 = np.cumsum(dq[:, 0] + dq[:, 1])
            ch = (np.diff(z, axis=0) != 0).any(1); print(f'r{r} i{inst} seq {s}: block-change rows {ch.mean():.3f}, rows with decoded move {np.mean((dq != 0).any(1)):.3f}, both sides move {np.mean((dq != 0).all(1)):.4f} | spread path: min {sp.min()} max {sp.max()} final {sp[-1]} | hist of (spread - min) {np.bincount((sp - sp.min()).astype(int))[:12]} | mid path range {mid2.min()}..{mid2.max()} | move sizes {np.unique(dq, return_counts=True)}')
