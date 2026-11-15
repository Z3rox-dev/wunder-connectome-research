"""Tables for mirror.MirrorT: maps, rotations and the empirical inverse tables (observed lattice value -> p) built from NSEQ fp32 valid sequences per regime.  -> runs/mirror_tabs.pt"""
import numpy as np, sys, torch, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS; from mirror import Mirror
NS = int(sys.argv[1]); M = Mirror(); U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
rd = lambda s: np.column_stack([pf.read_row_group(int(s), columns=FEATURE_COLUMNS)[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float64)
for R in range(4): sq = np.flatnonzero(rv == R); sq = sq[25:][::max(1, (len(sq) - 25) // NS)][:NS]; M.set_obs(np.concatenate([rd(s) for s in sq]), R); print('regime', R, 'tables', len(M.pm[R].us), len(M.dm[R].us), len(M.vm[R].us), len(M.wm[R].us), flush=True)
out = dict(pq=np.stack([m.q for m in M.pm]), pA0=M.A[0], pA1=M.A[1], nw=np.float64(M.nw), dq=np.stack([m.q for m in M.dm]), Q4=M.Q4, vG=np.stack([m.q for m in M.vm]), Qv=M.Qv, wq=np.stack([m.q for m in M.wm]), VA=M.VA, vidx=np.stack(M.vidx), vsgn=np.stack(M.vsgn))
for kind, maps in (('p', M.pm), ('d', M.dm), ('v', M.vm), ('w', M.wm)):
    L = max(len(m.us) for m in maps); us = np.full((4, L), np.inf); ps = np.zeros((4, L))
    for r, m in enumerate(maps): us[r, :len(m.us)] = m.us; ps[r, :len(m.us)] = m.ps
    out[kind + '_us'] = us; out[kind + '_ps'] = ps; out[kind + '_n'] = np.array([len(m.us) for m in maps]); out[kind + '_tol'] = np.array([m.tol for m in maps])
torch.save({k: torch.as_tensor(v) for k, v in out.items()}, '/workspace/cx/runs/mirror_tabs_v4.pt'); print('saved runs/mirror_tabs_v4.pt')
