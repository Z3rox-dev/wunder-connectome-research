"""Judge float32-trained vs float16-trained models on IDENTICAL float32 inputs (valid.parquet / train.parquet): large-tick WP on V1, V2 and train-holdout."""
import numpy as np, sys, torch, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from common import *; from utils import FEATURE_COLUMNS
S = splits(); UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r')
def rd(name, ids):
    pf = pq.ParquetFile(f'/workspace/wnn_connectome_starterpack/datasets/{name}.parquet')
    return np.stack([np.column_stack([c.to_numpy() for c in pf.read_row_group(int(i), columns=FEATURE_COLUMNS).columns]).astype(np.float32) for i in ids])
big = lambda U, ids: np.asarray(ids)[np.abs(U[ids] - 0.657) < 0.03]
sets = {'V1large': big(UV, S['v1']), 'V2all': np.asarray(S['v2'])}; hold = big(UT, S['hold'])
Xs = {k: rd('valid', v) for k, v in sets.items()}; Xh = rd('train', hold); print('loaded f32', {k: len(v) for k, v in sets.items()}, 'hold', len(hold), flush=True)
for n in sys.argv[1:]:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); r = []
    for k, ids in sets.items():
        P = predict(m, Xs[k], np.arange(len(ids)), bs=16); mm = np.asarray(VM[ids]).astype(np.float32); mm[:, :99] = 0
        yk = np.asarray(VY[ids]); r.append(f'{k} {score(yk, P, mm)[0]:.4f}')
        if k == 'V2all':
            rg = np.argmin(np.abs(UV[ids][:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
            r.append('V2 regimes ' + ' '.join(f'{score(yk[rg == g], P[rg == g], mm[rg == g])[0]:.4f}' for g in range(4)))
    P = predict(m, Xh, np.arange(len(hold)), bs=16); r.append(f'holdout {score(np.asarray(Y[hold]), P, np.asarray(PM[hold]).astype(np.float32))[0]:.4f}')
    print(f'{n:14s} on f32 inputs: ' + ' | '.join(r), flush=True)
