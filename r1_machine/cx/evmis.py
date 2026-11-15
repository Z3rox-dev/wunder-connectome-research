"""WorldLOB6 front-end flags on training precision (fp16 arrays) versus site precision (float32 parquet): chg_act (activity clock) and ev_q01 (quote-event clock, i0 or i1).
usage: evmis.py NSEQ      (CPU; needs agy_exp/models_v6.py)"""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); os.chdir('/workspace/cx')
torch.set_num_threads(8)
import pyarrow.parquet as pq
from utils import FEATURE_COLUMNS
from agy_exp.models_v6 import WorldLOB6Frontend
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
PF = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); M = np.load(D + 'valid_m.npy', mmap_mode='r')
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); NS = int(sys.argv[1]); rs = np.random.RandomState(3)
ck = torch.load('runs_h/STW5T_s96.pt', map_location='cpu', weights_only=False); wfe = WorldLOB6Frontend(np.asarray(ck['dscale'], np.float32), um_var=3).eval()
for r in range(4):
    seqs = rs.choice([s for s in V2 if RV[s] == r], NS, replace=False); C = []; E = []; MM = []; AGE = []; EV = []
    for s in seqs:
        t = PF.read_row_group(int(s), use_threads=False); x32 = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32); x16 = x32.astype(np.float16).astype(np.float32)
        with torch.no_grad(): out = wfe(torch.from_numpy(np.stack([x32, x16])), torch.full((2,), r, dtype=torch.long))
        chg, ev = out[6]; chg = chg.squeeze(-1).numpy() > .5; ev = ev.squeeze(-1).numpy() > .5
        C.append(chg[0] != chg[1]); E.append(ev[0] != ev[1]); EV.append(ev[1]); MM.append(np.asarray(M[s]))
        a6 = x16[:, 110] < -5; pos = np.arange(len(a6)); last = np.maximum.accumulate(np.where(a6, pos, -1)); AGE.append(np.where(last >= 0, pos - last, 99999))
    c = np.concatenate(C); e = np.concatenate(E); m = np.concatenate(MM); age = np.concatenate(AGE); ev = np.concatenate(EV)
    cells = (('0-20', 0, 20), ('20-100', 20, 100), ('100-300', 100, 300), ('300-1k', 300, 1000), ('>=1k', 1000, 10 ** 9))
    print(f'r{r}: rows {len(c)}; quote-event flag on {ev.mean():.4f} of rows (fp16)')
    print(f'   activity clock differs: all {c.mean():.5f}, scored {c[m].mean():.5f} | ' + '  '.join(f'{l} {c[(age >= lo) & (age < hi)].mean():.4f}' for l, lo, hi in cells))
    print(f'   quote-event clock differs: all {e.mean():.5f}, scored {e[m].mean():.5f} | ' + '  '.join(f'{l} {e[(age >= lo) & (age < hi)].mean():.4f}' for l, lo, hi in cells), flush=True)
