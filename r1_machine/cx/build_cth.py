"""r1: HONEST cell-conditional teacher CTh (no member ever saw V2): old = TQU; W = 0.6 * mean(WL3HZV1 x3) + 0.4 * mean(WLOB2R_e9 x3);
weights of the old teacher per regime x quiet cell = Claude-1's production table (ct_build.py).  Also saves the plain W mix on valid for the teacher-level table.
Outputs /dev/shm/tch/{train,valid}_tchCTh.npy (float16), /dev/shm/pred/{Wh,CTh}.npy (valid), /dev/shm/tch/{train,valid}_cell.npy"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
FASTSCAN[0] = True
O = '/dev/shm/tch/'; UN = np.array([.125, .241, .469, .657])
ALPHA = np.array([0.30, 0.65, 0.70, 0.65], np.float32)      # SUPA of agy (run_wave3_s2.sh): weight of the WorldLOB members per regime
WOLD = np.array([[.35, .35, .65, 1.0, 1.0], [.35, .35, .35, .35, .50], [.35, .50, .50, 1.0, 1.0], [.35, .35, .50, .50, 1.0]], np.float32)
TX, TY = load('train'); VX, VY = load('valid'); t0 = time.time()
def cells(X, n, f):
    if os.path.exists(f): return np.load(f, mmap_mode='r')
    a = np.zeros((n, L), np.int8); pos = np.arange(L)
    for s in range(n):
        ev = np.asarray(X[s])[:, 110].astype(np.float32) < -5; last = np.maximum.accumulate(np.where(ev, pos, -1)); a[s] = np.digitize(np.where(last >= 0, pos - last, 99999), [20, 100, 300, 1000])
    np.save(f, a); return a
CV_ = cells(VX, 1873, O + 'valid_cell.npy'); CT_ = cells(TX, 10607, O + 'train_cell.npy'); print(f'cells {time.time() - t0:.0f}s', flush=True)
def mdl(n):
    ck = torch.load(f'agy_exp/runs/{n}.pt', weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); arch = cfg.pop('arch'); m = (WorldLOB3Net if arch == 'wlob3' else WorldLOB2Net)(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return arch, m
def pr(am, X, idx):
    arch, m = am; return (predict_wlob3 if arch == 'wlob3' else predict_wlob2)(m, X, idx, bs=24, dev='cuda', chunk=2500, amp=True)
W3 = [mdl(f'WL3HZV1_s{s}') for s in (96, 197, 300)]; W2 = [mdl(f'WLOB2R_e9_s{s}') for s in (96, 197, 300)]
rt = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); rv = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
for tag, X, n, reg, cel in (('valid', VX, 1873, rv, CV_), ('train', TX, 10607, rt, CT_)):
    old = np.load(O + f'{tag}_tchTQU.npy', mmap_mode='r'); out = np.lib.format.open_memmap(O + f'{tag}_tchCTh.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))
    out2 = np.lib.format.open_memmap(O + f'{tag}_tchSUh.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))      # honest analog of agy's SUPA: constant per-regime weight of the WorldLOB mix
    wsave = np.lib.format.open_memmap('/dev/shm/pred/Wh.npy', mode='w+', dtype=np.float16, shape=(n, L, 2)) if tag == 'valid' else None
    for c0 in range(0, n, 384):
        idx = np.arange(c0, min(n, c0 + 384)); w = 0.6 * sum(pr(am, X, idx) for am in W3) / 3 + 0.4 * sum(pr(am, X, idx) for am in W2) / 3
        wo = WOLD[reg[idx][:, None], np.asarray(cel[c0:c0 + len(idx)]).astype(np.int64)][..., None]
        out[c0:c0 + len(idx)] = (wo * np.asarray(old[c0:c0 + len(idx)], np.float32) + (1 - wo) * w).astype(np.float16)
        al = ALPHA[reg[idx]][:, None, None]; out2[c0:c0 + len(idx)] = ((1 - al) * np.asarray(old[c0:c0 + len(idx)], np.float32) + al * w).astype(np.float16)
        if wsave is not None: wsave[c0:c0 + len(idx)] = w.astype(np.float16)
        print(tag, c0, f'{time.time() - t0:.0f}s', flush=True)
    out.flush(); del out; os.rename(O + f'{tag}_tchCTh.tmp.npy', O + f'{tag}_tchCTh.npy')
    out2.flush(); del out2; os.rename(O + f'{tag}_tchSUh.tmp.npy', O + f'{tag}_tchSUh.npy')
    if wsave is not None: wsave.flush(); del wsave
if not os.path.exists('/dev/shm/pred/CTh.npy'): os.symlink(O + 'valid_tchCTh.npy', '/dev/shm/pred/CTh.npy')
if not os.path.exists('/dev/shm/pred/SUh.npy'): os.symlink(O + 'valid_tchSUh.npy', '/dev/shm/pred/SUh.npy')
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); VM[:, :WARM] = 0; yv = np.asarray(VY[:]).astype(np.float32); v2 = splits()['v2']
for nm, f in (('TQU', O + 'valid_tchTQU.npy'), ('Wh', '/dev/shm/pred/Wh.npy'), ('CTh', O + 'valid_tchCTh.npy'), ('SUh', O + 'valid_tchSUh.npy')):
    p = np.asarray(np.load(f, mmap_mode='r')[:]).astype(np.float32)
    print(nm, 'V2 %.4f' % score(yv[v2], p[v2], VM[v2])[0], ' '.join('r%d %.4f' % (k, score(yv[v2][rv[v2] == k], np.ascontiguousarray(p[v2][rv[v2] == k]), VM[v2][rv[v2] == k])[0]) for k in range(4)), flush=True)
print('CTH_READY', flush=True)
