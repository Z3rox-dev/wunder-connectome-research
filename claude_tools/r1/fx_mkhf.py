"""honest F-step teacher on the V1 rows: mean of SOLO-TRAIN labels-only nets (never saw any valid row): WLOB5ST_s300 (2 views), WLOB5GST_s300 (2 views), WLOB4ST_s300.
 -> /workspace/tch_oof/valid_tchHF.npy (1873, 20000, 2) float16, V1 rows filled, V2 rows left at the TQU values (never used with --validonly v1); train_tchHF.npy = link to TQU."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import load, splits, FASTSCAN
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4
from mirror import MirrorT
FASTSCAN[0] = True; VX, _ = load('valid'); v1 = np.sort(splits()['v1']); MIR = MirrorT().cuda(); t0 = time.time(); acc = 0
for n in ('WLOB5ST_s300', 'WLOB5GST_s300'):
    ck = torch.load(f'audit_wl5/{n}.pt', weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
    acc = acc + predict_wlob5(m, VX, v1, bs=16, dev='cuda', chunk=2500, amp=True, mir=MIR, mirreg=(1, 2, 3)).astype(np.float32); del m; print(n, f'{time.time() - t0:.0f}s', flush=True)
ck = torch.load('audit_wl5/WLOB4ST_s300.pt', weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB4Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval()
acc = acc + predict_wlob4(m, VX, v1, bs=16, dev='cuda', chunk=2500, amp=True).astype(np.float32)
out = np.load('/dev/shm/tch/valid_tchTQU.npy').astype(np.float16); out[v1] = (acc / 3.0).astype(np.float16)
np.save('/workspace/tch_oof/valid_tchHF.npy', out)
if not os.path.lexists('/workspace/tch_oof/train_tchHF.npy'): os.symlink('/dev/shm/tch/train_tchTQU.npy', '/workspace/tch_oof/train_tchHF.npy')
# honest level of this F teacher on V1 (true mask) against TQU's in-sample values there
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); TQ = np.load('/dev/shm/tch/valid_tchTQU.npy', mmap_mode='r')
def wc(P):
    r = []
    for k in (0, 1):
        ys = []; ps = []
        for s in v1[::3]:
            m_ = np.asarray(M[s]).copy(); m_[:99] = False; ys.append(np.clip(np.asarray(Y[s])[m_, k].astype(np.float64), -2, 2)); ps.append(np.clip(np.asarray(P[s])[m_, k].astype(np.float64), -2, 2))
        y = np.concatenate(ys); p = np.concatenate(ps); w = np.abs(y); my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum(); r.append((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))
    return float(np.mean(r))
print('V1 score (every third V1 sequence): HF teacher %.4f   TQU (in sample on V1) %.4f' % (wc(out), wc(TQ)), flush=True); print('HF_DONE', flush=True)
