"""r1: full head outputs of an honest WorldLOB5 student on the SCORED rows of V2 (regimes in REGS): [p (2), marginal log-probs (2 x 47), per-hazard-bucket logits (H x 2 x 47), gate logits (H)], fp16,
plus the i0 spread used by the z readout.  For post-hoc readout studies (temperature, y/z mixing weight) without retraining.
usage: dump_w5.py OUTNAME CKPT [REGS=1,2,3]   -> /dev/shm/lvl/OUTNAME.npz"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import load, splits, FASTSCAN
from agy_exp.models_v5 import WorldLOB5Net
out, ckp = sys.argv[1], sys.argv[2]; REGS = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else '1,2,3').split(',')]
FASTSCAN[0] = True; VX, _ = load('valid'); v2 = np.sort(splits()['v2']); t0 = time.time(); L = 20000; chunk = 2500; bs = 8
M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); ridx_all = common._ridx(len(VX)); ids = np.array([s for s in v2 if ridx_all[s] in REGS])
ck = torch.load(ckp, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval()
SEQ = []; ROW = []; OUT = []; SPR = []
# hook the front-end to keep the spread it hands to the readout
spr_keep = {}
orig = m.wfe.forward
def wrapped(*a, **k):
    r = orig(*a, **k); spr_keep['s'] = r[5]; return r
m.wfe.forward = wrapped
with torch.no_grad():
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs]; x = torch.from_numpy(np.array(VX[b], dtype=np.float32)).cuda(); m.tick_r = torch.from_numpy(ridx_all[b]).cuda(); st = None; os_ = []; ss = []
        for t in range(0, L, chunk):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
                o, st = m(x[:, t:t + chunk], st)
            os_.append(o.float()); ss.append(spr_keep['s'].float())
        o = torch.cat(os_, 1); sp = torch.cat(ss, 1)
        for j, s in enumerate(b):
            mk = np.asarray(M[s]).copy(); mk[:99] = False; r = np.flatnonzero(mk)
            if len(r) == 0: continue
            SEQ.append(np.full(len(r), s, np.int32)); ROW.append(r.astype(np.int32)); OUT.append(o[j, r].cpu().numpy().astype(np.float16)); SPR.append(sp[j, r].cpu().numpy().astype(np.float32))
        if (i // bs) % 20 == 0: print(i, len(ids), f'{time.time() - t0:.0f}s', flush=True)
O = np.concatenate(OUT)
np.savez(f'/dev/shm/lvl/{out}.npz', seq=np.concatenate(SEQ), row=np.concatenate(ROW), out=O, spr=np.concatenate(SPR), m1r=m.m1r.cpu().numpy(), m0r=m.m0r.cpu().numpy(), w15=m.w15.cpu().numpy(), z_grid=m.z_grid.cpu().numpy(), z_units=m.z_units.cpu().numpy(), hz=m.hz)
print('DUMP_DONE', out, O.shape, f'{time.time() - t0:.0f}s', flush=True)
