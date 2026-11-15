"""s2/main: PyTorch predictions (training path, amp bf16) of honest checkpoints on 400 held-out TRAIN pieces -> /dev/shm/pred_hold/T_NAME.npy (400, 20000, 2) float16.
Usage: infer_hold_agy.py NAME=path [NAME=path ...]
Supports wlob2..wlob8 (including wlob5, wlob6, wlob8) and std checkpoints."""
import sys, os, time, numpy as np, torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import *

FASTSCAN[0] = True
OUT = '/dev/shm/pred_hold/'
os.makedirs(OUT, exist_ok=True)
TX, TY = load('train')
hold = np.sort(splits()['hold'])


def run(path, bs=16, mir=None):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    cfg = dict(ck['cfg'])
    arch = cfg.pop('arch', 'std')
    if arch == 'wlob5':
        from agy_exp.models_v5 import WorldLOB5Net
        from agy_exp.train_wlob5 import predict_wlob5
        m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        m.eval()
        return predict_wlob5(m, TX, hold, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir)
    if arch == 'wlob6':
        from agy_exp.models_v6 import WorldLOB6Net
        from agy_exp.train_wlob6 import predict_wlob6
        m = WorldLOB6Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        m.eval()
        return predict_wlob6(m, TX, hold, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir)
    if arch == 'wlob8':
        from agy_exp.models_v8 import WorldLOB8Net
        from agy_exp.train_wlob8 import predict_wlob8
        m = WorldLOB8Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        m.eval()
        return predict_wlob8(m, TX, hold, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir)
    if arch == 'wlob4':
        from agy_exp.models_v4 import WorldLOB4Net
        from agy_exp.train_wlob4 import predict_wlob4
        m = WorldLOB4Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        m.eval()
        return predict_wlob4(m, TX, hold, bs=24, dev='cuda', chunk=2500, amp=True)
    if arch == 'wlob3':
        from agy_exp.models_v3 import WorldLOB3Net
        from agy_exp.train_wlob3 import predict_wlob3
        m = WorldLOB3Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        m.eval()
        return predict_wlob3(m, TX, hold, bs=24, dev='cuda', chunk=2500, amp=True)
    if arch == 'wlob2':
        from agy_exp.models_v2 import WorldLOB2Net
        from agy_exp.train_wlob2 import predict_wlob2
        m = WorldLOB2Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        m.eval()
        return predict_wlob2(m, TX, hold, bs=24, dev='cuda', chunk=2500, amp=True)
    q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
    m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda()
    m.load_state_dict(ck['sd'], strict=True)
    m.eval()
    return predict(m, TX, hold, bs=32, chunk=5000)


if __name__ == '__main__':
    for a in sys.argv[1:]:
        n, p = a.split('=')
        out_p = OUT + 'T_' + n + '.npy'
        if os.path.exists(out_p):
            print('skip', n, flush=True)
            continue
        t = time.time()
        P = run(p)
        np.save(out_p, P.astype(np.float16))
        print(f'{n}: done ({time.time() - t:.1f}s)', flush=True)
    print('INFER_HOLD_DONE', flush=True)
