"""Run PyTorch predictions (training path, amp bf16) on BOTH clean judges:
  1. hold (400 train seqs) -> /dev/shm/pred_hold/T_<NAME>.npy  (400, 20000, 2) float16 (31 MB)
  2. V2   (937 valid seqs) -> /dev/shm/pred_v2/<NAME>.npy     (937, 20000, 2) float16 (71 MB)
Usage: infer_dual_agy.py [--only hold|v2|both] NAME=path [NAME=path ...]
"""
import argparse
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, FASTSCAN, load, splits, Net, predict

HOLD_DIR = '/dev/shm/pred_hold/'
V2_DIR = '/dev/shm/pred_v2/'


def load_any_model(path):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    cfg = dict(ck['cfg'])
    arch = cfg.pop('arch', 'std')
    if arch == 'wlob5':
        from agy_exp.models_v5 import WorldLOB5Net
        from agy_exp.train_wlob5 import predict_wlob5
        m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
        pred_fn = lambda model, X, idx: predict_wlob5(model, X, idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None)
    elif arch == 'wlob6':
        from agy_exp.models_v6 import WorldLOB6Net
        from agy_exp.train_wlob6 import predict_wlob6
        m = WorldLOB6Net(ck['dscale'], **cfg).cuda()
        pred_fn = lambda model, X, idx: predict_wlob6(model, X, idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None)
    elif arch == 'wlob8':
        from agy_exp.models_v8 import WorldLOB8Net
        from agy_exp.train_wlob8 import predict_wlob8
        m = WorldLOB8Net(ck['dscale'], **cfg).cuda()
        pred_fn = lambda model, X, idx: predict_wlob8(model, X, idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None)
    elif arch == 'wlob4':
        from agy_exp.models_v4 import WorldLOB4Net
        from agy_exp.train_wlob4 import predict_wlob4
        m = WorldLOB4Net(ck['dscale'], **cfg).cuda()
        pred_fn = lambda model, X, idx: predict_wlob4(model, X, idx, bs=24, dev='cuda', chunk=2500, amp=True)
    elif arch == 'wlob3':
        from agy_exp.models_v3 import WorldLOB3Net
        from agy_exp.train_wlob3 import predict_wlob3
        m = WorldLOB3Net(ck['dscale'], **cfg).cuda()
        pred_fn = lambda model, X, idx: predict_wlob3(model, X, idx, bs=24, dev='cuda', chunk=2500, amp=True)
    elif arch == 'wlob2':
        from agy_exp.models_v2 import WorldLOB2Net
        from agy_exp.train_wlob2 import predict_wlob2
        m = WorldLOB2Net(ck['dscale'], **cfg).cuda()
        pred_fn = lambda model, X, idx: predict_wlob2(model, X, idx, bs=24, dev='cuda', chunk=2500, amp=True)
    else:
        q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
        m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda()
        pred_fn = lambda model, X, idx: predict(model, X, idx, bs=32, chunk=5000)
    m.load_state_dict(ck['sd'], strict=True)
    m.eval()
    return m, pred_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', choices=('both', 'hold', 'v2'), default='both')
    ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('specs', nargs='+')
    args = ap.parse_args()

    FASTSCAN[0] = True
    os.makedirs(HOLD_DIR, exist_ok=True)
    os.makedirs(V2_DIR, exist_ok=True)
    sp = splits()
    hold_idx = np.sort(sp['hold'])
    v2_idx = np.sort(sp['v2'])

    TX = load('train')[0] if args.only in ('both', 'hold') else None
    VX = load('valid')[0] if args.only in ('both', 'v2') else None

    for item in args.specs:
        name, ck_path = item.split('=', 1)
        h_out = os.path.join(HOLD_DIR, f'T_{name}.npy')
        v_out = os.path.join(V2_DIR, f'{name}.npy')
        need_h = args.only in ('both', 'hold') and (args.overwrite or not os.path.exists(h_out))
        need_v = args.only in ('both', 'v2') and (args.overwrite or not os.path.exists(v_out))
        if not need_h and not need_v:
            print(f'[skip] {name}', flush=True)
            continue
        t0 = time.time()
        m, pred_fn = load_any_model(ck_path)
        if need_h:
            p_h = pred_fn(m, TX, hold_idx).astype(np.float16)
            assert np.isfinite(p_h).all(), f'Non-finite hold pred for {name}'
            np.save(h_out, p_h)
            print(f'[hold] {name}: {time.time() - t0:.1f}s', flush=True)
        if need_v:
            t1 = time.time()
            p_v = pred_fn(m, VX, v2_idx).astype(np.float16)
            assert np.isfinite(p_v).all(), f'Non-finite V2 pred for {name}'
            np.save(v_out, p_v)
            print(f'[v2]   {name}: {time.time() - t1:.1f}s', flush=True)
        del m
        torch.cuda.empty_cache()

    print('INFER_DUAL_DONE', flush=True)


if __name__ == '__main__':
    main()
