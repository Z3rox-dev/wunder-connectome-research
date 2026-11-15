"""Fast exact w15 readout calibration on OOS winning checkpoints using linear (p(0), p(w_ref)) interpolation
followed by exact fx_hj.py (400 tr_hold) + eval_v2_agy.py (937 V2) scoring.
Usage:
  calib_w15_oos.py --reg {0,2,3} --wref WREF --base_cand BASE_CAND --wgrid 0.55,0.68,0.75,0.85,0.92 \
    --slots NAME1=CKPT1:WEIGHT1 [NAME2=CKPT2:WEIGHT2 ...]
Note: Expects pred_hold/T_<BASE_CAND>.npy and pred_v2/<BASE_CAND>.npy plus T_<NAMEi>.npy / <NAMEi>.npy at w_ref.
"""
import argparse
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, '/workspace/cx')
from common import D

PY = '/venv/main/bin/python'
INFER = '/dev/shm/agy_spec/infer_oos_spec.py'
HJ = '/workspace/cx/agy_exp/fx_hj.py'
V2J = '/workspace/cx/agy_exp/eval_v2_agy.py'
PH = '/dev/shm/pred_hold/'
PV = '/dev/shm/pred_v2/'
UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)


def get_masks():
    os.chdir('/workspace/cx')
    from common import splits
    sp = splits()
    thold = np.sort(sp['hold'])
    tu = np.load(D + 'train_unit.npy')[thold]
    r_hold = np.argmin(np.abs(tu[:, None] - UNITS[None]), 1)

    v2 = np.sort(sp['v2'])
    vu = np.load(D + 'valid_unit.npy')[v2]
    r_v2 = np.argmin(np.abs(vu[:, None] - UNITS[None]), 1)
    return r_hold, r_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reg', type=int, required=True, choices=[0, 2, 3])
    ap.add_argument('--wref', type=float, required=True)
    ap.add_argument('--base_cand', required=True)
    ap.add_argument('--ref_judge', default='OOS_RT118_6s')
    ap.add_argument('--wgrid', required=True)
    ap.add_argument('--slots', nargs='+', required=True, help='NAME=CKPT:WEIGHT')
    args = ap.parse_args()

    slots = []
    for sp in args.slots:
        left, w_s = sp.rsplit(':', 1)
        nm, ck = left.split('=', 1)
        slots.append((nm, ck, float(w_s)))
    assert abs(sum(w for _, _, w in slots) - 1.0) < 1e-5, slots

    # 1. Infer w15=0 for the slot checkpoints (skipped if already present)
    to_infer = []
    for nm, ck, _ in slots:
        c0 = f'CALIB0_{nm}'
        if not (os.path.exists(f'{PH}T_{c0}.npy') and os.path.exists(f'{PV}{c0}.npy')):
            to_infer.append(f'{c0}={ck}')
    if to_infer:
        subprocess.run([PY, '-u', INFER, '--reg', str(args.reg), '--w15', '0.0,0.0,0.0,0.0'] + to_infer, check=True)

    r_hold, r_v2 = get_masks()
    m_hold = (r_hold == args.reg)
    m_v2 = (r_v2 == args.reg)
    wvals = [float(x) for x in args.wgrid.split(',')]

    base_h = np.array(np.load(f'{PH}T_{args.base_cand}.npy', mmap_mode='r'), dtype=np.float32)
    base_v = np.array(np.load(f'{PV}{args.base_cand}.npy', mmap_mode='r'), dtype=np.float32)

    p0_h = sum(w * np.array(np.load(f'{PH}T_CALIB0_{nm}.npy', mmap_mode='r')[m_hold], dtype=np.float32) for nm, _, w in slots)
    pr_h = sum(w * np.array(np.load(f'{PH}T_{nm}.npy', mmap_mode='r')[m_hold], dtype=np.float32) for nm, _, w in slots)
    p0_v = sum(w * np.array(np.load(f'{PV}CALIB0_{nm}.npy', mmap_mode='r')[m_v2], dtype=np.float32) for nm, _, w in slots)
    pr_v = sum(w * np.array(np.load(f'{PV}{nm}.npy', mmap_mode='r')[m_v2], dtype=np.float32) for nm, _, w in slots)

    cands = []
    try:
        for w in wvals:
            tag = f'V5_CAL_r{args.reg}_{int(round(w * 100)):03d}'
            alpha = w / args.wref
            ah = base_h.copy()
            ah[m_hold] = p0_h + alpha * (pr_h - p0_h)
            np.save(f'{PH}T_{tag}.npy', ah.astype(np.float16))
            av = base_v.copy()
            av[m_v2] = p0_v + alpha * (pr_v - p0_v)
            np.save(f'{PV}{tag}.npy', av.astype(np.float16))
            cands.append(tag)

        print(f'\n=== CALIB w15[reg={args.reg}] GRID {wvals} vs {args.ref_judge} (base={args.base_cand}) ===', flush=True)
        subprocess.run([PY, HJ, f'T_{args.ref_judge}'] + [f'T_{c}' for c in cands], check=True)
        subprocess.run([PY, V2J, args.ref_judge] + cands, check=True)
    finally:
        for c in cands:
            for fp in (f'{PH}T_{c}.npy', f'{PV}{c}.npy'):
                if os.path.exists(fp):
                    os.unlink(fp)
        for nm, _, _ in slots:
            for fp in (f'{PH}T_CALIB0_{nm}.npy', f'{PV}CALIB0_{nm}.npy'):
                if os.path.exists(fp):
                    os.unlink(fp)


if __name__ == '__main__':
    main()
