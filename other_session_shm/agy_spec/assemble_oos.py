"""Assemble exact OOS_RT160_c and candidate OOS_RT118 compositions on hold (400) and v2 (937)
using exact C FE_S[563] quote_age < 100 gating and MG_rec recovered from OOS_RT146_c/OOS_RT150_c.
"""
import os
import sys
import numpy as np

sys.path.insert(0, '/workspace/cx')
from common import D, L, splits

UN = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)
PH = '/dev/shm/pred_hold/'
PV = '/dev/shm/pred_v2/'


def load_gate_r0(tag):
    if tag == 'hold':
        idx = np.sort(splits()['hold'])
        x_mm = np.load(D + 'train_x.npy', mmap_mode='r')
        u = np.load(D + 'train_unit.npy')[idx]
    else:
        idx = np.sort(splits()['v2'])
        x_mm = np.load(D + 'valid_x.npy', mmap_mode='r')
        u = np.load(D + 'valid_unit.npy')[idx]
    reg = np.argmin(np.abs(u[:, None] - UN[None]), 1)
    q0 = np.flatnonzero(reg == 0)
    gate = np.zeros((len(q0), L, 1), dtype=bool)
    pos = np.arange(L)
    for k, gi in enumerate(q0):
        seq = idx[gi]
        ev = np.asarray(x_mm[seq, :, 110], dtype=np.float32) < -5.0
        last = np.maximum.accumulate(np.where(ev, pos, -1))
        age = np.where(last >= 0, pos - last, 99999)
        gate[k, :, 0] = (age < 100)
    return reg, q0, gate


def assemble(tag, out_name, r0_wl, r0_w, r1_spec, r2_spec, r3_spec):
    reg, q0, gate = load_gate_r0(tag)
    if tag == 'hold':
        r146 = np.load(PH + 'T_OOS_RT146_c.npy', mmap_mode='r')
        r150 = np.load(PH + 'T_OOS_RT150_c.npy', mmap_mode='r')
        ldr = lambda n: np.load(PH + 'T_' + n + '.npy', mmap_mode='r')
        out_p = PH + 'T_' + out_name + '.npy'
    else:
        r146 = np.load(PV + 'OOS_RT146_c.npy', mmap_mode='r')
        r150 = np.load(PV + 'OOS_RT150_c.npy', mmap_mode='r')
        ldr = lambda n: np.load(PV + n + '.npy', mmap_mode='r')
        out_p = PV + out_name + '.npy'

    out = np.zeros_like(r150, dtype=np.float16)
    mg = (0.85 * np.asarray(r146[q0], np.float32) - 0.50 * np.asarray(r150[q0], np.float32)) / 0.35
    w0 = np.asarray(ldr(r0_wl)[q0], np.float32)
    out[q0] = np.clip(np.where(gate, r0_w * w0 + (1.0 - r0_w) * mg, mg), -2.0, 2.0).astype(np.float16)

    for r, spec in ((1, r1_spec), (2, r2_spec), (3, r3_spec)):
        qr = np.flatnonzero(reg == r)
        acc = np.zeros((len(qr), L, 2), dtype=np.float32)
        for nm, wt in spec:
            acc += wt * np.asarray(ldr(nm)[qr], np.float32)
        out[qr] = np.clip(acc, -2.0, 2.0).astype(np.float16)
    np.save(out_p, out)
    print('Saved', out_p, flush=True)


if __name__ == '__main__':
    # Usage mode for quick tests from CLI or imported
    pass
