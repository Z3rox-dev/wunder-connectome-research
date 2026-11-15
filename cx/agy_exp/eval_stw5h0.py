"""Evaluate STW5H0_s96 (WorldLOB5 RGLRUv5-g80 with hz=0, dist=0.4) on unseen V2 (937 seqs):
  1. Per-regime Unweighted & Quiet-Weighted (1x/3x/5x) vs STW5T_s96 (hz=5) and STW4T_s96.
  2. r0 Teacher Fidelity across age cells (<100, 100..300, 300..1000, >=1000).
  3. Honest V2_even <-> V2_odd CV of blending STQU_2s (MinGRU) + STW5H0_s96 on r0,
     and blending STW5T_s96 + STW5H0_s96 on r1, r2, r3!
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, WARM, CLIP, load, splits
from mirror import MirrorT
from agy_exp.eval_wlob5_gate import (
    compute_quote_age_gpu, sc_slice, pred_cks
)

def eval_regime_cells(p, vy, vm, reg, ages):
    res = {}
    qw = np.where(ages >= 1000, 5.0, np.where(ages >= 300, 3.0, 1.0)).astype(np.float32)
    mq = vm * qw
    res['all_unw'] = common.score(vy, np.ascontiguousarray(p), vm)[0]
    res['all_qw'] = common.score(vy, np.ascontiguousarray(p), mq)[0]
    for r in range(4):
        s = (reg == r)
        res[f'r{r}_unw'] = common.score(vy[s], np.ascontiguousarray(p[s]), vm[s])[0]
        res[f'r{r}_qw'] = common.score(vy[s], np.ascontiguousarray(p[s]), mq[s])[0]
    res['r0_a300_1000'] = sc_slice(vy, p, vm * ((reg == 0)[:, None] & (ages >= 300) & (ages < 1000)))
    res['r1_ge300'] = sc_slice(vy, p, vm * ((reg == 1)[:, None] & (ages >= 300)))
    res['r3_ge1000'] = sc_slice(vy, p, vm * ((reg == 3)[:, None] & (ages >= 1000)))
    return res

def wcorr_pair(p, t):
    return float(np.corrcoef(p.ravel(), t.ravel())[0, 1])

def wcorr_weighted(p, y, m):
    return common.score(y, np.ascontiguousarray(p), m)[0]

def main():
    dev = 'cuda'
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32)
    VUNIT = np.load(D + 'valid_unit.npy')
    UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    reg_all = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)
    sp = splits()
    idx = sp['v2']

    vx = VX[idx]
    vy = np.asarray(VY[idx], dtype=np.float32)
    vm = VM[idx]
    reg = reg_all[idx]

    ages = compute_quote_age_gpu(vx, reg)
    qw = np.where(ages >= 1000, 5.0, np.where(ages >= 300, 3.0, 1.0)).astype(np.float32)
    mir = MirrorT().cuda()

    p_h0 = pred_cks(['STW5H0_s96'], VX, idx)
    p_w5 = pred_cks(['STW5T_s96'], VX, idx)
    p_w5m = pred_cks(['STW5M_s96'], VX, idx, mir_obj=mir)
    p_w4 = pred_cks(['STW4T_s96'], VX, idx)
    p_qu = 0.65 * pred_cks(['STQU_s96'], VX, idx) + 0.35 * pred_cks(['STQU_s197'], VX, idx)

    print('\n================ GATE 2 V2 (937 UNSEEN SEQS): STW5H0_s96 (hz=0) vs STW5T_s96 (hz=5) ================')
    for nm, p in [
        ('STQU_2s (MinGRU)', p_qu),
        ('STW4T_s96 (WL4 hz=5)', p_w4),
        ('STW5T_s96 (WL5 hz=5)', p_w5),
        ('STW5M_s96_2v (WL5 mir)', p_w5m),
        ('STW5H0_s96 (WL5 hz=0)', p_h0),
        ('50% W5T + 50% W5H0', 0.5 * p_w5 + 0.5 * p_h0),
    ]:
        ev = eval_regime_cells(p, vy, vm, reg, ages)
        print(f"{nm:24s} | Unw={ev['all_unw']:.4f} (r0={ev['r0_unw']:.4f} r1={ev['r1_unw']:.4f} r2={ev['r2_unw']:.4f} r3={ev['r3_unw']:.4f}) | "
              f"QuietW={ev['all_qw']:.4f} (r0={ev['r0_qw']:.4f} r1={ev['r1_qw']:.4f} r2={ev['r2_qw']:.4f} r3={ev['r3_qw']:.4f}) | "
              f"r0>=300={ev['r0_a300_1000']:.4f} r1>=300={ev['r1_ge300']:.4f} r3>=1000={ev['r3_ge1000']:.4f}")

    # Teacher fidelity on r0
    for tp in ('/dev/shm/valid_tchTQU.npy', '/dev/shm/cl_r/valid_tchTQU.npy', '/workspace/cx/data/valid_tchTQU.npy'):
        if os.path.exists(tp):
            vt_r0 = np.array(np.load(tp, mmap_mode='r')[idx[reg == 0], WARM:], dtype=np.float32)
            ages_r0 = ages[reg == 0]
            print('\n--- r0 Teacher Fidelity vs TQU ---')
            for nm, p in [('STQU_2s', p_qu), ('STW5T_s96 (hz=5)', p_w5), ('STW5H0_s96 (hz=0)', p_h0)]:
                pr0 = p[reg == 0]
                f_lt100 = wcorr_pair(pr0[ages_r0 < 100], vt_r0[ages_r0 < 100])
                f_100_300 = wcorr_pair(pr0[(ages_r0 >= 100) & (ages_r0 < 300)], vt_r0[(ages_r0 >= 100) & (ages_r0 < 300)])
                f_300_1k = wcorr_pair(pr0[(ages_r0 >= 300) & (ages_r0 < 1000)], vt_r0[(ages_r0 >= 300) & (ages_r0 < 1000)])
                f_ge1k = wcorr_pair(pr0[ages_r0 >= 1000], vt_r0[ages_r0 >= 1000])
                print(f"  {nm:20s}: <100={f_lt100:.4f} | 100..300={f_100_300:.4f} | 300..1000={f_300_1k:.4f} | >=1000={f_ge1k:.4f}")
            break

    # V2_even <-> V2_odd CV on r0 for (1 - w)*STQU_2s + w*STW5H0_s96
    print('\n--- r0 Honest V2_even <-> V2_odd CV: (1-w)*STQU_2s + w*STW5H0_s96 ---')
    m0 = (reg == 0)
    idx0 = np.where(m0)[0]
    ev_i, od_i = idx0[0::2], idx0[1::2]
    ws = np.linspace(0.0, 0.60, 13)
    for w in [0.0, 0.15, 0.25, 0.35, 0.45]:
        bl = (1.0 - w) * p_qu[m0] + w * p_h0[m0]
        u0 = wcorr_weighted(bl, vy[m0], vm[m0])
        q0 = wcorr_weighted(bl, vy[m0], vm[m0] * qw[m0])
        print(f"  w_h0={w:.2f}: r0 Unw={u0:.5f} | r0 QuietW={q0:.5f}")
    best_ev = max(ws, key=lambda w: wcorr_weighted((1-w)*p_qu[ev_i] + w*p_h0[ev_i], vy[ev_i], vm[ev_i]*qw[ev_i]))
    best_od = max(ws, key=lambda w: wcorr_weighted((1-w)*p_qu[od_i] + w*p_h0[od_i], vy[od_i], vm[od_i]*qw[od_i]))
    p_cv = np.zeros_like(p_qu[m0])
    p_cv[0::2] = (1 - best_od) * p_qu[ev_i] + best_od * p_h0[ev_i]
    p_cv[1::2] = (1 - best_ev) * p_qu[od_i] + best_ev * p_h0[od_i]
    print(f"  CV selected w=(ev:{best_ev:.2f}, od:{best_od:.2f}) -> CV Unw={wcorr_weighted(p_cv, vy[m0], vm[m0]):.5f} (vs STQU {wcorr_weighted(p_qu[m0], vy[m0], vm[m0]):.5f}), "
          f"CV QuietW={wcorr_weighted(p_cv, vy[m0], vm[m0]*qw[m0]):.5f} (vs STQU {wcorr_weighted(p_qu[m0], vy[m0], vm[m0]*qw[m0]):.5f})")

if __name__ == '__main__':
    main()
