#!/usr/bin/env python3
"""DECISIVE OUT-OF-PERIOD TEST (TRAIN -> VALID, 0% valid touched in fit!):
1. Fits [tr_imb0_ep, cum_e1_ep] strictly on TRAIN (against pure train-only teacher TQ0)
   and compares TRAIN-period betas vs VALID-period (V1) betas!
2. Evaluates TRAIN-fitted betas ZERO-SHOT on ALL 1,873 VALID sequences (TQ0_valid)
   AND on unseen-V2 students, decomposing Global wcorr vs Within-Sequence wcorr!
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, WARM, CLIP, load, splits, FASTSCAN
from agy_exp.eval_w4m_and_ep_v2 import fast_wpc, boot_diff_wpc, decode_ep_gpu, infer_1v_v2

FASTSCAN[0] = True
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)


def within_seq_wpc(y, p, m):
    """Weighted Pearson after centering BOTH y and p within each sequence separately."""
    total = 0.0
    for k in range(2):
        yk = y[..., k].astype(np.float64)
        pk = p[..., k].astype(np.float64)
        wk = (m * np.abs(yk)).astype(np.float64)
        sw_s = wk.sum(axis=1, keepdims=True)
        valid_s = sw_s > 1e-12
        my_s = np.where(valid_s, (wk * yk).sum(axis=1, keepdims=True) / np.maximum(sw_s, 1e-12), 0.0)
        mp_s = np.where(valid_s, (wk * pk).sum(axis=1, keepdims=True) / np.maximum(sw_s, 1e-12), 0.0)
        dy = yk - my_s
        dp = pk - mp_s
        cov = (wk * dy * dp).sum()
        vy = (wk * dy * dy).sum()
        vp = (wk * dp * dp).sum()
        total += cov / np.sqrt(max(vy * vp, 1e-30))
    return 0.5 * total


def main():
    t0 = time.time()
    # 1. Load TRAIN (stratified 2400 sequences across all 4 regimes for fast 25s GPU decode)
    TX, TY_raw = load('train')
    treg = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UNITS[None]), 1)
    TM_pm = np.load(D + 'train_pm.npy', mmap_mode='r')
    TQ0_tr = np.load('/dev/shm/train_tchTQ0.npy', mmap_mode='r')

    rng = np.random.default_rng(123)
    tr_sub = []
    for r in range(4):
        ir = np.where(treg == r)[0]
        tr_sub.append(rng.choice(ir, size=min(600, len(ir)), replace=False))
    tr_sub = np.sort(np.concatenate(tr_sub))

    TX_s = TX[tr_sub]
    TY_s = np.clip(np.asarray(TY_raw[tr_sub, WARM:], dtype=np.float32), -CLIP, CLIP)
    TM_s = np.asarray(TM_pm[tr_sub, WARM:], dtype=np.float32)
    TP_s = np.clip(np.asarray(TQ0_tr[tr_sub, WARM:], dtype=np.float32), -CLIP, CLIP)
    treg_s = treg[tr_sub]

    F_tr, age_tr = decode_ep_gpu(TX_s, treg_s)
    wg_tr = np.clip((age_tr - 150.0) / 300.0, 0.0, 1.0).astype(np.float32)
    Fg_tr = F_tr[..., :2] * wg_tr[:, :, None]

    betas_train = {}
    for r in range(4):
        mr = (treg_s == r)
        res = (TY_s[mr] - TP_s[mr]).reshape(-1)
        w = (TM_s[mr, :, None] * np.abs(TY_s[mr])).reshape(-1)
        keep = w > 1e-6
        wk = w[keep].astype(np.float64)
        f_ = Fg_tr[mr].reshape(-1, 2)
        X_ = np.stack([f_, -f_], axis=1).reshape(-1, 2)[keep].astype(np.float64)
        A = (X_ * wk[:, None]).T @ X_ + 500.0 * np.eye(2)
        b = (X_ * wk[:, None]).T @ res[keep].astype(np.float64)
        betas_train[r] = np.linalg.solve(A, b)

    # 2. Load VALID & pure train-only TQ0_valid
    VX, VY_raw = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:, WARM:], dtype=np.float32)
    VY = np.clip(np.asarray(VY_raw[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    vcl = np.load(D + 'lt_cluster_valid.npy')
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']
    TQ0_va = np.clip(np.asarray(np.load('/dev/shm/valid_tchTQ0.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)

    F_va, age_va = decode_ep_gpu(VX, vreg)
    wg_va = np.clip((age_va - 150.0) / 300.0, 0.0, 1.0).astype(np.float32)
    Fg_va = F_va[..., :2] * wg_va[:, :, None]
    qw = np.where(age_va >= 1000, 5.0, np.where(age_va >= 300, 3.0, 1.0)).astype(np.float32)
    MW = VM * qw * np.where(vreg == 3, 1.4, 1.0)[:, None].astype(np.float32)

    betas_v1 = {}
    for r in range(4):
        mr = v1[vreg[v1] == r]
        res = (VY[mr] - TQ0_va[mr]).reshape(-1)
        w = (VM[mr, :, None] * np.abs(VY[mr])).reshape(-1)
        keep = w > 1e-6
        wk = w[keep].astype(np.float64)
        f_ = Fg_va[mr].reshape(-1, 2)
        X_ = np.stack([f_, -f_], axis=1).reshape(-1, 2)[keep].astype(np.float64)
        A = (X_ * wk[:, None]).T @ X_ + 500.0 * np.eye(2)
        b = (X_ * wk[:, None]).T @ res[keep].astype(np.float64)
        betas_v1[r] = np.linalg.solve(A, b)

    print(f'\n=== 1. CROSS-PERIOD BETA INVARIANCE CHECK (TRAIN vs VALID-V1, [tr_imb0_ep, cum_e1_ep]) ===', flush=True)
    for r in range(4):
        bt = betas_train[r]
        bv = betas_v1[r]
        print(f'  r{r}: TRAIN_betas = [{bt[0]:+.4f}, {bt[1]:+.4f}]  |  VALID_V1_betas = [{bv[0]:+.4f}, {bv[1]:+.4f}]', flush=True)

    # Apply STRICTLY TRAIN-FITTED betas zero-shot to ALL 1,873 VALID sequences on pure train-only TQ0_valid!
    P_new = TQ0_va.copy()
    for r in range(4):
        mr = (vreg == r)
        d = Fg_va[mr] @ betas_train[r].astype(np.float32)
        P_new[mr, :, 0] = np.clip(P_new[mr, :, 0] + d, -CLIP, CLIP)
        P_new[mr, :, 1] = np.clip(P_new[mr, :, 1] - d, -CLIP, CLIP)

    print('\n=== 2. 100% OUT-OF-PERIOD ZERO-SHOT (FIT ON TRAIN -> EVAL ON ALL 1,873 VALID SEQS, TQ0 BASE) ===', flush=True)
    for lbl, mask_s in [
        ('ALL valid (1873)', np.ones(len(vreg), dtype=bool)),
        ('r0 valid', vreg == 0),
        ('r1 valid', vreg == 1),
        ('r2 valid', vreg == 2),
        ('r3 ALL (697)', vreg == 3),
        ('r3 NO-c1 (c0+c2)', (vreg == 3) & (vcl != 1)),
        ('r3 c0', (vreg == 3) & (vcl == 0)),
        ('r3 c1', (vreg == 3) & (vcl == 1)),
        ('r3 c2', (vreg == 3) & (vcl == 2)),
    ]:
        bu = fast_wpc(VY[mask_s], TQ0_va[mask_s], VM[mask_s])
        nu = fast_wpc(VY[mask_s], P_new[mask_s], VM[mask_s])
        bt = fast_wpc(VY[mask_s], TQ0_va[mask_s], MW[mask_s])
        nt = fast_wpc(VY[mask_s], P_new[mask_s], MW[mask_s])
        bw = within_seq_wpc(VY[mask_s], TQ0_va[mask_s], VM[mask_s])
        nw = within_seq_wpc(VY[mask_s], P_new[mask_s], VM[mask_s])
        m_u, s_u = boot_diff_wpc(VY[mask_s], P_new[mask_s], TQ0_va[mask_s], VM[mask_s], n_boot=400)
        m_t, s_t = boot_diff_wpc(VY[mask_s], P_new[mask_s], TQ0_va[mask_s], MW[mask_s], n_boot=400)
        print(f'  {lbl:<18} | Unw:{nu-bu:+.5f} ({m_u:+.5f}+-{s_u:.5f}) | TW:{nt-bt:+.5f} ({m_t:+.5f}+-{s_t:.5f}) | WithinSeq_Unw:{nw-bw:+.5f}', flush=True)


if __name__ == '__main__':
    main()
