"""Stratified full-train 2-fold splits + Gen-2 SPEC_PROD teacher builder (--addvalid "" --vrep 0).
Zero valid leakage: OOF folds cover all_r3 (and optionally all_r2) inside train_x, blended with
train_tchCT6 using exact quote-age RMS matching from make_g2_splits_and_tch.py.
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
sys.path.insert(0, '/workspace/cx/agy_exp')
from common import D, L, WARM, load, score

sys.path.insert(0, '/dev/shm/agy_v5')
from make_g2_splits_and_tch import _seq_rms, _infer_ck, _blend_and_rescale

SRC_TCH = '/dev/shm/agy_spec/tch'
TCH_DIR = '/dev/shm/agy_v5/tch'
PROD_RUNS = '/dev/shm/agy_v5/prod_runs'


def cmd_splits():
    _, TY = load('train')
    ar3 = np.sort(np.load(f'{SRC_TCH}/all_r3.npy'))
    ar2 = np.sort(np.load(f'{SRC_TCH}/all_r2.npy'))
    cl = np.load('/workspace/cx/data/lt_cluster_train.npy')

    rms3 = _seq_rms(TY, ar3)
    h0_parts, h1_parts = [], []
    n0, n1 = 0, 0
    for c in np.unique(cl[ar3]):
        m = np.flatnonzero(cl[ar3] == c)
        order = m[np.argsort(rms3[m], kind='mergesort')]
        a, b = ar3[order[0::2]], ar3[order[1::2]]
        if n0 <= n1:
            h0_parts.append(a); h1_parts.append(b); n0 += len(a); n1 += len(b)
        else:
            h0_parts.append(b); h1_parts.append(a); n0 += len(b); n1 += len(a)
    r3_h0 = np.sort(np.concatenate(h0_parts))
    r3_h1 = np.sort(np.concatenate(h1_parts))

    rms2 = _seq_rms(TY, ar2)
    order2 = np.argsort(rms2, kind='mergesort')
    r2_h0 = np.sort(ar2[order2[1::2]])
    r2_h1 = np.sort(ar2[order2[0::2]])

    assert len(set(map(int, r3_h0)) & set(map(int, r3_h1))) == 0
    assert len(set(map(int, r2_h0)) & set(map(int, r2_h1))) == 0
    assert np.array_equal(np.sort(np.concatenate([r3_h0, r3_h1])), ar3)
    assert np.array_equal(np.sort(np.concatenate([r2_h0, r2_h1])), ar2)

    os.makedirs(TCH_DIR, exist_ok=True)
    np.save(f'{TCH_DIR}/all_r3_h0.npy', r3_h0)
    np.save(f'{TCH_DIR}/all_r3_h1.npy', r3_h1)
    np.save(f'{TCH_DIR}/all_r2_h0.npy', r2_h0)
    np.save(f'{TCH_DIR}/all_r2_h1.npy', r2_h1)
    print(f'PROD_SPLITS all_r3: h0={len(r3_h0)} h1={len(r3_h1)} | all_r2: h0={len(r2_h0)} h1={len(r2_h1)}', flush=True)


def cmd_build_tch(w15_r3=0.68, w15_r2=0.35, use_r2=0, w_rg=0.50, w_gla=0.50, alpha_r3=0.55, alpha_r2=0.50, out_name='train_tchSPEC_PROD.npy'):
    TX, TY = load('train')
    ct6 = np.load(f'{SRC_TCH}/train_tchCT6.npy', mmap_mode='r')

    r3_h0 = np.load(f'{TCH_DIR}/all_r3_h0.npy')
    r3_h1 = np.load(f'{TCH_DIR}/all_r3_h1.npy')
    ar3 = np.sort(np.concatenate([r3_h0, r3_h1]))

    print(f'Inferring PROD OOF r3 folds (w15={w15_r3:.2f}, w_rg={w_rg:.2f}, w_gla={w_gla:.2f})...', flush=True)
    p_rg_h1 = _infer_ck(f'{PROD_RUNS}/PROD_OOF_RG_r3_h0.pt', TX, r3_h1, 3, w15_r3, use_mir=False)
    p_rg_h0 = _infer_ck(f'{PROD_RUNS}/PROD_OOF_RG_r3_h1.pt', TX, r3_h0, 3, w15_r3, use_mir=False)
    p_gla_h1 = _infer_ck(f'{PROD_RUNS}/PROD_OOF_GLA_r3_h0.pt', TX, r3_h1, 3, w15_r3, use_mir=False)
    p_gla_h0 = _infer_ck(f'{PROD_RUNS}/PROD_OOF_GLA_r3_h1.pt', TX, r3_h0, 3, w15_r3, use_mir=False)

    oof_r3 = np.empty((len(ar3), L, 2), dtype=np.float32)
    idx_h0 = np.searchsorted(ar3, r3_h0)
    idx_h1 = np.searchsorted(ar3, r3_h1)
    assert np.array_equal(ar3[idx_h0], r3_h0) and np.array_equal(ar3[idx_h1], r3_h1)
    oof_r3[idx_h0] = w_rg * p_rg_h0 + w_gla * p_gla_h0
    oof_r3[idx_h1] = w_rg * p_rg_h1 + w_gla * p_gla_h1
    del p_rg_h0, p_rg_h1, p_gla_h0, p_gla_h1

    if use_r2:
        r2_h0 = np.load(f'{TCH_DIR}/all_r2_h0.npy')
        r2_h1 = np.load(f'{TCH_DIR}/all_r2_h1.npy')
        ar2 = np.sort(np.concatenate([r2_h0, r2_h1]))
        print(f'Inferring PROD OOF r2 folds (w15={w15_r2:.2f}, 2-view mirror)...', flush=True)
        p_m_h1 = _infer_ck(f'{PROD_RUNS}/PROD_OOF_M_r2_h0.pt', TX, r2_h1, 2, w15_r2, use_mir=True)
        p_m_h0 = _infer_ck(f'{PROD_RUNS}/PROD_OOF_M_r2_h1.pt', TX, r2_h0, 2, w15_r2, use_mir=True)
        oof_r2 = np.empty((len(ar2), L, 2), dtype=np.float32)
        i2_h0 = np.searchsorted(ar2, r2_h0)
        i2_h1 = np.searchsorted(ar2, r2_h1)
        oof_r2[i2_h0] = p_m_h0
        oof_r2[i2_h1] = p_m_h1
        del p_m_h0, p_m_h1

    out_p = f'{TCH_DIR}/{out_name}'
    tmp_p = f'{TCH_DIR}/.tmp_{out_name}'
    if os.path.exists(tmp_p):
        os.unlink(tmp_p)
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=ct6.shape)
    for i in range(0, ct6.shape[0], 512):
        sl = slice(i, min(ct6.shape[0], i + 512))
        out[sl] = ct6[sl]

    _blend_and_rescale('all_r3', TX, TY, ct6, out, ar3, oof_r3, alpha=alpha_r3)
    if use_r2:
        _blend_and_rescale('all_r2', TX, TY, ct6, out, ar2, oof_r2, alpha=alpha_r2)

    out.flush()
    del out
    os.replace(tmp_p, out_p)
    print(f'Successfully built {out_p}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['splits', 'build_tch'])
    ap.add_argument('--w15_r3', type=float, default=0.68)
    ap.add_argument('--w15_r2', type=float, default=0.35)
    ap.add_argument('--use_r2', type=int, default=0)
    ap.add_argument('--w_rg', type=float, default=0.50)
    ap.add_argument('--w_gla', type=float, default=0.50)
    ap.add_argument('--alpha_r3', type=float, default=0.55)
    ap.add_argument('--alpha_r2', type=float, default=0.50)
    ap.add_argument('--out_name', default='train_tchSPEC_PROD.npy')
    args = ap.parse_args()
    if args.cmd == 'splits':
        cmd_splits()
    else:
        cmd_build_tch(args.w15_r3, args.w15_r2, args.use_r2, args.w_rg, args.w_gla, args.alpha_r3, args.alpha_r2, args.out_name)
