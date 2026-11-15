"""Stratified OOF 2-fold splits + Gen-2 SPEC OOS teacher builder (OOF + CT6 blend, quote-age RMS matched)."""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
sys.path.insert(0, '/workspace/cx/agy_exp')
from common import D, L, WARM, load, score, splits
from mirror import MirrorT
from train_wlob5_spec import WorldLOB5Net, predict_wlob5

TCH_DIR = '/dev/shm/agy_v5/tch'
SRC_TCH = '/dev/shm/agy_spec/tch'
RUNS_DIR = '/dev/shm/agy_v5/runs'


def _seq_rms(TY, idx):
    out = np.zeros(len(idx), dtype=np.float64)
    for i in range(0, len(idx), 256):
        y = np.asarray(TY[idx[i:i + 256], WARM:, :], dtype=np.float32)
        out[i:i + 256] = np.sqrt(np.mean(y * y, axis=(1, 2)))
    return out


def cmd_splits():
    _, TY = load('train')
    sp = splits()
    hold_set = set(map(int, sp['hold']))
    fr3 = np.sort(np.load(f'{SRC_TCH}/fit_r3.npy'))
    fr2 = np.sort(np.load(f'{SRC_TCH}/fit_r2.npy'))
    cl = np.load('/workspace/cx/data/lt_cluster_train.npy')

    # Stratify fit_r3 by (lt_cluster_train, target RMS) balancing odd-sized clusters -> exact 2183/2183
    rms3 = _seq_rms(TY, fr3)
    h0_parts, h1_parts = [], []
    n0, n1 = 0, 0
    for c in np.unique(cl[fr3]):
        m = np.flatnonzero(cl[fr3] == c)
        order = m[np.argsort(rms3[m], kind='mergesort')]
        a, b = fr3[order[0::2]], fr3[order[1::2]]
        if n0 <= n1:
            h0_parts.append(a); h1_parts.append(b); n0 += len(a); n1 += len(b)
        else:
            h0_parts.append(b); h1_parts.append(a); n0 += len(b); n1 += len(a)
    r3_h0 = np.sort(np.concatenate(h0_parts))
    r3_h1 = np.sort(np.concatenate(h1_parts))

    # Stratify fit_r2 by target RMS
    rms2 = _seq_rms(TY, fr2)
    order2 = np.argsort(rms2, kind='mergesort')
    r2_h0 = np.sort(fr2[order2[1::2]])
    r2_h1 = np.sort(fr2[order2[0::2]])

    # Safety assertions
    assert len(r3_h0) == 2183 and len(r3_h1) == 2183
    assert len(r2_h0) == 1686 and len(r2_h1) == 1687
    assert len(set(map(int, r3_h0)) & set(map(int, r3_h1))) == 0
    assert len(set(map(int, r2_h0)) & set(map(int, r2_h1))) == 0
    assert np.array_equal(np.sort(np.concatenate([r3_h0, r3_h1])), fr3)
    assert np.array_equal(np.sort(np.concatenate([r2_h0, r2_h1])), fr2)
    assert len(set(map(int, fr3)) & hold_set) == 0
    assert len(set(map(int, fr2)) & hold_set) == 0

    np.save(f'{TCH_DIR}/fit_r3_h0.npy', r3_h0)
    np.save(f'{TCH_DIR}/fit_r3_h1.npy', r3_h1)
    np.save(f'{TCH_DIR}/fit_r2_h0.npy', r2_h0)
    np.save(f'{TCH_DIR}/fit_r2_h1.npy', r2_h1)

    for tag, arr in [('fit_r3_h0', r3_h0), ('fit_r3_h1', r3_h1)]:
        u, cnt = np.unique(cl[arr], return_counts=True)
        print(f'{tag}: n={len(arr)}, clusters={dict(zip(u.tolist(), cnt.tolist()))}, rms_mean={_seq_rms(TY, arr).mean():.5f}')
    for tag, arr in [('fit_r2_h0', r2_h0), ('fit_r2_h1', r2_h1)]:
        print(f'{tag}: n={len(arr)}, rms_mean={_seq_rms(TY, arr).mean():.5f}')


def _infer_ck(ck_path, TX, idx, reg_idx, w15_val, use_mir=False):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    cfg = {k: v for k, v in ck['cfg'].items() if k != 'arch'}
    m = WorldLOB5Net(ck['dscale'], **cfg)
    m.load_state_dict(ck['sd'], strict=True)
    m.w15[reg_idx] = float(w15_val)
    m = m.cuda().eval()
    mir = MirrorT().cuda() if use_mir else None
    p = predict_wlob5(m, TX, idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=mir, mirreg=(reg_idx,))
    del m, ck
    torch.cuda.empty_cache()
    return p


def _quote_age(TX, seq_idx):
    n = len(seq_idx)
    age = np.empty((n, L), dtype=np.int32)
    pos = np.arange(L, dtype=np.int32)
    for i, seq in enumerate(seq_idx):
        ev = np.asarray(TX[seq, :, 110], dtype=np.float32) < -5.0
        last = np.maximum.accumulate(np.where(ev, pos, -1))
        age[i] = np.where(last >= 0, pos - last, 99999)
    return age


def _blend_and_rescale(tag, TX, TY, ct6, out, seq_idx, oof_pred, alpha):
    age = _quote_age(TX, seq_idx)
    p_ct6 = np.asarray(ct6[seq_idx], dtype=np.float32)
    p_blend = alpha * oof_pred + (1.0 - alpha) * p_ct6

    buckets = [
        ('lt100', age < 100),
        ('100_299', (age >= 100) & (age < 300)),
        ('ge300', age >= 300),
    ]
    scales = {}
    p_scaled = np.empty_like(p_blend)
    post_mask = np.zeros_like(age, dtype=bool)
    post_mask[:, WARM:] = True

    for bname, bm in buckets:
        m_eval = bm & post_mask
        s_ch = []
        for k in range(2):
            v_ct6 = p_ct6[..., k][m_eval]
            v_raw = p_blend[..., k][m_eval]
            r_ct6 = float(np.sqrt(np.mean(v_ct6 * v_ct6)))
            r_raw = float(np.sqrt(np.mean(v_raw * v_raw)))
            sc = r_ct6 / max(r_raw, 1e-8)
            p_scaled[..., k][bm] = p_blend[..., k][bm] * sc
            s_ch.append(round(sc, 5))
        scales[bname] = s_ch

    p_clip = np.clip(p_scaled, -4.0, 4.0).astype(np.float16)
    assert np.isfinite(p_clip).all()
    out[seq_idx] = p_clip

    y_sub = np.asarray(TY[seq_idx], dtype=np.float32)
    s_ct6, _ = score(y_sub, p_ct6)
    s_oof, _ = score(y_sub, oof_pred)
    s_new, _ = score(y_sub, p_clip.astype(np.float32))
    print(f'[{tag}] n={len(seq_idx)} alpha={alpha:.2f} | CT6={s_ct6:.5f} OOF={s_oof:.5f} SPEC_OOS={s_new:.5f} | scales={scales}', flush=True)


def cmd_build_tch():
    TX, TY = load('train')
    sp = splits()
    ct6 = np.load(f'{TCH_DIR}/train_tchCT6.npy', mmap_mode='r')

    r3_h0 = np.load(f'{TCH_DIR}/fit_r3_h0.npy')
    r3_h1 = np.load(f'{TCH_DIR}/fit_r3_h1.npy')
    fr3 = np.sort(np.concatenate([r3_h0, r3_h1]))

    r2_h0 = np.load(f'{TCH_DIR}/fit_r2_h0.npy')
    r2_h1 = np.load(f'{TCH_DIR}/fit_r2_h1.npy')
    fr2 = np.sort(np.concatenate([r2_h0, r2_h1]))

    print('Inferring OOF r3 folds (w15=0.68)...', flush=True)
    p_rg_h1 = _infer_ck(f'{RUNS_DIR}/OOS_RG_r3_h0.pt', TX, r3_h1, 3, 0.68, use_mir=False)
    p_rg_h0 = _infer_ck(f'{RUNS_DIR}/OOS_RG_r3_h1.pt', TX, r3_h0, 3, 0.68, use_mir=False)
    p_gla_h1 = _infer_ck(f'{RUNS_DIR}/OOS_GLA_r3_h0.pt', TX, r3_h1, 3, 0.68, use_mir=False)
    p_gla_h0 = _infer_ck(f'{RUNS_DIR}/OOS_GLA_r3_h1.pt', TX, r3_h0, 3, 0.68, use_mir=False)

    oof_r3 = np.empty((len(fr3), L, 2), dtype=np.float32)
    idx_h0_in_fr3 = np.searchsorted(fr3, r3_h0)
    idx_h1_in_fr3 = np.searchsorted(fr3, r3_h1)
    assert np.array_equal(fr3[idx_h0_in_fr3], r3_h0) and np.array_equal(fr3[idx_h1_in_fr3], r3_h1)
    oof_r3[idx_h0_in_fr3] = 0.50 * p_rg_h0 + 0.50 * p_gla_h0
    oof_r3[idx_h1_in_fr3] = 0.50 * p_rg_h1 + 0.50 * p_gla_h1
    del p_rg_h0, p_rg_h1, p_gla_h0, p_gla_h1

    print('Inferring OOF r2 folds (w15=0.15, 2-view mirror)...', flush=True)
    p_m_h1 = _infer_ck(f'{RUNS_DIR}/OOS_M_r2_h0.pt', TX, r2_h1, 2, 0.15, use_mir=True)
    p_m_h0 = _infer_ck(f'{RUNS_DIR}/OOS_M_r2_h1.pt', TX, r2_h0, 2, 0.15, use_mir=True)
    oof_r2 = np.empty((len(fr2), L, 2), dtype=np.float32)
    idx_h0_in_fr2 = np.searchsorted(fr2, r2_h0)
    idx_h1_in_fr2 = np.searchsorted(fr2, r2_h1)
    assert np.array_equal(fr2[idx_h0_in_fr2], r2_h0) and np.array_equal(fr2[idx_h1_in_fr2], r2_h1)
    oof_r2[idx_h0_in_fr2] = p_m_h0
    oof_r2[idx_h1_in_fr2] = p_m_h1
    del p_m_h0, p_m_h1

    out_p = f'{TCH_DIR}/train_tchSPEC_OOS.npy'
    tmp_p = f'{TCH_DIR}/.tmp_train_tchSPEC_OOS.npy'
    if os.path.exists(tmp_p):
        os.unlink(tmp_p)
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=ct6.shape)
    for i in range(0, ct6.shape[0], 512):
        sl = slice(i, min(ct6.shape[0], i + 512))
        out[sl] = ct6[sl]

    _blend_and_rescale('fit_r3', TX, TY, ct6, out, fr3, oof_r3, alpha=0.55)
    _blend_and_rescale('fit_r2', TX, TY, ct6, out, fr2, oof_r2, alpha=0.50)

    # Assert holdout rows are bit-identical to CT6
    hold = np.sort(sp['hold'])
    assert np.array_equal(out[hold], ct6[hold]), 'hold rows modified!'
    out.flush()
    del out
    os.replace(tmp_p, out_p)

    v_link = f'{TCH_DIR}/valid_tchSPEC_OOS.npy'
    if os.path.lexists(v_link):
        os.unlink(v_link)
    os.symlink(f'{SRC_TCH}/valid_tchCT6F.npy', v_link)
    print(f'Successfully built {out_p} and {v_link}; holdout parity exact.', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['splits', 'build_tch'])
    args = ap.parse_args()
    if args.cmd == 'splits':
        cmd_splits()
    else:
        cmd_build_tch()
