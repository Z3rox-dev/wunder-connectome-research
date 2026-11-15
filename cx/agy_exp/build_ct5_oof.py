"""CT5 4-Fold Out-of-Fold 2-View WorldLOB5 Teacher Inference:
  - valid (1,873 seqs): v2 (937) inferred OOF by fold {0, 1} (--addvalid v1); v1 (936) inferred OOF by fold {2, 3} (--addvalid v2).
  - train (10,607 seqs): each fold validation split tr_val_{k} inferred strictly OOF by OOF5{R|G}_f{k}.
  - All checkpoints evaluated with readout override w15 = [0.0, 0.0, 0.0, 0.85] and exact 2-view Bid/Ask mirror on r1..r3.

Usage:
  build_ct5_oof.py infer --arch {rg,gla} --rundir DIR --folddir /workspace/cx/data/ct5_folds --outdir /dev/shm/agy_ct5
"""
import argparse
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, WARM, CLIP, FASTSCAN, load, splits, score
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from mirror import MirrorT

UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
W15_RO = [0.0, 0.0, 0.0, 0.85]


def load_ro_wlob5(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = {k: v for k, v in ck['cfg'].items() if k != 'arch'}
    assert ck['cfg'].get('arch') == 'wlob5', f'Expected wlob5 arch, got {ck["cfg"]}'
    m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
    m.load_state_dict(ck['sd'], strict=True)
    m.w15.copy_(torch.tensor(W15_RO, device='cuda', dtype=torch.float32))
    m.eval()
    print(f'Loaded {path} | w15={[round(float(x), 3) for x in m.w15]}', flush=True)
    return m


def soft_masked_score(Y, P, PM, mask_sel=None):
    if mask_sel is not None:
        Y, P, PM = Y[mask_sel], P[mask_sel], PM[mask_sel]
    pm = PM.astype(np.float64).copy()
    pm[:, :WARM] = 0.0
    out = []
    for k in range(2):
        y = np.clip(Y[:, :, k].astype(np.float64), -CLIP, CLIP)
        p = np.clip(P[:, :, k].astype(np.float64), -CLIP, CLIP)
        w = np.abs(y) * pm
        s = w.sum()
        if s <= 0:
            out.append(float('nan'))
            continue
        mp = (w * p).sum() / s
        my = (w * y).sum() / s
        cov = (w * (p - mp) * (y - my)).sum() / s
        vp = (w * (p - mp) ** 2).sum() / s
        vy = (w * (y - my) ** 2).sum() / s
        out.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.mean(out))


def infer_pair_chunks(m_a, m_b, X, idx_arr, out_mm, seen, mir, bs, chunk_seq, tag, t0):
    n = len(idx_arr)
    for c0 in range(0, n, chunk_seq):
        c1 = min(n, c0 + chunk_seq)
        sub = idx_arr[c0:c1]
        assert not seen[sub].any(), f'Duplicate index detected in {tag}'
        pa = predict_wlob5(m_a, X, sub, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir, mirreg=(1, 2, 3))
        pb = predict_wlob5(m_b, X, sub, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir, mirreg=(1, 2, 3))
        p = 0.5 * (pa + pb)
        assert np.isfinite(p).all(), f'Non-finite OOF predictions in {tag} chunk {c0}'
        out_mm[sub] = p.astype(np.float16)
        seen[sub] = True
        print(f'[{tag}] {c1}/{n} t={time.time() - t0:.1f}s', flush=True)


def cmd_infer(args):
    FASTSCAN[0] = True
    os.makedirs(args.outdir, exist_ok=True)
    prefix = 'OOF5R' if args.arch == 'rg' else 'OOF5G'
    ck_paths = [os.path.join(args.rundir, f'{prefix}_f{k}.pt') for k in range(4)]
    for p in ck_paths:
        assert os.path.exists(p) and os.path.getsize(p) > 0, f'Missing checkpoint: {p}'

    mir = MirrorT().cuda()
    sp = splits()
    t0 = time.time()

    # Part A: strictly OOF valid (1,873 seqs)
    v_fin = os.path.join(args.outdir, f'valid_oof5_{args.arch}.npy')
    v_tmp = os.path.join(args.outdir, f'valid_oof5_{args.arch}.tmp.npy')
    VX, VY = load('valid')
    assert len(VX) == 1873, VX.shape
    v1 = np.sort(sp['v1']).astype(np.int64)
    v2 = np.sort(sp['v2']).astype(np.int64)
    out_v = np.lib.format.open_memmap(v_tmp, mode='w+', dtype=np.float16, shape=(1873, L, 2))
    v_seen = np.zeros(1873, dtype=bool)

    m0 = load_ro_wlob5(ck_paths[0])
    m1 = load_ro_wlob5(ck_paths[1])
    infer_pair_chunks(m0, m1, VX, v2, out_v, v_seen, mir, args.bs, args.chunk_seq, f'{args.arch}:v2(f0+f1)', t0)
    del m0, m1
    torch.cuda.empty_cache()

    m2 = load_ro_wlob5(ck_paths[2])
    m3 = load_ro_wlob5(ck_paths[3])
    infer_pair_chunks(m2, m3, VX, v1, out_v, v_seen, mir, args.bs, args.chunk_seq, f'{args.arch}:v1(f2+f3)', t0)
    del m2, m3
    torch.cuda.empty_cache()

    assert v_seen.all(), f'Unfilled valid indices: {int((~v_seen).sum())}'
    out_v.flush()
    vp = np.asarray(out_v, dtype=np.float32)
    assert np.isfinite(vp).all(), 'Non-finite valid OOF predictions'
    VM = np.load(os.path.join(D, 'valid_m.npy'), mmap_mode='r')
    vr = np.argmin(np.abs(np.load(os.path.join(D, 'valid_unit.npy'))[:, None] - UNITS[None]), 1)
    vy_np, vm_np = np.asarray(VY), np.asarray(VM)
    s_all = score(vy_np, vp, vm_np)[0]
    s_v1 = score(vy_np[v1], vp[v1], vm_np[v1])[0]
    s_v2 = score(vy_np[v2], vp[v2], vm_np[v2])[0]
    rs = [score(vy_np[v2][vr[v2] == r], vp[v2][vr[v2] == r], vm_np[v2][vr[v2] == r])[0] for r in range(4)]
    print(f'[VALID OOF {args.arch}] ALL={s_all:.5f} V1={s_v1:.5f} V2={s_v2:.5f} V2_r={[round(x, 5) for x in rs]}', flush=True)
    del vp, vy_np, vm_np, VY, VM, VX, out_v
    os.replace(v_tmp, v_fin)
    print(f'SAVED {v_fin} t={time.time() - t0:.1f}s', flush=True)

    # Part B: strictly OOF train (10,607 seqs across folds 0..3)
    t_fin = os.path.join(args.outdir, f'train_oof5_{args.arch}.npy')
    t_tmp = os.path.join(args.outdir, f'train_oof5_{args.arch}.tmp.npy')
    TX, TY = load('train')
    assert len(TX) == 10607, TX.shape
    out_t = np.lib.format.open_memmap(t_tmp, mode='w+', dtype=np.float16, shape=(10607, L, 2))
    t_seen = np.zeros(10607, dtype=bool)

    for k in range(4):
        val_k = np.sort(np.load(os.path.join(args.folddir, f'tr_val_{k}.npy'))).astype(np.int64)
        mk = load_ro_wlob5(ck_paths[k])
        n_k = len(val_k)
        for c0 in range(0, n_k, args.chunk_seq):
            c1 = min(n_k, c0 + args.chunk_seq)
            sub = val_k[c0:c1]
            assert not t_seen[sub].any(), f'Duplicate train index in fold {k}'
            p = predict_wlob5(mk, TX, sub, bs=args.bs, dev='cuda', chunk=2500, amp=True, mir=mir, mirreg=(1, 2, 3))
            assert np.isfinite(p).all(), f'Non-finite train OOF predictions in fold {k} chunk {c0}'
            out_t[sub] = p.astype(np.float16)
            t_seen[sub] = True
            print(f'[{args.arch}:tr_val_{k}] {c1}/{n_k} t={time.time() - t0:.1f}s', flush=True)
        del mk
        torch.cuda.empty_cache()

    assert t_seen.all(), f'Unfilled train indices: {int((~t_seen).sum())}'
    out_t.flush()

    hold = np.sort(sp['hold']).astype(np.int64)
    hp = np.asarray(out_t[hold], dtype=np.float32)
    hy = np.asarray(TY[hold], dtype=np.float32)
    hpm = np.asarray(np.load(os.path.join(D, 'train_pm.npy'), mmap_mode='r')[hold], dtype=np.float32)
    hr = np.argmin(np.abs(np.load(os.path.join(D, 'train_unit.npy'))[hold][:, None] - UNITS[None]), 1)
    h_all = soft_masked_score(hy, hp, hpm)
    h_rs = [soft_masked_score(hy, hp, hpm, mask_sel=(hr == r)) for r in range(4)]
    print(f'[HOLD OOF {args.arch}] ALL={h_all:.5f} r={[round(x, 4) for x in h_rs]}', flush=True)

    del hp, hy, hpm, out_t, TX, TY
    os.replace(t_tmp, t_fin)
    print(f'SAVED {t_fin} t={time.time() - t0:.1f}s', flush=True)
    print(f'INFER_CT5_OOF_DONE {args.arch}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_inf = sub.add_parser('infer')
    p_inf.add_argument('--arch', choices=('rg', 'gla'), required=True)
    p_inf.add_argument('--rundir', required=True)
    p_inf.add_argument('--folddir', default='/workspace/cx/data/ct5_folds')
    p_inf.add_argument('--outdir', default='/dev/shm/agy_ct5')
    p_inf.add_argument('--bs', type=int, default=24)
    p_inf.add_argument('--chunk_seq', type=int, default=384)
    a = ap.parse_args()
    cmd_infer(a)
