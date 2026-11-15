"""Generation-4F & Generation-5 Cross-Fitted Super-Teacher Builder (`build_ct5.py`):
  1. merge-valid -> builds strictly cross-fitted `valid_tchCT5.npy` (== `valid_tchCT4F.npy`, 143 MB):
       - blends 4-fold OOF `valid_oof5_rg.npy` + `s2:/dev/shm/agy_ct5/valid_oof5_gla.npy`
         with `a_gla = 0.75` on `r3 & cell >= 3` else `0.45`
       - blends OOF5_RGGLA with strictly cross-fitted `r1:/dev/shm/tch/valid_tchCT2F.npy` via `W_CT4`
       - evaluates masked VM scores (`ALL`, `V1`, `V2`, `V2_r0..r3`) comparing `CT2F`, `CT3F`, `OOF5_RG`, `OOF5_GLA`, `OOF5_RGGLA`, `CT4F`
       - asserts `CT4F V2 > CT2F V2` and 100% `np.isfinite`
  2. merge-train -> builds strictly 4-fold OOF `train_tchCT5.npy` (810 MB):
       - streams `s2:/dev/shm/agy_ct5/train_oof5_gla.npy`, `r1:/dev/shm/tch/train_tchCT2.npy`, `r1:/dev/shm/tch/train_cell.npy`
         in 256-seq chunks alongside `train_oof5_rg.npy`
       - computes clean 400-seq `hold` soft-masked score (`ALL` + `r0..r3`) for `CT2`, `OOF5_RG`, `OOF5_GLA`, `OOF5_RGGLA`, `CT5`
       - frees `train_oof5_rg.npy` immediately after writing `train_tchCT5.npy`
"""
import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, load, splits, score
from agy_exp.build_ct4 import W_CT4, open_remote_npy, read_npy_rows
from agy_exp.build_ct5_oof import UNITS, soft_masked_score


def cmd_merge_valid(args):
    os.makedirs(args.outdir, exist_ok=True)
    n_seq = 1873
    rg_p = os.path.join(args.outdir, 'valid_oof5_rg.npy')
    rg = np.asarray(np.load(rg_p, mmap_mode='r'), dtype=np.float32)
    assert rg.shape == (n_seq, L, 2), rg.shape

    gla_st, gla_sh, gla_dt, gla_rb = open_remote_npy('s2', '/dev/shm/agy_ct5/valid_oof5_gla.npy')
    ct2_st, ct2_sh, ct2_dt, ct2_rb = open_remote_npy('r1', '/dev/shm/tch/valid_tchCT2F.npy')
    ct3_st, ct3_sh, ct3_dt, ct3_rb = open_remote_npy('r1', '/dev/shm/tch/valid_tchCT3F.npy')
    cel_st, cel_sh, cel_dt, cel_rb = open_remote_npy('r1', '/dev/shm/tch/valid_cell.npy')
    try:
        assert gla_sh == (n_seq, L, 2), gla_sh
        assert ct2_sh == (n_seq, L, 2), ct2_sh
        assert ct3_sh == (n_seq, L, 2), ct3_sh
        assert cel_sh == (n_seq, L), cel_sh
        gla = read_npy_rows(gla_st, n_seq, (L, 2), gla_dt, gla_rb).astype(np.float32)
        ct2f = read_npy_rows(ct2_st, n_seq, (L, 2), ct2_dt, ct2_rb).astype(np.float32)
        ct3f = read_npy_rows(ct3_st, n_seq, (L, 2), ct3_dt, ct3_rb).astype(np.float32)
        cel = read_npy_rows(cel_st, n_seq, (L,), cel_dt, cel_rb).astype(np.int64)
    finally:
        gla_st.close()
        ct2_st.close()
        ct3_st.close()
        cel_st.close()

    assert np.isfinite(rg).all() and np.isfinite(gla).all() and np.isfinite(ct2f).all()
    reg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    r_c = reg[:, None]
    a_gla = np.where((r_c == 3) & (cel >= 3), np.float32(0.75), np.float32(0.45))[..., None]
    oof5_rggla = (1.0 - a_gla) * rg + a_gla * gla
    w = W_CT4[r_c, cel][..., None]
    ct4f = w * oof5_rggla + (1.0 - w) * ct2f

    assert np.isfinite(ct4f).all(), 'Non-finite CT4F output'
    mean_abs = float(np.abs(ct4f).mean())
    assert 0.005 < mean_abs < 2.0, f'Unexpected mean |CT4F|={mean_abs}'

    tmp_p = os.path.join(args.outdir, 'valid_tchCT5.tmp.npy')
    fin_p = os.path.join(args.outdir, 'valid_tchCT5.npy')
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(n_seq, L, 2))
    out[:] = ct4f.astype(np.float16)
    out.flush()
    del out
    os.replace(tmp_p, fin_p)
    print(f'SAVED {fin_p} mean_abs={mean_abs:.4f}', flush=True)

    _, VY = load('valid')
    VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']
    vy_full = np.asarray(VY)
    vm_full = np.asarray(VM)
    vy_v1, vm_v1 = np.asarray(VY[v1]), np.asarray(VM[v1])
    vy_v2, vm_v2 = np.asarray(VY[v2]), np.asarray(VM[v2])
    rk_v2 = reg[v2]

    cands = [
        ('CT2F', ct2f),
        ('CT3F', ct3f),
        ('OOF5_RG', rg),
        ('OOF5_GLA', gla),
        ('OOF5_RGGLA', oof5_rggla),
        ('CT4F(CT5V)', ct4f),
    ]
    scores_v2 = {}
    print('--- CROSS-FITTED VALID TEACHER SCORES (masked VM; ALL/V1/V2 + V2 per-regime) ---', flush=True)
    print(f"{'MODEL':12s} {'ALL':>8s} {'V1':>8s} {'V2':>8s} | {'V2_r0':>8s} {'V2_r1':>8s} {'V2_r2':>8s} {'V2_r3':>8s}", flush=True)
    for nm, p_full in cands:
        p_full_f = np.asarray(np.asarray(p_full, np.float16), np.float32)
        s_all = score(vy_full, p_full_f, vm_full)[0]
        s_v1 = score(vy_v1, p_full_f[v1], vm_v1)[0]
        p_v2 = p_full_f[v2]
        s_v2 = score(vy_v2, p_v2, vm_v2)[0]
        scores_v2[nm] = s_v2
        rs = [score(vy_v2[rk_v2 == r], p_v2[rk_v2 == r], vm_v2[rk_v2 == r])[0] for r in range(4)]
        print(f'{nm:12s} {s_all:8.5f} {s_v1:8.5f} {s_v2:8.5f} | ' + ' '.join(f'{rv:8.5f}' for rv in rs), flush=True)

    assert scores_v2['CT4F(CT5V)'] > scores_v2['CT2F'], f"CT4F V2 {scores_v2['CT4F(CT5V)']:.5f} <= CT2F V2 {scores_v2['CT2F']:.5f}"
    print(f"CHECK OK: CT4F V2 ({scores_v2['CT4F(CT5V)']:.5f}) > CT2F V2 ({scores_v2['CT2F']:.5f}) (+{(scores_v2['CT4F(CT5V)']-scores_v2['CT2F'])*1e4:.1f} bps)", flush=True)

    if args.free_src and os.path.exists(rg_p):
        os.remove(rg_p)
        print(f'Freed {rg_p}', flush=True)


def cmd_merge_train(args):
    os.makedirs(args.outdir, exist_ok=True)
    n_seq = 10607
    rg_p = os.path.join(args.outdir, 'train_oof5_rg.npy')
    rg_mm = np.load(rg_p, mmap_mode='r')
    assert rg_mm.shape == (n_seq, L, 2), rg_mm.shape

    sp = splits()
    hold = np.sort(sp['hold']).astype(np.int64)
    in_hold = np.zeros(n_seq, dtype=bool)
    in_hold[hold] = True

    gla_st, gla_sh, gla_dt, gla_rb = open_remote_npy('s2', '/dev/shm/agy_ct5/train_oof5_gla.npy')
    ct2_st, ct2_sh, ct2_dt, ct2_rb = open_remote_npy('r1', '/dev/shm/tch/train_tchCT2.npy')
    cel_st, cel_sh, cel_dt, cel_rb = open_remote_npy('r1', '/dev/shm/tch/train_cell.npy')
    assert gla_sh == (n_seq, L, 2), gla_sh
    assert ct2_sh == (n_seq, L, 2), ct2_sh
    assert cel_sh == (n_seq, L), cel_sh

    reg = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UNITS[None]), 1)
    tmp_p = os.path.join(args.outdir, 'train_tchCT5.tmp.npy')
    fin_p = os.path.join(args.outdir, 'train_tchCT5.npy')
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(n_seq, L, 2))

    hold_buf = {k: np.empty((len(hold), L, 2), np.float16) for k in ('ct2', 'rg', 'gla', 'rggla', 'ct5')}
    h_pos = {int(s): i for i, s in enumerate(hold)}
    t0 = time.time()
    try:
        for c0 in range(0, n_seq, args.chunk_seq):
            c1 = min(n_seq, c0 + args.chunk_seq)
            m = c1 - c0
            rg = np.asarray(rg_mm[c0:c1], np.float32)
            gla = read_npy_rows(gla_st, m, (L, 2), gla_dt, gla_rb).astype(np.float32)
            ct2 = read_npy_rows(ct2_st, m, (L, 2), ct2_dt, ct2_rb).astype(np.float32)
            cel = read_npy_rows(cel_st, m, (L,), cel_dt, cel_rb).astype(np.int64)

            assert np.isfinite(rg).all() and np.isfinite(gla).all() and np.isfinite(ct2).all(), f'Non-finite input at {c0}'
            r_c = reg[c0:c1][:, None]
            a_gla = np.where((r_c == 3) & (cel >= 3), np.float32(0.75), np.float32(0.45))[..., None]
            rggla = (1.0 - a_gla) * rg + a_gla * gla
            w = W_CT4[r_c, cel][..., None]
            ct5 = w * rggla + (1.0 - w) * ct2

            assert np.isfinite(ct5).all(), f'Non-finite CT5 output at {c0}'
            mean_abs = float(np.abs(ct5).mean())
            assert 0.005 < mean_abs < 2.0, f'Unexpected mean |CT5|={mean_abs} at {c0}'

            ct5_f16 = ct5.astype(np.float16)
            out[c0:c1] = ct5_f16

            sub_h = np.flatnonzero(in_hold[c0:c1])
            if len(sub_h):
                dst = [h_pos[c0 + int(o)] for o in sub_h]
                hold_buf['ct2'][dst] = ct2[sub_h].astype(np.float16)
                hold_buf['rg'][dst] = rg[sub_h].astype(np.float16)
                hold_buf['gla'][dst] = gla[sub_h].astype(np.float16)
                hold_buf['rggla'][dst] = rggla[sub_h].astype(np.float16)
                hold_buf['ct5'][dst] = ct5_f16[sub_h]

            if c1 == n_seq or (c0 // args.chunk_seq) % 8 == 0:
                print(f'[merge-train] {c1}/{n_seq} mean_abs={mean_abs:.4f} t={time.time() - t0:.1f}s', flush=True)
    finally:
        gla_st.close()
        ct2_st.close()
        cel_st.close()

    out.flush()
    del out, rg_mm
    os.replace(tmp_p, fin_p)
    print(f'SAVED {fin_p} ({n_seq} seqs) t={time.time() - t0:.1f}s', flush=True)

    if args.free_src and os.path.exists(rg_p):
        os.remove(rg_p)
        print(f'Freed {rg_p}', flush=True)

    _, TY = load('train')
    hy = np.asarray(TY[hold], dtype=np.float32)
    hpm = np.asarray(np.load(os.path.join(D, 'train_pm.npy'), mmap_mode='r')[hold], dtype=np.float32)
    hr = reg[hold]
    print('--- CLEAN 400-SEQ OOF HOLD SCORES (soft mask train_pm.npy) ---', flush=True)
    for k_nm, tag in [('ct2', 'CT2'), ('rg', 'OOF5_RG'), ('gla', 'OOF5_GLA'), ('rggla', 'OOF5_RGGLA'), ('ct5', 'CT5_OOF')]:
        hp = np.asarray(hold_buf[k_nm], dtype=np.float32)
        h_all = soft_masked_score(hy, hp, hpm)
        h_rs = [soft_masked_score(hy, hp, hpm, mask_sel=(hr == r)) for r in range(4)]
        print(f'{tag:12s} ALL={h_all:.5f} r={[round(x, 4) for x in h_rs]}', flush=True)
    print('CT5_MERGE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_v = sub.add_parser('merge-valid')
    p_v.add_argument('--outdir', default='/dev/shm/agy_ct5')
    p_v.add_argument('--free_src', type=int, default=1)
    p_t = sub.add_parser('merge-train')
    p_t.add_argument('--outdir', default='/dev/shm/agy_ct5')
    p_t.add_argument('--chunk_seq', type=int, default=256)
    p_t.add_argument('--free_src', type=int, default=1)
    a = ap.parse_args()
    if a.cmd == 'merge-valid':
        cmd_merge_valid(a)
    else:
        cmd_merge_train(a)
