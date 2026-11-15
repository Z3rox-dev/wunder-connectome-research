"""Gen-5 Born-Again Strictly Leak-Free Super-Teacher Builder (CT7B):
  - Zero exposure to tr_hold (400 held-out train seqs), V1 (tuning alpha only on V1), or V2 (937 held-out valid seqs).
  - Solo-fit models (trained strictly on fit = 10,207 train seqs):
      RG_SOLO  = 0.40 * STW5C6N_s96 + 0.30 * STW5CT4N_s96 + 0.30 * STW5CT4N_s197
      GLA_SOLO = STW5GCT4N_s197
      MA_SOLO  = 0.50 * MA15CT4N_s96 + 0.50 * MA25CT4N_s197
    All WorldLOB5 models run 1-view unmirrored (mir=None) with optimal w15=[0.30, 0.00, 0.15, 0.55].
  - Per-cell blend:
      a_gla = 0.55 on (reg == 3 & cell >= 3) else 0.35
      W5_SOLO = (1 - a_gla) * RG_SOLO + a_gla * GLA_SOLO
      ENS_SOLO = W_SOLO[reg, cell] * W5_SOLO + (1 - W_SOLO[reg, cell]) * MA_SOLO
  - Subcommands:
      valid             -> infers valid (1873), tunes alpha_solo[reg] on V1 only, verifies V2 & V2_gnoc1, writes valid_tchCT7BF.npy
      infer-train-shard -> infers [s0, s1) train shard + saves partial tr_hold slices
      merge-train       -> blends train shards + train_tchCT6 via alpha_solo[reg], writes train_tchCT7B.npy & full tr_hold files
"""
import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, WARM, CLIP, FASTSCAN, load, splits, Net, predict
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from agy_exp.build_ct4 import SSH_HOSTS, open_remote_npy, read_npy_rows
from agy_exp.build_ct5_oof import UNITS, soft_masked_score

W15_OPT = [0.30, 0.00, 0.15, 0.55]
EDG = np.array([20, 100, 300, 1000], dtype=np.int32)

# Solo-fit models trained strictly on splits()['fit']
SOLO_SPECS = [
    ('STW5C6N_s96',    '/workspace/cx/agy_exp/runs/STW5C6N_s96.pt',    True),
    ('STW5CT4N_s96',   '/workspace/cx/agy_exp/runs/STW5CT4N_s96.pt',   True),
    ('STW5CT4N_s197',  '/workspace/cx/agy_exp/runs/STW5CT4N_s197.pt',  True),
    ('STW5GCT4N_s197', '/workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt', True),
    ('MA15CT4N_s96',   '/workspace/cx/runs/MA15CT4N_s96.pt',           False),
    ('MA25CT4N_s197',  '/workspace/cx/runs/MA25CT4N_s197.pt',          False),
]

W_SOLO = np.array([
    [0.65, 0.65, 0.55, 0.25, 0.20],  # r0
    [0.85, 0.85, 0.80, 0.75, 0.50],  # r1
    [0.88, 0.88, 0.82, 0.70, 0.60],  # r2
    [0.88, 0.88, 0.85, 0.85, 0.80],  # r3
], dtype=np.float32)


def calc_cell_chunk(X_chunk):
    """Exact causal quote-age bucket from X[:, :, 110] < -5."""
    n = len(X_chunk)
    pos = np.arange(L, dtype=np.int32)[None, :]
    ev = np.asarray(X_chunk[:, :, 110], dtype=np.float32) < -5.0
    last = np.maximum.accumulate(np.where(ev, pos, -1), axis=1)
    age = np.where(last >= 0, pos - last, 99999)
    return np.digitize(age, EDG).astype(np.int64)


def calc_reg_array(unit_path):
    u = np.load(unit_path)
    return np.argmin(np.abs(u[:, None] - UNITS[None]), axis=1)


def load_solo_model(ck_path, is_wl5):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.pop('arch', 'std')
    if is_wl5:
        assert arch == 'wlob5', f'{ck_path}: expected wlob5, got {arch}'
        m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        with torch.no_grad():
            m.w15.copy_(torch.tensor(W15_OPT, dtype=torch.float32, device='cuda'))
        m.eval()
        return m, (lambda mod, X, idx: predict_wlob5(mod, X, idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None))
    q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
    m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda()
    m.load_state_dict(ck['sd'], strict=True)
    m.eval()
    return m, (lambda mod, X, idx: predict(mod, X, idx, bs=32, chunk=5000))


def ck_path_for(name, default_path, ckdir):
    if ckdir:
        return os.path.join(ckdir, f'{name}.pt')
    return default_path


def v2_metric(Y, P, M, mask_sel=None):
    """Exact masked wcorr matching eval_v2_agy.py / fx_vj.py (CLIP=2.0, WARM=99)."""
    if mask_sel is not None:
        Y, P, M = Y[mask_sel], P[mask_sel], M[mask_sel]
    pm = M.astype(np.float64).copy()
    pm[:, :WARM] = 0.0
    out = []
    for k in range(2):
        y = np.clip(np.asarray(Y[:, :, k], dtype=np.float64), -CLIP, CLIP)
        p = np.clip(np.asarray(P[:, :, k], dtype=np.float64), -CLIP, CLIP)
        w = np.abs(y) * np.where(pm > 0, 1.0, 0.0)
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


def combine_solo(preds, r_arr, cel_arr):
    rg = (
        0.40 * preds['STW5C6N_s96'].astype(np.float32)
        + 0.30 * preds['STW5CT4N_s96'].astype(np.float32)
        + 0.30 * preds['STW5CT4N_s197'].astype(np.float32)
    )
    gla = preds['STW5GCT4N_s197'].astype(np.float32)
    ma = 0.50 * preds['MA15CT4N_s96'].astype(np.float32) + 0.50 * preds['MA25CT4N_s197'].astype(np.float32)

    rc = r_arr[:, None]
    a_gla = np.where((rc == 3) & (cel_arr >= 3), np.float32(0.55), np.float32(0.35))[..., None]
    w5 = (1.0 - a_gla) * rg + a_gla * gla
    w_sol = W_SOLO[rc, cel_arr][..., None]
    return w_sol * w5 + (1.0 - w_sol) * ma


def cmd_valid(args):
    FASTSCAN[0] = True
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs('/dev/shm/pred_v2', exist_ok=True)
    n_seq = 1873
    sp = splits()
    v1 = np.sort(sp['v1'])
    v2 = np.sort(sp['v2'])
    idx_all = np.arange(n_seq, dtype=np.int64)

    VX, VY = load('valid')
    assert len(VX) == n_seq, len(VX)
    cel_calc = calc_cell_chunk(VX)

    cel_st, cel_sh, cel_dt, cel_rb = open_remote_npy('r1', '/dev/shm/tch/valid_cell.npy')
    ct3_st, ct3_sh, ct3_dt, ct3_rb = open_remote_npy('r1', '/dev/shm/tch/valid_tchCT3F.npy')
    ct6_st, ct6_sh, ct6_dt, ct6_rb = open_remote_npy('r1', '/workspace/tch_oof/ct6/valid_tchCT6.npy')
    try:
        assert cel_sh == (n_seq, L) and ct3_sh == (n_seq, L, 2) and ct6_sh == (n_seq, L, 2)
        cel_r1 = read_npy_rows(cel_st, n_seq, (L,), cel_dt, cel_rb).astype(np.int64)
        ct3f = read_npy_rows(ct3_st, n_seq, (L, 2), ct3_dt, ct3_rb).astype(np.float32)
        ct6 = read_npy_rows(ct6_st, n_seq, (L, 2), ct6_dt, ct6_rb).astype(np.float32)
    finally:
        cel_st.close()
        ct3_st.close()
        ct6_st.close()

    cell_mismatch = int((cel_calc != cel_r1).sum())
    print(f'valid cell causal parity vs r1 valid_cell.npy: mismatches={cell_mismatch}', flush=True)
    assert cell_mismatch == 0, f'Causal cell mismatch: {cell_mismatch}'

    ct4f = np.asarray(np.load('/dev/shm/agy_ct4/valid_tchCT4F.npy', mmap_mode='r'), dtype=np.float32)
    assert ct4f.shape == (n_seq, L, 2)

    preds = {}
    t0 = time.time()
    for name, def_p, is_wl5 in SOLO_SPECS:
        ck_p = ck_path_for(name, def_p, args.ckdir)
        m, pred_fn = load_solo_model(ck_p, is_wl5)
        p = pred_fn(m, VX, idx_all)
        assert np.isfinite(p).all(), f'Non-finite valid pred for {name}'
        preds[name] = p.astype(np.float16)
        v2_name = f'{name}_w15' if is_wl5 else name
        np.save(f'/dev/shm/pred_v2/{v2_name}.npy', preds[name][v2])
        print(f'[valid] {name:16s} saved /dev/shm/pred_v2/{v2_name}.npy ({time.time() - t0:.1f}s)', flush=True)
        del m
        torch.cuda.empty_cache()

    reg = calc_reg_array(D + 'valid_unit.npy')
    ens_solo = combine_solo(preds, reg, cel_r1)
    assert np.isfinite(ens_solo).all()

    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r'))
    CLU = np.load(D + 'lt_cluster_valid.npy')
    vy = np.asarray(VY)

    vy_v1, vm_v1, rk_v1 = vy[v1], VM[v1], reg[v1]
    vy_v2, vm_v2, rk_v2, clu_v2 = vy[v2], VM[v2], reg[v2], CLU[v2]

    # Tune alpha_solo per regime ONLY on V1
    cands_a = [0.50, 0.60, 0.65, 0.70, 0.75]
    alpha_solo = []
    es_v1 = np.asarray(ens_solo[v1].astype(np.float16), np.float32)
    c4_v1 = np.asarray(ct4f[v1].astype(np.float16), np.float32)
    print('--- V1-ONLY ALPHA TUNING (alpha * ENS_SOLO + (1 - alpha) * valid_tchCT4F) ---', flush=True)
    for r in range(4):
        sel_r = (rk_v1 == r)
        best_a, best_s = None, -1.0
        row_s = []
        for a in cands_a:
            p = a * es_v1 + (1.0 - a) * c4_v1
            s = v2_metric(vy_v1, p, vm_v1, sel_r)
            row_s.append(f'{a:.2f}:{s:.5f}')
            if s > best_s:
                best_s = s
                best_a = a
        alpha_solo.append(best_a)
        print(f'  r{r}: ' + '  '.join(row_s) + f'  -> best alpha={best_a:.2f}', flush=True)

    a_arr = np.array(alpha_solo, dtype=np.float32)[reg][:, None, None]
    ct7bf_f32 = a_arr * ens_solo + (1.0 - a_arr) * ct4f
    assert np.isfinite(ct7bf_f32).all(), 'Non-finite CT7BF'
    ct7bf_f16 = ct7bf_f32.astype(np.float16)

    # Evaluate cleanly on V1, V2, V2_r0..r3, V2_gnoc1, V2_r3noc1
    gnoc1_v2 = ~((rk_v2 == 3) & (clu_v2 == 1))
    r3noc1_v2 = (rk_v2 == 3) & (clu_v2 != 1)
    print('--- VALID TEACHER COMPARISON (masked VM; V1 tuned / V2 & gnoc1 & r3noc1 strictly out-of-sample) ---', flush=True)
    print(f"{'MODEL':12s} {'V1':>8s} {'V2':>8s} {'V2_gnoc1':>9s} {'r3noc1':>8s} | {'V2_r0':>8s} {'V2_r1':>8s} {'V2_r2':>8s} {'V2_r3':>8s}", flush=True)
    res = {}
    for nm, arr in [('CT3F', ct3f), ('CT4F', ct4f), ('CT6', ct6), ('ENS_SOLO', ens_solo), ('CT7BF', ct7bf_f16)]:
        af = np.asarray(np.asarray(arr, np.float16), np.float32)
        sv1 = v2_metric(vy_v1, af[v1], vm_v1)
        p2 = af[v2]
        sv2 = v2_metric(vy_v2, p2, vm_v2)
        sgn = v2_metric(vy_v2, p2, vm_v2, gnoc1_v2)
        sr3n = v2_metric(vy_v2, p2, vm_v2, r3noc1_v2)
        rrs = [v2_metric(vy_v2, p2, vm_v2, rk_v2 == r) for r in range(4)]
        res[nm] = (sv2, sgn, sr3n)
        print(f'{nm:12s} {sv1:8.5f} {sv2:8.5f} {sgn:9.5f} {sr3n:8.5f} | ' + ' '.join(f'{x:8.5f}' for x in rrs), flush=True)

    assert res['CT7BF'][0] > max(res['CT4F'][0], res['CT3F'][0]), f"CT7BF V2 {res['CT7BF'][0]:.5f} <= max(CT4F,CT3F)"
    assert res['CT7BF'][1] > res['CT4F'][1], f"CT7BF V2_gnoc1 {res['CT7BF'][1]:.5f} <= CT4F {res['CT4F'][1]:.5f}"
    print(f"VALID_GATE_OK: CT7BF V2 +{(res['CT7BF'][0]-res['CT4F'][0])*1e4:+.1f} bps | V2_gnoc1 +{(res['CT7BF'][1]-res['CT4F'][1])*1e4:+.1f} bps vs CT4F", flush=True)

    tmp_p = os.path.join(args.outdir, 'valid_tchCT7BF.tmp.npy')
    fin_p = os.path.join(args.outdir, 'valid_tchCT7BF.npy')
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(n_seq, L, 2))
    out[:] = ct7bf_f16
    out.flush()
    del out
    os.replace(tmp_p, fin_p)

    sym_p = os.path.join(args.outdir, 'valid_tchCT7B.npy')
    if os.path.lexists(sym_p):
        os.remove(sym_p)
    os.symlink(fin_p, sym_p)

    with open(os.path.join(args.outdir, 'meta.json'), 'w') as f:
        json.dump({'alpha_solo': alpha_solo, 'w15': W15_OPT}, f, indent=2)
    print(f'SAVED {fin_p} + symlink valid_tchCT7B.npy + meta.json', flush=True)


def cmd_infer_train_shard(args):
    FASTSCAN[0] = True
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.makedirs('/dev/shm/pred_hold', exist_ok=True)

    TX, _ = load('train')
    n_tot = len(TX)
    assert n_tot == 10607, n_tot
    s0, s1 = args.s0, args.s1
    n_sh = s1 - s0
    reg_all = calc_reg_array(D + 'train_unit.npy')

    sp = splits()
    hold = np.sort(sp['hold']).astype(np.int64)
    in_shard_mask = (hold >= s0) & (hold < s1)
    shard_hold_pos = np.flatnonzero(in_shard_mask)
    shard_hold_seq = hold[in_shard_mask]

    models = []
    for name, def_p, is_wl5 in SOLO_SPECS:
        ck_p = ck_path_for(name, def_p, args.ckdir)
        m, pred_fn = load_solo_model(ck_p, is_wl5)
        key = f'{name}_w15' if is_wl5 else name
        models.append((name, key, m, pred_fn))

    tmp_p = args.out + '.tmp.npy'
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(n_sh, L, 2))
    hold_parts = {key: np.empty((len(shard_hold_seq), L, 2), np.float16) for _, key, _, _ in models}

    t0 = time.time()
    for c0 in range(s0, s1, args.chunk_seq):
        c1 = min(s1, c0 + args.chunk_seq)
        idx = np.arange(c0, c1, dtype=np.int64)
        preds = {}
        for name, key, m, pred_fn in models:
            p = pred_fn(m, TX, idx)
            assert np.isfinite(p).all(), f'Non-finite {name} at [{c0},{c1})'
            preds[name] = p.astype(np.float16)
        cel = calc_cell_chunk(TX[c0:c1])
        ens = combine_solo(preds, reg_all[c0:c1], cel)
        assert np.isfinite(ens).all(), f'Non-finite ENS_SOLO at [{c0},{c1})'
        out[c0 - s0:c1 - s0] = ens.astype(np.float16)

        # Capture any tr_hold sequences falling in [c0, c1)
        loc_mask = (shard_hold_seq >= c0) & (shard_hold_seq < c1)
        if loc_mask.any():
            for name, key, _, _ in models:
                off = shard_hold_seq[loc_mask] - c0
                hold_parts[key][loc_mask] = preds[name][off]

        print(f'[shard {s0}:{s1}] {c1 - s0}/{n_sh} t={time.time() - t0:.1f}s', flush=True)

    out.flush()
    del out
    os.replace(tmp_p, args.out)
    if args.hold_out:
        np.savez(args.hold_out, shard_hold_pos=shard_hold_pos, shard_hold_seq=shard_hold_seq, **hold_parts)
    print(f'SHARD_DONE {args.out} ({n_sh} seqs) t={time.time() - t0:.1f}s', flush=True)


def cmd_merge_train(args):
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs('/dev/shm/pred_hold', exist_ok=True)
    n_seq = 10607
    s_split = 5304
    meta = json.load(open(os.path.join(args.outdir, 'meta.json')))
    alpha_solo = np.array(meta['alpha_solo'], dtype=np.float32)

    sh0 = np.load(args.shard0, mmap_mode='r')
    assert sh0.shape == (s_split, L, 2), sh0.shape
    sh1_st, sh1_sh, sh1_dt, sh1_rb = open_remote_npy('s2', args.shard1_remote)
    ct6_st, ct6_sh, ct6_dt, ct6_rb = open_remote_npy('r1', '/workspace/tch_oof/ct6/train_tchCT6.npy')
    assert sh1_sh == (n_seq - s_split, L, 2), sh1_sh
    assert ct6_sh == (n_seq, L, 2), ct6_sh

    sp = splits()
    hold = np.sort(sp['hold']).astype(np.int64)
    in_hold = np.zeros(n_seq, dtype=bool)
    in_hold[hold] = True
    h_pos = {int(s): i for i, s in enumerate(hold)}
    hold_ct6 = np.empty((len(hold), L, 2), np.float16)
    hold_solo = np.empty((len(hold), L, 2), np.float16)
    hold_ct7b = np.empty((len(hold), L, 2), np.float16)

    reg = calc_reg_array(D + 'train_unit.npy')
    tmp_p = os.path.join(args.outdir, 'train_tchCT7B.tmp.npy')
    fin_p = os.path.join(args.outdir, 'train_tchCT7B.npy')
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(n_seq, L, 2))
    t0 = time.time()

    try:
        ranges = (
            [(c0, min(s_split, c0 + args.chunk_seq), 0) for c0 in range(0, s_split, args.chunk_seq)]
            + [(c0, min(n_seq, c0 + args.chunk_seq), 1) for c0 in range(s_split, n_seq, args.chunk_seq)]
        )
        for c0, c1, half in ranges:
            m = c1 - c0
            if half == 0:
                solo = np.asarray(sh0[c0:c1], dtype=np.float32)
            else:
                solo = read_npy_rows(sh1_st, m, (L, 2), sh1_dt, sh1_rb).astype(np.float32)
            ct6 = read_npy_rows(ct6_st, m, (L, 2), ct6_dt, ct6_rb).astype(np.float32)
            assert np.isfinite(solo).all() and np.isfinite(ct6).all(), f'Non-finite input at {c0}'
            a = alpha_solo[reg[c0:c1]][:, None, None]
            ct7b = a * solo + (1.0 - a) * ct6
            assert np.isfinite(ct7b).all(), f'Non-finite CT7B at {c0}'
            ct7b_f16 = ct7b.astype(np.float16)
            out[c0:c1] = ct7b_f16

            sub_h = np.flatnonzero(in_hold[c0:c1])
            if len(sub_h):
                dst = [h_pos[c0 + int(o)] for o in sub_h]
                hold_ct6[dst] = ct6[sub_h].astype(np.float16)
                hold_solo[dst] = solo[sub_h].astype(np.float16)
                hold_ct7b[dst] = ct7b_f16[sub_h]

            if (c0 // args.chunk_seq) % 10 == 0 or c1 in (s_split, n_seq):
                print(f'[merge-train] {c1}/{n_seq} t={time.time() - t0:.1f}s', flush=True)
    finally:
        sh1_st.close()
        ct6_st.close()

    out.flush()
    del out, sh0
    os.replace(tmp_p, fin_p)

    sym_p = os.path.join(args.outdir, 'train_tchCT7BF.npy')
    if os.path.lexists(sym_p):
        os.remove(sym_p)
    os.symlink(fin_p, sym_p)
    print(f'SAVED {fin_p} + symlink train_tchCT7BF.npy t={time.time() - t0:.1f}s', flush=True)

    np.save('/dev/shm/pred_hold/T_CT6.npy', hold_ct6)
    np.save('/dev/shm/pred_hold/T_ENS_SOLO.npy', hold_solo)
    np.save('/dev/shm/pred_hold/T_CT7B.npy', hold_ct7b)

    # Also stitch solo hold parts if provided
    if args.hold_part0 and args.hold_part1:
        p0 = np.load(args.hold_part0)
        p1 = np.load(args.hold_part1)
        pos0, pos1 = p0['shard_hold_pos'], p1['shard_hold_pos']
        assert len(pos0) + len(pos1) == len(hold)
        for name, _, is_wl5 in SOLO_SPECS:
            key = f'{name}_w15' if is_wl5 else name
            full_h = np.empty((len(hold), L, 2), np.float16)
            full_h[pos0] = p0[key]
            full_h[pos1] = p1[key]
            np.save(f'/dev/shm/pred_hold/T_{key}.npy', full_h)
        print('Saved all 6 individual solo-fit hold slices to /dev/shm/pred_hold/', flush=True)

    # Verify hold score improvement
    _, TY = load('train')
    hy = np.asarray(TY[hold], dtype=np.float32)
    hpm = np.asarray(np.load(os.path.join(D, 'train_pm.npy'), mmap_mode='r')[hold], dtype=np.float32)
    hr = reg[hold]
    s_ct6 = soft_masked_score(hy, hold_ct6.astype(np.float32), hpm)
    s_solo = soft_masked_score(hy, hold_solo.astype(np.float32), hpm)
    s_ct7b = soft_masked_score(hy, hold_ct7b.astype(np.float32), hpm)
    rs7 = [soft_masked_score(hy, hold_ct7b.astype(np.float32), hpm, mask_sel=(hr == r)) for r in range(4)]
    print(f'HOLD_CHECK: CT6={s_ct6:.5f}  ENS_SOLO={s_solo:.5f}  CT7B={s_ct7b:.5f} (+{(s_ct7b - s_ct6)*1e4:+.1f} bps)  r={[round(x, 4) for x in rs7]}', flush=True)
    assert s_solo > 0.6365 and s_ct7b > s_solo, f'Unexpected hold scores: solo={s_solo:.5f}, ct7b={s_ct7b:.5f}'
    print('CT7B_TRAIN_MERGE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_v = sub.add_parser('valid')
    p_v.add_argument('--outdir', default='/dev/shm/agy_ct7')
    p_v.add_argument('--ckdir', default='')

    p_s = sub.add_parser('infer-train-shard')
    p_s.add_argument('--s0', type=int, required=True)
    p_s.add_argument('--s1', type=int, required=True)
    p_s.add_argument('--out', required=True)
    p_s.add_argument('--hold_out', default='')
    p_s.add_argument('--ckdir', default='')
    p_s.add_argument('--chunk_seq', type=int, default=256)

    p_m = sub.add_parser('merge-train')
    p_m.add_argument('--outdir', default='/dev/shm/agy_ct7')
    p_m.add_argument('--shard0', default='/dev/shm/agy_ct7/ens_solo_0.npy')
    p_m.add_argument('--shard1_remote', default='/dev/shm/agy_ct7/ens_solo_1.npy')
    p_m.add_argument('--hold_part0', default='/dev/shm/agy_ct7/hold_part0.npz')
    p_m.add_argument('--hold_part1', default='/dev/shm/agy_ct7/hold_part1.npz')
    p_m.add_argument('--chunk_seq', type=int, default=256)

    a = ap.parse_args()
    if a.cmd == 'valid':
        cmd_valid(a)
    elif a.cmd == 'infer-train-shard':
        cmd_infer_train_shard(a)
    else:
        cmd_merge_train(a)
