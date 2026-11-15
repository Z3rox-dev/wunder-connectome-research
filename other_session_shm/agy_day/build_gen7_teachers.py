"""Build Generation-7 strictly leak-free Super-Teachers in /dev/shm/agy_day/tch/:
  Part 1A (--part oos):
    valid_tchFIT7.npy : strictly solo-fit models only (ZERO hold, V1, V2 exposure),
                        simplex weights fit strictly on V1 per (regime, age_bin), verified on V2.
  Part 1B (--part prod_solo):
    valid_tchSOLO7.npy: strictly 2-fold OOF (V1<->V2) simplex blend of solo-train PROD_* 3-seed soups
                        + cross-fitted valid_tchCT6F (minGRU anchor on old cells).
  Part 1C (--part prod_xf):
    valid_tchCT7XF.npy: merges valid_tchSOLO7 + 2-fold valid-adapted (XF7) RG+GLA r3 predictions
                        via strict 2-fold OOF (V1<->V2) simplex weights.
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
from scipy.optimize import minimize

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, WARM, CLIP, FASTSCAN, load, splits, Net, predict
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from mirror import MirrorT

UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)
EDG = np.array([20, 100, 300, 1000], dtype=np.int32)
W15_INF = [0.35, 0.00, 0.15, 0.68]


def calc_cell(VX):
    pos = np.arange(L, dtype=np.int32)[None, :]
    ev = np.asarray(VX[:, :, 110], dtype=np.float32) < -5.0
    last = np.maximum.accumulate(np.where(ev, pos, -1), axis=1)
    age = np.where(last >= 0, pos - last, 99999)
    return np.digitize(age, EDG).astype(np.int8)


def calc_reg_valid():
    vu = np.load(D + 'valid_unit.npy')
    return np.argmin(np.abs(vu[:, None] - UNITS[None]), axis=1)


def age_group_mask(cell_row, reg):
    # r0: <100 (cells 0,1) vs >=100 (cells 2,3,4) matches minGRU r0 gate=100
    # r1,r2,r3: <300 (cells 0,1,2) vs >=300 (cells 3,4) separates fresh vs quiet stretches
    thr = 2 if reg == 0 else 3
    return (cell_row >= thr).astype(np.int8)


def v2_metric(Y, P, M, mask_sel=None):
    if mask_sel is not None:
        Y, P, M = Y[mask_sel], P[mask_sel], M[mask_sel]
    pm = np.asarray(M, dtype=np.float64).copy()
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


def v2_metric_mask3d(Y, P, bool_mask3d):
    pm = np.asarray(bool_mask3d, dtype=np.float64).copy()
    pm[:, :WARM] = 0.0
    out = []
    for k in range(2):
        y = np.clip(np.asarray(Y[:, :, k], dtype=np.float64), -CLIP, CLIP)
        p = np.clip(np.asarray(P[:, :, k], dtype=np.float64), -CLIP, CLIP)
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


def corr_from_mom(mom2, w):
    K = len(w)
    r = []
    for k in (0, 1):
        a = mom2[k]
        u = np.zeros(K + 2, dtype=np.float64)
        u[:K] = w
        s = a[K + 1, K + 1]
        if s <= 0:
            return 0.0
        sp_ = u @ a[:, K + 1]
        sy = a[K, K + 1]
        spp = u @ a @ u
        syy = a[K, K]
        syp = u @ a[:, K]
        cov = syp / s - sp_ * sy / s ** 2
        vp = spp / s - (sp_ / s) ** 2
        vy = syy / s - (sy / s) ** 2
        r.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.mean(r))


def fit_simplex_moments(seq_indices, models_list, VX, VY, VM, cel):
    """models_list: list of (name, pred_array_full_or_dict_by_idx) aligned to valid 1873 rows.
    Computes exact (2, K+2, K+2) moments on (seq_indices) for age group 0 and 1,
    then optimizes simplex weights w >= 0, sum(w) = 1.
    """
    K = len(models_list)
    moms = np.zeros((2, 2, K + 2, K + 2), dtype=np.float64)
    for g in seq_indices:
        m = np.asarray(VM[g], dtype=bool).copy()
        m[:WARM] = False
        if not m.any():
            continue
        y = np.clip(np.asarray(VY[g])[m].astype(np.float64), -CLIP, CLIP)
        P = np.stack([
            np.clip(np.asarray(arr[g])[m].astype(np.float64), -CLIP, CLIP)
            for _, arr in models_list
        ], axis=-1)
        grp = (cel[g][m] >= (2 if _CUR_REG == 0 else 3)).astype(np.int8)
        for ab in (0, 1):
            sel = (grp == ab)
            if not sel.any():
                continue
            yk = y[sel]
            Pk = P[sel]
            for k in (0, 1):
                Xmat = np.concatenate([Pk[:, k], yk[:, k:k + 1], np.ones((len(yk), 1))], axis=1)
                wk = np.abs(yk[:, k])
                moms[ab, k] += (Xmat * wk[:, None]).T @ Xmat

    ws = []
    for ab in (0, 1):
        w0 = np.full(K, 1.0 / K, dtype=np.float64)
        best_i = int(np.argmax([corr_from_mom(moms[ab], np.eye(K)[i]) for i in range(K)]))
        w_best1 = np.eye(K)[best_i]
        init_w = 0.5 * w0 + 0.5 * w_best1
        cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
        bnds = [(0.0, 1.0)] * K

        def obj(w):
            # tiny L2 toward uniform prevents degenerate boundary ties without bias
            return -corr_from_mom(moms[ab], w) + 2e-5 * np.sum((w - w0) ** 2)

        res = minimize(obj, init_w, method='SLSQP', bounds=bnds, constraints=cons, options={'maxiter': 200, 'ftol': 1e-9})
        w_opt = np.clip(res.x if res.success else init_w, 0.0, 1.0)
        w_opt /= np.sum(w_opt)
        ws.append(w_opt)
    return np.stack(ws, axis=0)  # (2, K)


_CUR_REG = 0


def infer_models_by_regime(specs, VX, vreg):
    """specs: list of (name, ckpt_path, is_wl5, use_mir, reg_only_or_None).
    Returns dict name -> np.ndarray shape (1873, L, 2) float16 (rows outside reg_only left 0).
    """
    FASTSCAN[0] = True
    mir_t = MirrorT().cuda()
    n_seq = len(VX)
    out = {}
    t0 = time.time()
    for name, ck_p, is_wl5, use_mir, reg_only in specs:
        assert os.path.exists(ck_p), f'Missing checkpoint: {ck_p}'
        ck = torch.load(ck_p, map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg'])
        arch = cfg.pop('arch', 'std')
        idx = np.arange(n_seq, dtype=np.int64) if reg_only is None else np.flatnonzero(vreg == reg_only)
        arr = np.zeros((n_seq, L, 2), dtype=np.float16)
        if is_wl5:
            assert arch == 'wlob5', f'{ck_p}: expected wlob5 got {arch}'
            m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
            m.load_state_dict(ck['sd'], strict=True)
            with torch.no_grad():
                m.w15.copy_(torch.tensor(W15_INF, dtype=torch.float32, device='cuda'))
            m.eval()
            p = predict_wlob5(m, VX, idx, bs=16, dev='cuda', chunk=2500, amp=True,
                              mir=mir_t if use_mir else None, mirreg=(1, 2, 3))
        else:
            q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
            m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda()
            m.load_state_dict(ck['sd'], strict=True)
            m.eval()
            p = predict(m, VX, idx, bs=32, chunk=5000)
        assert np.isfinite(p).all(), f'Non-finite pred from {name}'
        arr[idx] = np.clip(p, -CLIP, CLIP).astype(np.float16)
        out[name] = arr
        print(f'[infer] {name:30s} n={len(idx):4d} mir={int(use_mir)} ({time.time() - t0:.1f}s)', flush=True)
        del m
        torch.cuda.empty_cache()
    del mir_t
    torch.cuda.empty_cache()
    return out


def blend_per_reg_age(seq_indices, reg_map, cel, models_by_reg_fn):
    """Builds predictions on seq_indices using models_by_reg_fn(r) -> [(name, arr), ...], weights (2, K)."""
    out = {}
    for g in seq_indices:
        r = int(reg_map[g])
        ms, w2k = models_by_reg_fn(r)
        grp = (cel[g] >= (2 if r == 0 else 3)).astype(np.int8)
        acc = np.zeros((L, 2), dtype=np.float32)
        g0 = (grp == 0)[:, None]
        for j, (_, arr) in enumerate(ms):
            wj = np.where(g0, np.float32(w2k[0, j]), np.float32(w2k[1, j]))
            acc += wj * np.asarray(arr[g], dtype=np.float32)
        out[g] = np.clip(acc, -CLIP, CLIP).astype(np.float16)
    return out


def report_valid_table(title, named_arrays, VY, VM, vreg, cel, v1, v2, clu):
    print(f'\n=== {title} ===', flush=True)
    print(f"{'TEACHER':20s} {'V1':>8s} {'V2':>8s} {'V2_gnoc1':>9s} {'r3noc1':>8s} {'r3>=300':>8s} | {'V2_r0':>8s} {'V2_r1':>8s} {'V2_r2':>8s} {'V2_r3':>8s}", flush=True)
    rk_v2 = vreg[v2]
    clu_v2 = clu[v2]
    gnoc1_v2 = ~((rk_v2 == 3) & (clu_v2 == 1))
    r3noc1_v2 = (rk_v2 == 3) & (clu_v2 != 1)
    m_v2 = np.asarray(VM[v2], dtype=bool)
    m_r3old = np.zeros_like(m_v2)
    r3_rows = (rk_v2 == 3)
    m_r3old[r3_rows] = m_v2[r3_rows] & (cel[v2][r3_rows] >= 3)
    vy_v1, vm_v1 = np.asarray(VY[v1]), np.asarray(VM[v1])
    vy_v2 = np.asarray(VY[v2])

    res = {}
    for nm, arr in named_arrays:
        af = np.asarray(arr, dtype=np.float32)
        sv1 = v2_metric(vy_v1, af[v1], vm_v1)
        p2 = af[v2]
        sv2 = v2_metric(vy_v2, p2, m_v2)
        sgn = v2_metric(vy_v2, p2, m_v2, gnoc1_v2)
        sr3n = v2_metric(vy_v2, p2, m_v2, r3noc1_v2)
        sr3old = v2_metric_mask3d(vy_v2, p2, m_r3old)
        rrs = [v2_metric(vy_v2, p2, m_v2, rk_v2 == r) for r in range(4)]
        res[nm] = (sv1, sv2, sgn, sr3n, sr3old, rrs)
        print(f'{nm:20s} {sv1:8.5f} {sv2:8.5f} {sgn:9.5f} {sr3n:8.5f} {sr3old:8.5f} | ' + ' '.join(f'{x:8.5f}' for x in rrs), flush=True)
    return res


def save_npy_atomic(path, arr_f16):
    tmp = path + '.tmp.npy'
    mm = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=arr_f16.shape)
    mm[:] = arr_f16
    mm.flush()
    del mm
    os.replace(tmp, path)


def run_oos(args):
    global _CUR_REG
    os.makedirs(args.outdir, exist_ok=True)
    VX, VY = load('valid')
    VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    CLU = np.load(D + 'lt_cluster_valid.npy')
    sp = splits()
    v1, v2 = np.sort(sp['v1']), np.sort(sp['v2'])
    vreg = calc_reg_valid()
    cel = calc_cell(VX)

    # Strictly 100% solo-fit checkpoints (ZERO hold, V1, V2 exposure!)
    specs = [
        ('STW5C6N_s96',       '/workspace/cx/agy_exp/runs/STW5C6N_s96.pt',               True,  False, None),
        ('STW5CT4N_s197',     '/workspace/cx/agy_exp/runs/STW5CT4N_s197.pt',             True,  False, None),
        ('STW5CT4MN_s96',     '/dev/shm/agy_spec/r1_cks/STW5CT4MN_s96.pt',               True,  True,  None),
        ('STW5GCT4N_s197',    '/workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt',            True,  False, None),
        ('MA15CT4N_s96',      '/workspace/cx/runs/MA15CT4N_s96.pt',                      False, False, 0),
        ('MA25CT4N_s197',     '/workspace/cx/runs/MA25CT4N_s197.pt',                     False, False, 0),
        ('SPC4_r0',           '/dev/shm/agy_spec/r1_cks/SPC4_r0.pt',                     True,  False, 0),
        ('SPC4M_r1',          '/dev/shm/agy_spec/r1_cks/SPC4M_r1.pt',                    True,  True,  1),
        ('SPC4_r1',           '/dev/shm/agy_spec/r1_cks/SPC4_r1.pt',                     True,  False, 1),
        ('SPC4M_r2',          '/dev/shm/agy_spec/r1_cks/SPC4M_r2.pt',                    True,  True,  2),
        ('SPC6_r3b',          '/dev/shm/agy_spec/r1_cks/SPC6_r3b.pt',                    True,  False, 3),
        ('SPC6_r3b_s97',      '/dev/shm/agy_spec/r1_cks/SPC6_r3b_s97.pt',                True,  False, 3),
        ('SPG4_r3b',          '/dev/shm/agy_spec/r1_cks/SPG4_r3b.pt',                    True,  False, 3),
        ('OOS_MC6_r3',        '/dev/shm/agy_day/runs/OOS_MC6_hz_kd12_r3_s96.pt',         True,  True,  3),
        ('OOS_MC4_r3',        '/dev/shm/agy_day/runs/OOS_MC4_hz_kd12_r3_s96.pt',         True,  True,  3),
    ]
    preds = infer_models_by_regime(specs, VX, vreg)

    pools = {
        0: [('SPC4_r0', preds['SPC4_r0']), ('STW5C6N_s96', preds['STW5C6N_s96']), ('STW5CT4MN_s96', preds['STW5CT4MN_s96']),
            ('STW5GCT4N_s197', preds['STW5GCT4N_s197']), ('MA15CT4N_s96', preds['MA15CT4N_s96']), ('MA25CT4N_s197', preds['MA25CT4N_s197'])],
        1: [('SPC4M_r1', preds['SPC4M_r1']), ('SPC4_r1', preds['SPC4_r1']), ('STW5C6N_s96', preds['STW5C6N_s96']),
            ('STW5CT4MN_s96', preds['STW5CT4MN_s96']), ('STW5GCT4N_s197', preds['STW5GCT4N_s197'])],
        2: [('SPC4M_r2', preds['SPC4M_r2']), ('STW5C6N_s96', preds['STW5C6N_s96']), ('STW5CT4MN_s96', preds['STW5CT4MN_s96']),
            ('STW5GCT4N_s197', preds['STW5GCT4N_s197'])],
        3: [('SPC6_r3b', preds['SPC6_r3b']), ('SPC6_r3b_s97', preds['SPC6_r3b_s97']), ('SPG4_r3b', preds['SPG4_r3b']),
            ('OOS_MC6_r3', preds['OOS_MC6_r3']), ('OOS_MC4_r3', preds['OOS_MC4_r3']),
            ('STW5C6N_s96', preds['STW5C6N_s96']), ('STW5GCT4N_s197', preds['STW5GCT4N_s197'])],
    }

    weights = {}
    for r in range(4):
        _CUR_REG = r
        v1_r = v1[vreg[v1] == r]
        w2k = fit_simplex_moments(v1_r, pools[r], VX, VY, VM, cel)
        weights[r] = w2k
        print(f'[FIT7 V1-fit] r{r}: names={[n for n, _ in pools[r]]}', flush=True)
        print(f'  grp0 (<{"100" if r==0 else "300"}): {np.round(w2k[0], 3).tolist()}', flush=True)
        print(f'  grp1 (>={"100" if r==0 else "300"}): {np.round(w2k[1], 3).tolist()}', flush=True)

    out_arr = np.zeros((1873, L, 2), dtype=np.float16)
    row_map = blend_per_reg_age(np.arange(1873), vreg, cel, lambda r: (pools[r], weights[r]))
    for g, v in row_map.items():
        out_arr[g] = v
    assert np.isfinite(out_arr).all(), 'Non-finite valid_tchFIT7'

    ct6f = np.load('/dev/shm/agy_spec/tch/valid_tchCT6F.npy', mmap_mode='r')
    res = report_valid_table(
        'OOS VALID TEACHER (strict solo-fit, V1-tuned simplex -> V2 OOS)',
        [('CT6F_old', ct6f), ('valid_tchFIT7', out_arr)],
        VY, VM, vreg, cel, v1, v2, CLU,
    )
    assert res['valid_tchFIT7'][5][3] > res['CT6F_old'][5][3] + 0.012, f"FIT7 V2_r3 too low: {res['valid_tchFIT7'][5][3]:.5f}"
    assert res['valid_tchFIT7'][3] > res['CT6F_old'][3] + 0.010, f"FIT7 r3noc1 too low: {res['valid_tchFIT7'][3]:.5f}"

    fin_p = os.path.join(args.outdir, 'valid_tchFIT7.npy')
    save_npy_atomic(fin_p, out_arr)
    sym_tr = os.path.join(args.outdir, 'train_tchFIT7.npy')
    if os.path.lexists(sym_tr):
        os.remove(sym_tr)
    os.symlink('/dev/shm/agy_spec/tch/train_tchCT6.npy', sym_tr)
    print(f'SAVED {fin_p} + symlink {sym_tr} -> /dev/shm/agy_spec/tch/train_tchCT6.npy', flush=True)


def run_prod_solo(args):
    global _CUR_REG
    os.makedirs(args.outdir, exist_ok=True)
    VX, VY = load('valid')
    VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    CLU = np.load(D + 'lt_cluster_valid.npy')
    sp = splits()
    v1, v2 = np.sort(sp['v1']), np.sort(sp['v2'])
    vreg = calc_reg_valid()
    cel = calc_cell(VX)

    ct6f = np.asarray(np.load('/dev/shm/agy_spec/tch/valid_tchCT6F.npy', mmap_mode='r'), dtype=np.float16)

    specs = [
        ('PROD_C4_r0',         '/dev/shm/agy_v5/prod_runs/PROD_C4_r0_soup3.pt',                 True, False, 0),
        ('PROD_C6_r0',         '/dev/shm/agy_v5/prod_runs/PROD_C6_r0_soup3.pt',                 True, False, 0),
        ('PROD_C4M_r1',        '/dev/shm/agy_v5/prod_runs/PROD_C4M_r1_soup3.pt',                True, True,  1),
        ('PROD_C4u_r1',        '/dev/shm/agy_v5/prod_runs/PROD_C4u_r1_soup3.pt',                True, False, 1),
        ('PROD_G1_M_r2',       '/dev/shm/agy_v5/prod_runs/PROD_G1_M_r2_soup3.pt',               True, True,  2),
        ('PROD_G2_M_r2',       '/dev/shm/agy_v5/prod_runs/PROD_G2_M_r2_soup3.pt',               True, True,  2),
        ('PROD_C4u_r2',        '/dev/shm/agy_v5/prod_runs/PROD_C4u_r2_soup3.pt',                True, False, 2),
        ('PROD_SPC6_r3',       '/dev/shm/agy_v5/prod_runs/PROD_SPC6_hz_r3_soup3.pt',            True, False, 3),
        ('PROD_C4s300_r3',     '/dev/shm/agy_day/prod_runs/PROD_C4s300_kd12_hz_r3_soup3.pt',    True, False, 3),
        ('PROD_MC6_ct6_r3',    '/dev/shm/agy_day/prod_runs/PROD_MC6_ct6_kd12_hz_r3_soup3.pt',   True, True,  3),
        ('PROD_MC6_s2_r3',     '/dev/shm/agy_day/s2_soups/PROD_MC6_kd12_hz_r3_soup3.pt',        True, True,  3),
        ('PROD_SPG6_r3',       '/dev/shm/agy_v5/prod_runs/PROD_SPG6_hz_r3_soup3.pt',            True, False, 3),
        ('PROD_G6_s2_r3',      '/dev/shm/agy_day/s2_soups/PROD_G6_kd10_hz_r3_soup3.pt',         True, False, 3),
        ('PROD_G2_GLA_r3',     '/dev/shm/agy_v5/prod_runs/PROD_G2_GLA_r3_soup3.pt',             True, False, 3),
        ('PROD_G4s96_s2_r3',   '/dev/shm/agy_day/s2_soups/PROD_G4s96_kd11_hz_r3_soup3.pt',      True, False, 3),
        ('PROD_G4s197_s2_r3',  '/dev/shm/agy_day/s2_soups/PROD_G4s197_kd8_hz_r3_soup3.pt',      True, False, 3),
    ]
    preds = infer_models_by_regime(specs, VX, vreg)

    pools = {
        0: [('CT6F', ct6f), ('PROD_C4_r0', preds['PROD_C4_r0']), ('PROD_C6_r0', preds['PROD_C6_r0'])],
        1: [('CT6F', ct6f), ('PROD_C4M_r1', preds['PROD_C4M_r1']), ('PROD_C4u_r1', preds['PROD_C4u_r1'])],
        2: [('CT6F', ct6f), ('PROD_G1_M_r2', preds['PROD_G1_M_r2']), ('PROD_G2_M_r2', preds['PROD_G2_M_r2']), ('PROD_C4u_r2', preds['PROD_C4u_r2'])],
        3: [
            ('CT6F', ct6f),
            ('PROD_SPC6_r3', preds['PROD_SPC6_r3']),
            ('PROD_C4s300_r3', preds['PROD_C4s300_r3']),
            ('PROD_MC6_ct6_r3', preds['PROD_MC6_ct6_r3']),
            ('PROD_MC6_s2_r3', preds['PROD_MC6_s2_r3']),
            ('PROD_SPG6_r3', preds['PROD_SPG6_r3']),
            ('PROD_G6_s2_r3', preds['PROD_G6_s2_r3']),
            ('PROD_G2_GLA_r3', preds['PROD_G2_GLA_r3']),
            ('PROD_G4s96_s2_r3', preds['PROD_G4s96_s2_r3']),
            ('PROD_G4s197_s2_r3', preds['PROD_G4s197_s2_r3']),
        ],
    }

    # Strict 2-fold OOF blending: fit on V1 -> predict V2; fit on V2 -> predict V1
    out_arr = np.zeros((1873, L, 2), dtype=np.float16)
    for fit_split, pred_split, tag in ((v1, v2, 'V1->V2'), (v2, v1, 'V2->V1')):
        weights = {}
        for r in range(4):
            _CUR_REG = r
            fit_r = fit_split[vreg[fit_split] == r]
            w2k = fit_simplex_moments(fit_r, pools[r], VX, VY, VM, cel)
            weights[r] = w2k
            print(f'[SOLO7 {tag}] r{r}: g0={np.round(w2k[0], 3).tolist()} | g1={np.round(w2k[1], 3).tolist()}', flush=True)
        row_map = blend_per_reg_age(pred_split, vreg, cel, lambda r: (pools[r], weights[r]))
        for g, val in row_map.items():
            out_arr[g] = val

    assert np.isfinite(out_arr).all(), 'Non-finite valid_tchSOLO7'
    res = report_valid_table(
        'PROD SOLO7 VALID TEACHER (100% OOF 2-fold V1<->V2)',
        [('CT6F_old', ct6f), ('valid_tchSOLO7', out_arr)],
        VY, VM, vreg, cel, v1, v2, CLU,
    )
    assert res['valid_tchSOLO7'][0] > res['CT6F_old'][0] and res['valid_tchSOLO7'][1] > res['CT6F_old'][1]
    fin_p = os.path.join(args.outdir, 'valid_tchSOLO7.npy')
    save_npy_atomic(fin_p, out_arr)
    sym_tr = os.path.join(args.outdir, 'train_tchSOLO7.npy')
    if os.path.lexists(sym_tr):
        os.remove(sym_tr)
    os.symlink(os.path.join(args.outdir, 'train_tchCT7XF.npy'), sym_tr)
    print(f'SAVED {fin_p} + symlink {sym_tr}', flush=True)


def run_prod_xf(args):
    global _CUR_REG
    os.makedirs(args.outdir, exist_ok=True)
    VX, VY = load('valid')
    VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    CLU = np.load(D + 'lt_cluster_valid.npy')
    sp = splits()
    v1, v2 = np.sort(sp['v1']), np.sort(sp['v2'])
    vreg = calc_reg_valid()
    cel = calc_cell(VX)

    solo7 = np.asarray(np.load(os.path.join(args.outdir, 'valid_tchSOLO7.npy'), mmap_mode='r'), dtype=np.float16)
    ct6f = np.asarray(np.load('/dev/shm/agy_spec/tch/valid_tchCT6F.npy', mmap_mode='r'), dtype=np.float16)

    # Fold 1 trained on all_train_r3 + V1_r3 -> predicts V2_r3 ONLY
    # Fold 2 trained on all_train_r3 + V2_r3 -> predicts V1_r3 ONLY
    FASTSCAN[0] = True
    xf_rg = np.zeros((1873, L, 2), dtype=np.float16)
    xf_gla = np.zeros((1873, L, 2), dtype=np.float16)
    xf_m = np.zeros((1873, L, 2), dtype=np.float16)
    has_m = os.path.exists(args.rgm_f1) and os.path.exists(args.rgm_f2)

    mir_t = MirrorT().cuda() if has_m else None
    jobs = [
        (xf_rg,  v2, args.rg_f1,  False, 'XF_RG_f1->V2'),
        (xf_rg,  v1, args.rg_f2,  False, 'XF_RG_f2->V1'),
        (xf_gla, v2, args.gla_f1, False, 'XF_GLA_f1->V2'),
        (xf_gla, v1, args.gla_f2, False, 'XF_GLA_f2->V1'),
    ]
    if has_m:
        jobs.extend([
            (xf_m, v2, args.rgm_f1, True, 'XF_RGM_f1->V2'),
            (xf_m, v1, args.rgm_f2, True, 'XF_RGM_f2->V1'),
        ])

    for target_arr, split_idx, ck_p, use_mir, label in jobs:
        assert os.path.exists(ck_p), f'Missing XF ckpt: {ck_p}'
        idx_r3 = split_idx[vreg[split_idx] == 3]
        ck = torch.load(ck_p, map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg'])
        cfg.pop('arch', None)
        m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'], strict=True)
        with torch.no_grad():
            m.w15.copy_(torch.tensor(W15_INF, dtype=torch.float32, device='cuda'))
        m.eval()
        p = predict_wlob5(m, VX, idx_r3, bs=16, dev='cuda', chunk=2500, amp=True,
                          mir=mir_t if use_mir else None, mirreg=(1, 2, 3))
        assert np.isfinite(p).all(), f'Non-finite in {label}'
        target_arr[idx_r3] = np.clip(p, -CLIP, CLIP).astype(np.float16)
        print(f'[XF infer] {label:16s} n={len(idx_r3)}', flush=True)
        del m
        torch.cuda.empty_cache()
    if mir_t is not None:
        del mir_t
        torch.cuda.empty_cache()

    r3_pool = [('SOLO7', solo7), ('XF_RG', xf_rg), ('XF_GLA', xf_gla)]
    if has_m:
        r3_pool.append(('XF_RGM', xf_m))

    out_arr = solo7.copy()
    _CUR_REG = 3
    for fit_split, pred_split, tag in ((v1, v2, 'V1->V2'), (v2, v1, 'V2->V1')):
        fit_r3 = fit_split[vreg[fit_split] == 3]
        pred_r3 = pred_split[vreg[pred_split] == 3]
        w2k = fit_simplex_moments(fit_r3, r3_pool, VX, VY, VM, cel)
        print(f'[CT7XF r3 {tag}] names={[n for n, _ in r3_pool]} g0={np.round(w2k[0], 3).tolist()} | g1={np.round(w2k[1], 3).tolist()}', flush=True)
        row_map = blend_per_reg_age(pred_r3, vreg, cel, lambda _r: (r3_pool, w2k))
        for g, val in row_map.items():
            out_arr[g] = val

    assert np.isfinite(out_arr).all(), 'Non-finite valid_tchCT7XF'
    res = report_valid_table(
        'PROD CT7XF VALID TEACHER (strict 2-fold OOF)',
        [('CT6F_old', ct6f), ('SOLO7', solo7), ('valid_tchCT7XF', out_arr)],
        VY, VM, vreg, cel, v1, v2, CLU,
    )
    assert res['valid_tchCT7XF'][0] > res['CT6F_old'][0] + 0.0025, 'CT7XF V1 gain below +25bps'
    assert res['valid_tchCT7XF'][1] > res['CT6F_old'][1] + 0.0025, 'CT7XF V2 gain below +25bps'
    assert res['valid_tchCT7XF'][5][3] > res['CT6F_old'][5][3] + 0.014, 'CT7XF V2_r3 below +140bps!'

    fin_p = os.path.join(args.outdir, 'valid_tchCT7XF.npy')
    save_npy_atomic(fin_p, out_arr)
    print(f'SAVED {fin_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['oos', 'prod_solo', 'prod_xf'])
    ap.add_argument('--outdir', default='/dev/shm/agy_day/tch')
    ap.add_argument('--rg_f1', default='/dev/shm/agy_day/xf7/XF_RG_r3_f1.pt')
    ap.add_argument('--rg_f2', default='/dev/shm/agy_day/xf7/XF_RG_r3_f2.pt')
    ap.add_argument('--gla_f1', default='/dev/shm/agy_day/xf7/XF_GLA_r3_f1.pt')
    ap.add_argument('--gla_f2', default='/dev/shm/agy_day/xf7/XF_GLA_r3_f2.pt')
    ap.add_argument('--rgm_f1', default='/dev/shm/agy_day/xf7/XF_RGM_r3_f1.pt')
    ap.add_argument('--rgm_f2', default='/dev/shm/agy_day/xf7/XF_RGM_r3_f2.pt')
    args = ap.parse_args()

    if args.part == 'oos':
        run_oos(args)
    elif args.part == 'prod_solo':
        run_prod_solo(args)
    else:
        run_prod_xf(args)


if __name__ == '__main__':
    main()
