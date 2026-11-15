"""Verify CT3 (CTF + WL5G GLAv5 cross-fit) purely in RAM on all 1,873 OOP VALID sequences.
Writes ZERO .npy files to disk or /dev/shm.
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import load, splits, score, D, WARM, L, FASTSCAN, wcorr_np
from mirror import MirrorT
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from agy_exp.eval_wlob4_gate import compute_quote_age_gpu, sc_slice
from agy_exp.eval_wave4_v2 import bootstrap_diff

FASTSCAN[0] = True
RUN_DIR = '/workspace/cx/agy_exp/runs'


def load_w5_and_pred(name, VX, idx, mir_obj, bs=24):
    path = os.path.join(RUN_DIR, f'{name}.pt')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    assert cfg.pop('arch') == 'wlob5', (name, cfg)
    m = WorldLOB5Net(ck['dscale'], **cfg).cuda().eval()
    m.load_state_dict(ck['sd'], strict=True)
    p = predict_wlob5(m, VX, idx, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir_obj, mirreg=(1, 2, 3))
    del m
    torch.cuda.empty_cache()
    return p


def build_a6_cells(VX):
    pos = np.arange(L, dtype=np.int32)
    n = len(VX)
    cells = np.zeros((n, L), dtype=np.int8)
    for s in range(n):
        ev = np.asarray(VX[s][:, 110], dtype=np.float32) < -5.0
        last = np.maximum.accumulate(np.where(ev, pos, -1))
        ag = np.where(last >= 0, pos - last, 99999)
        cells[s] = np.digitize(ag, [20, 100, 300, 1000]).astype(np.int8)
    return cells


def fit_best_w_regime(y, m, R, p_base, p_add, mask_seq, w_grid):
    best_w = np.zeros(4, dtype=np.float32)
    for r in range(4):
        sr = mask_seq & (R == r)
        best_s = -1.0
        ys = y[sr]
        ms = m[sr]
        pb = p_base[sr]
        pa = p_add[sr]
        for w in w_grid:
            p = (1.0 - w) * pb + w * pa
            sc = score(ys, p, ms)[0]
            if sc > best_s:
                best_s = sc
                best_w[r] = w
    return best_w


def fit_best_w_cell(y, m, R, C_cell, p_base, p_add, mask_seq, w_grid, w_reg, shrink_rows=2e5):
    best_wc = np.zeros((4, 5), dtype=np.float32)
    for r in range(4):
        sr = mask_seq & (R == r)
        ys = y[sr][:, WARM:]
        ms = m[sr][:, WARM:]
        cs = C_cell[sr][:, WARM:]
        pb = p_base[sr][:, WARM:]
        pa = p_add[sr][:, WARM:]
        for c in range(5):
            mc = (cs == c)
            if mc.sum() < 100:
                best_wc[r, c] = w_reg[r]
                continue
            yw0 = ys[..., 0][mc].astype(np.float64)
            yw1 = ys[..., 1][mc].astype(np.float64)
            mw = ms[mc].astype(np.float64)
            pb0, pb1 = pb[..., 0][mc].astype(np.float64), pb[..., 1][mc].astype(np.float64)
            pa0, pa1 = pa[..., 0][mc].astype(np.float64), pa[..., 1][mc].astype(np.float64)
            best_s = -1.0
            bw = w_reg[r]
            for w in w_grid:
                s0 = wcorr_np(yw0, (1.0 - w) * pb0 + w * pa0, mw)
                s1 = wcorr_np(yw1, (1.0 - w) * pb1 + w * pa1, mw)
                sc = 0.5 * (s0 + s1)
                if sc > best_s:
                    best_s = sc
                    bw = w
            mass = float(mw.sum())
            alpha = mass / (mass + shrink_rows)
            best_wc[r, c] = alpha * bw + (1.0 - alpha) * w_reg[r]
    return best_wc


def print_tables(fams, base, y, m, R, age):
    cols = [('ALL', R >= 0), ('r0', R == 0), ('r1', R == 1), ('r2', R == 2), ('r3', R == 3)]
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    mq = m * qw
    for tag, m_use in [('CT3 OOF VERIFY — STANDARD UNWEIGHTED', m),
                       ('CT3 OOF VERIFY — QUIET-WEIGHTED (1x/3x/5x)', mq)]:
        print(f'\n==================== {tag} ====================', flush=True)
        print(f'{"Teacher":<22s}' + ''.join(f'{c:>9s}' for c, _ in cols) + f'   boot_diff +- sd (vs {base})')
        for k, p in fams.items():
            vals = [score(y[s], np.ascontiguousarray(p[s]), m_use[s])[0] for _, s in cols]
            bd, bsd = bootstrap_diff(y, p, fams[base], m_use) if k != base else (0.0, 0.0)
            bstr = f'  {bd:+.5f} +- {bsd:.5f}' if k != base else ''
            print(f'{k:<22s}' + ''.join(f'{v:9.5f}' for v in vals) + bstr, flush=True)

    print('\n==================== CT3 OOF VERIFY — PER-REGIME QUOTE-AGE CELLS ====================', flush=True)
    qcols = [
        ('r0<100', (R == 0)[:, None] & (age < 100)),
        ('r0:100-300', (R == 0)[:, None] & (age >= 100) & (age < 300)),
        ('r0>=300', (R == 0)[:, None] & (age >= 300)),
        ('r1<300', (R == 1)[:, None] & (age < 300)),
        ('r1>=300', (R == 1)[:, None] & (age >= 300)),
        ('r2<300', (R == 2)[:, None] & (age < 300)),
        ('r2>=300', (R == 2)[:, None] & (age >= 300)),
        ('r3<300', (R == 3)[:, None] & (age < 300)),
        ('r3:300-1k', (R == 3)[:, None] & (age >= 300) & (age < 1000)),
        ('r3>=1000', (R == 3)[:, None] & (age >= 1000)),
    ]
    print(f'{"Teacher":<22s}' + ''.join(f'{c:>10s}' for c, _ in qcols))
    for k, p in fams.items():
        row = [sc_slice(y, p, m * cond) for _, cond in qcols]
        print(f'{k:<22s}' + ''.join(f'{v:10.5f}' for v in row), flush=True)


def main():
    t0 = time.time()
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32)
    UN = np.array([.125, .241, .469, .657], np.float32)
    RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']
    yv = np.asarray(VY[:], dtype=np.float32)

    age_v = compute_quote_age_gpu(VX, RV)
    C_cell = build_a6_cells(VX)
    MIR = MirrorT().cuda()

    P_wl5g = np.zeros((len(VX), L, 2), dtype=np.float32)
    p_v1 = 0.5 * (
        load_w5_and_pred('WL5GV2_s96', VX, v1, MIR) +
        load_w5_and_pred('WL5GV2_s197', VX, v1, MIR)
    )
    p_v2 = 0.5 * (
        load_w5_and_pred('WL5GV1_s96', VX, v2, MIR) +
        load_w5_and_pred('WL5GV1_s197', VX, v2, MIR)
    )
    P_wl5g[v1] = p_v1
    P_wl5g[v2] = p_v2

    s_v1 = score(yv[v1], P_wl5g[v1], VM[v1])[0]
    s_v2 = score(yv[v2], P_wl5g[v2], VM[v2])[0]
    print(f'WL5G_xf OOF check: v1={s_v1:.5f}, v2={s_v2:.5f}', flush=True)

    P_ctf = np.asarray(np.load('/workspace/cx/ct/valid_tchCTF.npy', mmap_mode='r')[:], dtype=np.float32)

    fams = {
        'CTF': P_ctf,
        'WL5G_xf': P_wl5g,
    }
    for w in (0.15, 0.25, 0.35, 0.50):
        fams[f'CTF+WL5G_w{int(round(w * 100))}'] = (1.0 - w) * P_ctf + w * P_wl5g

    m_v1 = np.zeros(len(VX), dtype=bool); m_v1[v1] = True
    m_v2 = ~m_v1
    w_grid = np.linspace(0.0, 0.70, 15)

    w_r_from_v1 = fit_best_w_regime(yv, VM, RV, P_ctf, P_wl5g, m_v1, w_grid)
    w_r_from_v2 = fit_best_w_regime(yv, VM, RV, P_ctf, P_wl5g, m_v2, w_grid)
    print(f'CV regime w_wl5g: fit_v1->v2={np.round(w_r_from_v1, 3).tolist()} | fit_v2->v1={np.round(w_r_from_v2, 3).tolist()}', flush=True)

    P_cv_reg = np.empty_like(P_ctf)
    w_apply = np.where(m_v2, w_r_from_v1[RV], w_r_from_v2[RV])[:, None, None]
    P_cv_reg = (1.0 - w_apply) * P_ctf + w_apply * P_wl5g
    fams['CT3_CV_regime'] = P_cv_reg

    w_rc_from_v1 = fit_best_w_cell(yv, VM, RV, C_cell, P_ctf, P_wl5g, m_v1, w_grid, w_r_from_v1)
    w_rc_from_v2 = fit_best_w_cell(yv, VM, RV, C_cell, P_ctf, P_wl5g, m_v2, w_grid, w_r_from_v2)
    print('CV cell w_wl5g avg (r x c):', np.round(0.5 * (w_rc_from_v1 + w_rc_from_v2), 3).tolist(), flush=True)

    P_cv_cell = np.empty_like(P_ctf)
    for idx_s, w_rc in ((v2, w_rc_from_v1), (v1, w_rc_from_v2)):
        wc = w_rc[RV[idx_s][:, None], C_cell[idx_s]][..., None]
        P_cv_cell[idx_s] = (1.0 - wc) * P_ctf[idx_s] + wc * P_wl5g[idx_s]
    fams['CT3_CV_cell'] = P_cv_cell

    print_tables(fams, 'CTF', yv, VM, RV, age_v)
    print(f'\nDONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
