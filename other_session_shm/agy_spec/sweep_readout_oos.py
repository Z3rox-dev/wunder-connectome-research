"""Sweep per-regime readout w15 and cross-teacher blend weights on exact OOS twins (hold + V2).
Uses exact fx_hj.py (400 holdout seqs) and eval_v2_agy.py (937 V2 seqs) per-sequence moments
and RandomState(5) Bn=1000 paired bootstrap.
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from common import D, L, FASTSCAN, load, splits
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
import agy_exp.fx_hj as hj
import agy_exp.eval_v2_agy as v2j

FASTSCAN[0] = True
PH = '/dev/shm/pred_hold/'
PV = '/dev/shm/pred_v2/'
CACHE = '/dev/shm/agy_spec/ro_cache/'
os.makedirs(CACHE, exist_ok=True)
UN = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)

TX, _ = load('train')
VX, _ = load('valid')
sp = splits()
HOLD = np.sort(sp['hold'])
V2 = np.sort(sp['v2'])
RH = hj.RH
RV2 = v2j.RV2

# Models to extract (p_z, p_y) ONLY on their target regime sequences
CAND_CKPTS = {
    0: [
        ('SPC4_r0', '/dev/shm/agy_spec/r1_cks/SPC4_r0.pt'),
        ('AGY_SPC6_r0', '/dev/shm/agy_spec/runs/AGY_SPC6_r0_w55_s96.pt'),
    ],
    1: [
        ('SPC4M_r1', '/dev/shm/agy_spec/r1_cks/SPC4M_r1.pt'),
        ('SPC4_r1', '/dev/shm/agy_spec/r1_cks/SPC4_r1.pt'),
        ('STW5CT4N_s197', '/workspace/cx/agy_exp/runs/STW5CT4N_s197.pt'),
        ('STW5C6N_s96', '/workspace/cx/agy_exp/runs/STW5C6N_s96.pt'),
    ],
    2: [
        ('SPC4M_r2', '/dev/shm/agy_spec/r1_cks/SPC4M_r2.pt'),
        ('AGY_SPC4M_r2_akd', '/dev/shm/agy_spec/runs/AGY_SPC4M_r2_w35_akd_s96.pt'),
        ('AGY_SPC6_r2', '/dev/shm/agy_spec/runs/AGY_SPC6_r2_w35_s96.pt'),
    ],
    3: [
        ('SPC6_r3b', '/dev/shm/agy_spec/r1_cks/SPC6_r3b.pt'),
        ('SPG4_r3b', '/dev/shm/agy_spec/r1_cks/SPG4_r3b.pt'),
        ('SPC6_r3b_s97', '/dev/shm/agy_spec/r1_cks/SPC6_r3b_s97.pt'),
    ],
}


def get_pz_py(reg, name, ckpt):
    f = f'{CACHE}r{reg}_{name}.npz'
    if os.path.exists(f):
        z = np.load(f)
        return z['hz'], z['hy'], z['vz'], z['vy']
    t0 = time.time()
    h_idx = HOLD[RH == reg]
    v_idx = V2[RV2 == reg]
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    cfg.pop('arch', None)
    m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
    m.load_state_dict(ck['sd'], strict=True)
    m.eval()

    w0 = torch.tensor([0.0, 0.0, 0.0, 0.0], device='cuda', dtype=torch.float32)
    w1 = torch.tensor([1.0, 1.0, 1.0, 1.0], device='cuda', dtype=torch.float32)
    m.w15.copy_(w0)
    hz = predict_wlob5(m, TX, h_idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None).astype(np.float16)
    vz = predict_wlob5(m, VX, v_idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None).astype(np.float16)
    m.w15.copy_(w1)
    hy = predict_wlob5(m, TX, h_idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None).astype(np.float16)
    vy = predict_wlob5(m, VX, v_idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None).astype(np.float16)
    np.savez(f, hz=hz, hy=hy, vz=vz, vy=vy)
    print(f'cached r{reg} {name} (h={len(h_idx)}, v={len(v_idx)}) in {time.time()-t0:.1f}s', flush=True)
    return hz, hy, vz, vy


data = {r: {} for r in range(4)}
for r, lst in CAND_CKPTS.items():
    for nm, ck in lst:
        data[r][nm] = get_pz_py(r, nm, ck)

# Load ground truth & masks for exact per-regime scoring (matching fx_hj.py and eval_v2_agy.py)
yh, wh, _ = hj.base()
Yv_full = np.load(D + 'valid_y.npy', mmap_mode='r')
Mv_full = np.load(D + 'valid_m.npy', mmap_mode='r')
CLUh = hj.CLU
CLUv = v2j.CLU2


def score_reg_list(reg, cands_dict, use_clu_noc1=False):
    # Hold
    qh = np.flatnonzero(RH == reg)
    nh = len(qh)
    names = list(cands_dict.keys())
    K = len(names)
    Mh = np.zeros((nh, 2, K + 2, K + 2))
    for j in range(nh):
        P = np.stack([np.clip(cands_dict[n][0][j].astype(np.float64), -2, 2) for n in names], -1)
        yy = yh[qh[j]].astype(np.float64)
        ww_base = wh[qh[j]].astype(np.float64)
        for k in (0, 1):
            ww = np.abs(yy[:, k]) * ww_base
            q = ww > 0
            Xc = np.concatenate([P[q, k], yy[q, k:k + 1], np.ones((q.sum(), 1))], 1)
            Mh[j, k] = (Xc * ww[q, None]).T @ Xc
    # V2
    qv = np.flatnonzero(RV2 == reg)
    nv = len(qv)
    Mv = np.zeros((nv, 2, K + 2, K + 2))
    for j, si in enumerate(V2[qv]):
        m = np.asarray(Mv_full[si]).copy()
        m[:99] = False
        if not m.any():
            continue
        yy = np.clip(np.asarray(Yv_full[si])[m].astype(np.float64), -2, 2)
        P = np.stack([np.clip(cands_dict[n][1][j][m].astype(np.float64), -2, 2) for n in names], -1)
        for k in (0, 1):
            ww = np.abs(yy[:, k])
            Xc = np.concatenate([P[:, k], yy[:, k:k + 1], np.ones((len(yy), 1))], 1)
            Mv[j, k] = (Xc * ww[:, None]).T @ Xc

    rs_h = np.random.RandomState(5)
    idx_h = [rs_h.randint(0, nh, nh) for _ in range(1000)]
    rs_v = np.random.RandomState(5)
    idx_v = [rs_v.randint(0, nv, nv) for _ in range(1000)]

    v0 = np.zeros(K); v0[0] = 1.0
    sh0 = hj.corr(Mh.sum(0), v0)
    sv0 = v2j.corr(Mv.sum(0), v0)
    h_boots0 = np.array([hj.corr(Mh[ii].sum(0), v0) for ii in idx_h])
    v_boots0 = np.array([v2j.corr(Mv[ii].sum(0), v0) for ii in idx_v])

    noc1_str = ""
    if use_clu_noc1:
        ch = (CLUh[qh] != 1) if CLUh is not None else np.ones(nh, bool)
        cv = (CLUv[qv] != 1)
        Mh_nc0 = Mh[ch].sum(0)
        Mv_nc0 = Mv[cv].sum(0)

    print(f"\n=== REGIME r{reg} SWEEP (hold n={nh}, v2 n={nv}) vs {names[0]} ===")
    for i, nm in enumerate(names):
        vk = np.zeros(K); vk[i] = 1.0
        sh = hj.corr(Mh.sum(0), vk)
        sv = v2j.corr(Mv.sum(0), vk)
        dh = np.array([hj.corr(Mh[ii].sum(0), vk) for ii in idx_h]) - h_boots0
        dv = np.array([v2j.corr(Mv[ii].sum(0), vk) for ii in idx_v]) - v_boots0
        extra = ""
        if use_clu_noc1:
            sh_nc = hj.corr(Mh[ch].sum(0), vk) - hj.corr(Mh_nc0, v0)
            sv_nc = v2j.corr(Mv[cv].sum(0), vk) - v2j.corr(Mv_nc0, v0)
            extra = f" | noc1 {sh_nc*1e4:+5.1f} | {sv_nc*1e4:+5.1f}"
        print(
            f"  {nm:30s} h={sh:.5f} ({dh.mean()*1e4:+6.2f} sd {dh.std()*1e4:4.1f} P={(dh>0).mean():.2f}) | "
            f"v={sv:.5f} ({dv.mean()*1e4:+6.2f} sd {dv.std()*1e4:4.1f} P={(dv>0).mean():.2f}){extra}"
        )


def load_gate(tag):
    idx = HOLD if tag == 'h' else V2
    q0 = np.flatnonzero((RH if tag == 'h' else RV2) == 0)
    xmm = np.load(D + ('train_x.npy' if tag == 'h' else 'valid_x.npy'), mmap_mode='r')
    pos = np.arange(L)
    g = np.zeros((len(q0), L, 1), dtype=bool)
    for k, gi in enumerate(q0):
        ev = np.asarray(xmm[idx[gi], :, 110], np.float32) < -5.0
        last = np.maximum.accumulate(np.where(ev, pos, -1))
        g[k, :, 0] = (np.where(last >= 0, pos - last, 99999) < 100)
    return q0, g


q0h, gateh = load_gate('h')
q0v, gatev = load_gate('v')
r146h = np.asarray(np.load(PH + 'T_OOS_RT146_c.npy', mmap_mode='r')[q0h], np.float32)
r150h = np.asarray(np.load(PH + 'T_OOS_RT150_c.npy', mmap_mode='r')[q0h], np.float32)
mg_rec_h = (0.85 * r146h - 0.50 * r150h) / 0.35
mg_ct4_h = 0.65 * np.asarray(np.load(PH + 'T_MA15CT4N_s96.npy', mmap_mode='r')[q0h], np.float32) + 0.35 * np.asarray(np.load(PH + 'T_MA25CT4N_s197.npy', mmap_mode='r')[q0h], np.float32)

r146v = np.asarray(np.load(PV + 'OOS_RT146_c.npy', mmap_mode='r')[q0v], np.float32)
r150v = np.asarray(np.load(PV + 'OOS_RT150_c.npy', mmap_mode='r')[q0v], np.float32)
mg_rec_v = (0.85 * r146v - 0.50 * r150v) / 0.35
mg_ct4_v = 0.65 * np.asarray(np.load(PV + 'MA15CT4N_s96.npy', mmap_mode='r')[q0v], np.float32) + 0.35 * np.asarray(np.load(PV + 'MA25CT4N_s197.npy', mmap_mode='r')[q0v], np.float32)


def mixw(r, nm, w):
    hz, hy, vz, vy = data[r][nm]
    return w * hy.astype(np.float32) + (1.0 - w) * hz.astype(np.float32), w * vy.astype(np.float32) + (1.0 - w) * vz.astype(np.float32)


def g85(w_pred, mg, gate):
    return np.clip(np.where(gate, 0.85 * w_pred + 0.15 * mg, mg), -2.0, 2.0)


# r0 sweep
c0 = {'RT160(rec_mg,SPC4,w55)': (g85(mixw(0, 'SPC4_r0', 0.55)[0], mg_rec_h, gateh), g85(mixw(0, 'SPC4_r0', 0.55)[1], mg_rec_v, gatev))}
for w0 in [0.20, 0.30, 0.45, 0.55, 0.70]:
    wh0, wv0 = mixw(0, 'SPC4_r0', w0)
    c0[f'CT4_mg+SPC4(w0={w0:.2f})'] = (g85(wh0, mg_ct4_h, gateh), g85(wv0, mg_ct4_v, gatev))
wh6, wv6 = mixw(0, 'AGY_SPC6_r0', 0.30)
wh4, wv4 = mixw(0, 'SPC4_r0', 0.30)
c0['CT4_mg+pair65_35(w0=.30)'] = (g85(0.65 * wh4 + 0.35 * wh6, mg_ct4_h, gateh), g85(0.65 * wv4 + 0.35 * wv6, mg_ct4_v, gatev))
score_reg_list(0, c0)

# r1 sweep
def pair(r, n1, w1, wt1, n2, w2):
    a_h, a_v = mixw(r, n1, w1)
    b_h, b_v = mixw(r, n2, w2)
    return wt1 * a_h + (1.0 - wt1) * b_h, wt1 * a_v + (1.0 - wt1) * b_v


c1 = {
    'RT160(SPC4M+SPC4_w0)':     pair(1, 'SPC4M_r1', 0.0, 0.50, 'SPC4_r1', 0.0),
    'SPC4M+SPC4(w1=.10)':       pair(1, 'SPC4M_r1', 0.10, 0.50, 'SPC4_r1', 0.10),
    'SPC4M+STW5C4_s197(w1=0)':  pair(1, 'SPC4M_r1', 0.0, 0.50, 'STW5CT4N_s197', 0.0),
    'SPC4M+STW5C6_s96(w1=0)':   pair(1, 'SPC4M_r1', 0.0, 0.50, 'STW5C6N_s96', 0.0),
    'SPC4M.6+STW5C6.4(w1=0)':   pair(1, 'SPC4M_r1', 0.0, 0.60, 'STW5C6N_s96', 0.0),
    'SPC4M.65+STW5C6.35(w1=0)': pair(1, 'SPC4M_r1', 0.0, 0.65, 'STW5C6N_s96', 0.0),
}
score_reg_list(1, c1)

# r2 sweep
c2 = {
    'RT160(SPC4M_r2,w2=.35)': mixw(2, 'SPC4M_r2', 0.35),
    'RT160(SPC4M_r2,w2=.15)': mixw(2, 'SPC4M_r2', 0.15),
    'CT6_r2(w2=.15)':         mixw(2, 'AGY_SPC6_r2', 0.15),
    'CT6_r2(w2=.35)':         mixw(2, 'AGY_SPC6_r2', 0.35),
}
for w_r2 in [0.50, 0.55, 0.60, 0.65]:
    for w2 in [0.00, 0.10, 0.15, 0.25, 0.35]:
        c2[f'pair(C4M:{w_r2:.2f}+C6,w2={w2:.2f})'] = pair(2, 'SPC4M_r2', w2, w_r2, 'AGY_SPC6_r2', w2)
for w_r2 in [0.55, 0.65]:
    for w2 in [0.15, 0.25]:
        c2[f'akd(C4Makd:{w_r2:.2f}+C6,w2={w2:.2f})'] = pair(2, 'AGY_SPC4M_r2_akd', w2, w_r2, 'AGY_SPC6_r2', w2)
score_reg_list(2, c2)

# r3 sweep
c3 = {
    'RT160(.55C6+.45G4,w3=.85)': pair(3, 'SPC6_r3b', 0.85, 0.55, 'SPG4_r3b', 0.85),
    'RT172(.55C6+.45G4,w3=.55)': pair(3, 'SPC6_r3b', 0.55, 0.55, 'SPG4_r3b', 0.55),
}
for wrg in [0.40, 0.45, 0.50, 0.55]:
    for w3 in [0.40, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85]:
        c3[f'{wrg:.2f}C6+{1-wrg:.2f}G4(w3={w3:.2f})'] = pair(3, 'SPC6_r3b', w3, wrg, 'SPG4_r3b', w3)
score_reg_list(3, c3, use_clu_noc1=True)
PY