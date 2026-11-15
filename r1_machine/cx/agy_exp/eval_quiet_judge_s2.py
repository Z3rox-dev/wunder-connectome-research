"""
Comprehensive Honest Out-of-Period (VALID 1873 + HOLD 400) + Out-of-Sample (UNSEEN_V2 937)
& Long-Quiet-Stretch (age >= 300 / >= 1000 rows since last i0 quote change) Judge.
Runs on idle s2 GPU without touching main.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import load, splits, score, Net, predict, D, FASTSCAN
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3

FASTSCAN[0] = True
SHM = '/dev/shm/agy_r2'


def compute_quote_age(XX):
    """Exact rows since last i0 best-bid or best-ask integer tick change."""
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
    pq = dq['q'].numpy().astype(np.float64)        # (4, 100)
    pA0 = (dq['A0'] / dq['nw']).numpy().astype(np.float64)  # (11, 11)
    pA1 = (dq['A1'] / dq['nw']).numpy().astype(np.float64)  # (11, 11)

    N, L, _ = XX.shape
    UN = np.array([.125, .241, .469, .657])
    # Determine regime from dataset or pass externally; easier: compute via torch in chunks of 256
    ages = np.zeros((N, L), dtype=np.int32)
    return ages


@torch.no_grad()
def compute_quote_age_gpu(XX, reg):
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cuda', weights_only=False)
    pq = dq['q'].double()
    pA0 = (dq['A0'] / dq['nw']).double()
    pA1 = (dq['A1'] / dq['nw']).double()
    N, L, _ = XX.shape
    ages = np.zeros((N, L), dtype=np.int32)
    for i0 in range(0, N, 128):
        i1 = min(N, i0 + 128)
        xd = torch.from_numpy(np.asarray(XX[i0:i1], dtype=np.float32)).cuda().double()
        rg = torch.from_numpy(reg[i0:i1]).cuda().long()
        pt = pq[rg][:, None, :]  # (B, 1, 100)

        def gk(z):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            t_exp = pt.expand(-1, z.shape[1], -1)
            # z is (B, L, 11)
            zf = z.reshape(z.shape[0], -1)
            pcf = torch.special.ndtr(zf) * 99.0
            jf = pcf.floor().clamp(0, 98).long()
            p_b = pq[rg]  # (B, 100)
            g0 = torch.gather(p_b, 1, jf)
            g1 = torch.gather(p_b, 1, (jf + 1).clamp_max(99))
            out = g0 + (pcf - jf) * (g1 - g0)
            return out.reshape(z.shape)

        mb = gk(xd[..., 0:11]) @ pA0.T
        ma = gk(xd[..., 11:22]) @ pA1.T
        e = mb[..., 0].round()
        db0 = (-mb[..., 1]).round().clamp(1.0, 256.0)
        da0 = (-ma[..., 1]).round().clamp(1.0, 256.0)
        # Quote changed at t>0 if (e[t] - db0[t] != -db0[t-1]) or (e[t] + da0[t] != da0[t-1])
        chg = torch.zeros((i1 - i0, L), dtype=torch.bool, device='cuda')
        chg[:, 0] = True
        chg[:, 1:] = ((e[:, 1:] - db0[:, 1:]) != (-db0[:, :-1])) | ((e[:, 1:] + da0[:, 1:]) != da0[:, :-1])
        chg_np = chg.cpu().numpy()
        ar = np.arange(L, dtype=np.int32)[None, :]
        ages[i0:i1] = ar - np.maximum.accumulate(np.where(chg_np, ar, 0), axis=1)
    return ages


def find_ckpt(name):
    for p in [f'{SHM}/{name}.pt', f'/workspace/cx/agy_exp/runs/{name}.pt', f'/workspace/cx/runs/{name}.pt']:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


@torch.no_grad()
def pred_one(name, XX, idx, reg=None, mirror_123=False):
    path = find_ckpt(name)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.get('arch', 'mingru')
    idx = np.asarray(idx)
    if arch == 'wlob3':
        cfg.pop('arch')
        m = WorldLOB3Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'])
        m.eval()
        out = predict_wlob3(m, XX, idx, bs=24, dev='cuda', chunk=2500, amp=True)
        del m
        return out
    elif arch == 'wlob2':
        cfg.pop('arch')
        m = WorldLOB2Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'])
        m.eval()
        out = predict_wlob2(m, XX, idx, bs=24, dev='cuda', chunk=2500, amp=True)
        del m
        return out
    else:
        q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
        m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda()
        m.load_state_dict(ck['sd'])
        m.eval()
        out = predict(m, XX, idx, bs=24, chunk=5000)
        del m
        return out


def pred_fam(cks, XX, idx, reg=None, mirror_123=False):
    acc = None
    for c in cks:
        p = pred_one(c, XX, idx, reg=reg, mirror_123=mirror_123).astype(np.float32)
        acc = p if acc is None else (acc + p)
        torch.cuda.empty_cache()
    return acc / len(cks)


def sc_slice(y, p, w):
    if not np.any(w > 0):
        return np.nan
    return score(y, np.ascontiguousarray(p), w)[0]


def eval_table(title, fams_dict, base_key, y, m, R, C, age):
    print(f'\n==================== {title} ====================', flush=True)
    # 1. Standard slices
    cols = [
        ('ALL', R >= 0),
        ('r0', R == 0), ('r1', R == 1), ('r2', R == 2), ('r3', R == 3),
        ('r3noc1', (R == 3) & (C != 1)),
        ('c0', (R == 3) & (C == 0)), ('c1', (R == 3) & (C == 1)), ('c2', (R == 3) & (C == 2)),
    ]
    print('--- Standard Unweighted ---')
    print(f'{"Family":<16s}' + ''.join(f'{c:>8s}' for c, _ in cols))
    vals = {}
    for k, p in fams_dict.items():
        vals[k] = np.array([score(y[s], np.ascontiguousarray(p[s]), m[s])[0] for _, s in cols])
        print(f'{k:<16s}' + ''.join(f'{v:8.4f}' for v in vals[k]))
    for k in fams_dict:
        if k != base_key:
            print(f'{(k+"-"+base_key)[:16]:<16s}' + ''.join(f'{v:+8.4f}' for v in (vals[k] - vals[base_key])))

    # 2. Per-regime Quiet breakdown: normal (<300), quiet (>=300), ultra-quiet (>=1000)
    print('\n--- Per-Regime Quiet Breakdown (rows since last i0 quote change) ---')
    qcols = []
    for rk in range(4):
        qcols.append((f'r{rk}<300', (R == rk)[:, None] & (age < 300)))
        qcols.append((f'r{rk}>=300', (R == rk)[:, None] & (age >= 300)))
    qcols.append(('r3>=1000', (R == 3)[:, None] & (age >= 1000)))
    # Share of wy^2 in >=300 per regime
    shares = []
    for rk in range(4):
        m_rk = m.astype(np.float32) * (R == rk)[:, None]
        e_tot = (m_rk * (y[..., 0]**2 + y[..., 1]**2)).sum()
        e_q = (m_rk * (age >= 300) * (y[..., 0]**2 + y[..., 1]**2)).sum()
        shares.append(f'r{rk}:{100*e_q/max(e_tot,1e-9):.1f}%')
    print('Quiet (age>=300) wy^2 energy share in valid:', '  '.join(shares))
    print(f'{"Family":<16s}' + ''.join(f'{c:>9s}' for c, _ in qcols))
    qvals = {}
    mf = m.astype(np.float32)
    for k, p in fams_dict.items():
        qvals[k] = np.array([sc_slice(y, p, mf * cond) for _, cond in qcols])
        print(f'{k:<16s}' + ''.join(f'{v:9.4f}' for v in qvals[k]))
    for k in fams_dict:
        if k != base_key:
            print(f'{(k+"-"+base_key)[:16]:<16s}' + ''.join(f'{v:+9.4f}' for v in (qvals[k] - qvals[base_key])))

    # 3. Site-Proxy Quiet-Weighted (1x <300, 3x 300..999, 5x >=1000)
    wq = mf * (1.0 + 2.0 * (age >= 300) + 2.0 * (age >= 1000))
    print('\n--- Site-Proxy Quiet-Weighted (1x <300, 3x 300..999, 5x >=1000) ---')
    print(f'{"Family":<16s}' + ''.join(f'{c:>8s}' for c, _ in cols))
    wvals = {}
    for k, p in fams_dict.items():
        wvals[k] = np.array([score(y[s], np.ascontiguousarray(p[s]), wq[s])[0] for _, s in cols])
        print(f'{k:<16s}' + ''.join(f'{v:8.4f}' for v in wvals[k]))
    for k in fams_dict:
        if k != base_key:
            print(f'{(k+"-"+base_key)[:16]:<16s}' + ''.join(f'{v:+8.4f}' for v in (wvals[k] - wvals[base_key])))


def main():
    t0 = time.time()
    X, Y = load('train')
    VX, VY = load('valid')
    sp = splits()
    H = sp['hold']
    V2 = sp['v2']
    UN = np.array([.125, .241, .469, .657])
    RT_all = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1)
    RV_all = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    CT_all = np.load(D + 'lt_cluster_train.npy')
    CV_all = np.load(D + 'lt_cluster_valid.npy')
    VM_all = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
    HPM = np.asarray(np.load(D + 'train_pm.npy', mmap_mode='r')[H]).astype(np.float32)

    yv_all = np.asarray(VY[:]).astype(np.float32)
    yh = np.asarray(Y[H]).astype(np.float32)

    print('Computing exact quote ages on VALID (1873) and HOLD (400)...', flush=True)
    age_v = compute_quote_age_gpu(VX, RV_all)
    age_h = compute_quote_age_gpu(X[H], RT_all[H])
    print(f'Quote ages computed in {time.time()-t0:.1f}s', flush=True)

    # ==================== PART 1: OUT-OF-PERIOD (SOLO-TRAIN -> VALID 1873 & HOLD 400) ====================
    all_v_idx = np.arange(len(VX))
    p_qd_v = pred_fam(['QD_s300', 'QD_s400', 'QD_s500'], VX, all_v_idx, reg=RV_all, mirror_123=False)
    p_wl2_v = pred_fam(['WLOB2ST_s300', 'WLOB2ST_s400', 'WLOB2ST_s500'], VX, all_v_idx, reg=RV_all, mirror_123=True)
    p_wl3_v = pred_fam(['WLOB3HZST_s300_ev3', 'WLOB3HZST_s400_ev3', 'WLOB3HZST_s500_ev3'], VX, all_v_idx, reg=RV_all, mirror_123=True)

    p_qd_h = pred_fam(['QD_s300', 'QD_s400', 'QD_s500'], X, H, reg=RT_all, mirror_123=False)
    p_wl2_h = pred_fam(['WLOB2ST_s300', 'WLOB2ST_s400', 'WLOB2ST_s500'], X, H, reg=RT_all, mirror_123=True)
    p_wl3_h = pred_fam(['WLOB3HZST_s300_ev3', 'WLOB3HZST_s400_ev3', 'WLOB3HZST_s500_ev3'], X, H, reg=RT_all, mirror_123=True)

    oop_v = {
        'QD': p_qd_v,
        'WL2ST_2v': p_wl2_v,
        'WL3HZST_2v': p_wl3_v,
        '60WL3+40WL2': 0.60 * p_wl3_v + 0.40 * p_wl2_v,
        '50WL3+50QD': 0.50 * p_wl3_v + 0.50 * p_qd_v,
        '35QD+25W2+40W3': 0.35 * p_qd_v + 0.25 * p_wl2_v + 0.40 * p_wl3_v,
    }
    eval_table('PART 1A: OUT-OF-PERIOD VALID (1873 seqs, solo-train)', oop_v, 'QD', yv_all, VM_all, RV_all, CV_all, age_v)

    oop_h = {
        'QD': p_qd_h,
        'WL2ST_2v': p_wl2_h,
        'WL3HZST_2v': p_wl3_h,
        '60WL3+40WL2': 0.60 * p_wl3_h + 0.40 * p_wl2_h,
        '35QD+25W2+40W3': 0.35 * p_qd_h + 0.25 * p_wl2_h + 0.40 * p_wl3_h,
    }
    eval_table('PART 1B: TRAIN-PERIOD UNSEEN HOLD (400 seqs, HPM weights)', oop_h, 'QD', yh, HPM, RT_all[H], CT_all[H], age_h)

    del p_qd_v, p_wl2_v, p_wl3_v, p_qd_h, p_wl2_h, p_wl3_h
    torch.cuda.empty_cache()

    # ==================== PART 2: HONEST UNSEEN_V2 (937 seqs, V1-ONLY MODELS) ====================
    yv2 = yv_all[V2]
    mv2 = VM_all[V2]
    rv2 = RV_all[V2]
    cv2 = CV_all[V2]
    age_v2 = age_v[V2]

    p_stqu = pred_fam(['STQU_s96', 'STQU_s197', 'STQU_s300'], VX, V2, reg=RV_all)
    p_stb = pred_fam(['STB_s96', 'STB_s197'], VX, V2, reg=RV_all)
    p_sts = pred_fam(['STS_s96'], VX, V2, reg=RV_all)
    p_stw2 = pred_fam(['STW2R_s96', 'STW2R_s197'], VX, V2, reg=RV_all)
    p_wl2v1 = pred_fam(['WLOB2R_e9_s96', 'WLOB2R_e9_s197', 'WLOB2R_e9_s300'], VX, V2, reg=RV_all)
    p_wl3v1 = pred_fam(['WL3HZV1_s96', 'WL3HZV1_s197', 'WL3HZV1_s300'], VX, V2, reg=RV_all)

    # Construct RT96-like baseline on UNSEEN_V2 (r0: STQU, r1,r2,r3: STW2R)
    def route(p0, p1, p2, p3):
        out = np.empty_like(p0)
        for rk, pr in enumerate([p0, p1, p2, p3]):
            out[rv2 == rk] = pr[rv2 == rk]
        return out

    p_rt91_proxy = route(p_stqu, p_stqu, p_stqu, 0.67 * p_stb + 0.33 * p_stqu)
    p_rt96_proxy = route(p_stqu, p_stw2, p_stw2, p_stw2)
    p_w3_pure = route(p_stqu, p_wl3v1, p_wl3v1, p_wl3v1)
    p_w3_w2_mix = 0.60 * p_wl3v1 + 0.40 * p_stw2
    p_rt97_pureW = route(p_stqu, p_w3_w2_mix, p_w3_w2_mix, p_w3_w2_mix)
    p_rt97_hybB = route(
        0.75 * p_stqu + 0.25 * p_wl3v1,
        p_w3_w2_mix,
        p_w3_w2_mix,
        0.75 * p_w3_w2_mix + 0.25 * (0.5 * p_sts + 0.5 * p_stb),
    )

    v2_fams = {
        'STQU_3s': p_stqu,
        'STB_2s': p_stb,
        'STS_1s': p_sts,
        'STW2R_2s(RT96)': p_stw2,
        'WL2R_V1_1v': p_wl2v1,
        'WL3HZ_V1_1v': p_wl3v1,
        '60WL3+40STW2R': p_w3_w2_mix,
        'PROXY_RT91ab': p_rt91_proxy,
        'PROXY_RT96': p_rt96_proxy,
        'PROXY_RT97_pW': p_rt97_pureW,
        'PROXY_RT97_hyB': p_rt97_hybB,
    }
    eval_table('PART 2: HONEST UNSEEN_V2 (937 seqs, V1-only models)', v2_fams, 'PROXY_RT96', yv2, mv2, rv2, cv2, age_v2)

    # Optimal per-regime weight grid under BOTH Unweighted & Site-Proxy Quiet-Weighted
    wq2 = mv2 * (1.0 + 2.0 * (age_v2 >= 300) + 2.0 * (age_v2 >= 1000))
    print('\n==================== PART 3: OPTIMAL PER-REGIME BLEND SWEEP ON UNSEEN_V2 ====================')
    for rk in range(4):
        s = (rv2 == rk)
        print(f'\n--- Regime r{rk} (n={s.sum()} seqs) ---')
        mg_r = p_stqu[s] if rk < 3 else (0.55 * p_sts[s] + 0.45 * p_stb[s])
        best_u = (-1, None)
        best_q = (-1, None)
        for alpha_w3 in [0.0, 0.35, 0.50, 0.65, 0.80, 1.0]:
            pw = alpha_w3 * p_wl3v1[s] + (1.0 - alpha_w3) * p_stw2[s]
            for mix_w in [0.0, 0.20, 0.35, 0.50, 0.70, 0.85, 1.0]:
                pred_r = mix_w * pw + (1.0 - mix_w) * mg_r
                su = score(yv2[s], np.ascontiguousarray(pred_r), mv2[s])[0]
                sq = score(yv2[s], np.ascontiguousarray(pred_r), wq2[s])[0]
                if su > best_u[0]:
                    best_u = (su, (alpha_w3, mix_w, sq))
                if sq > best_q[0]:
                    best_q = (sq, (alpha_w3, mix_w, su))
        su_96 = score(yv2[s], np.ascontiguousarray(p_rt96_proxy[s]), mv2[s])[0]
        sq_96 = score(yv2[s], np.ascontiguousarray(p_rt96_proxy[s]), wq2[s])[0]
        print(f'  RT96_proxy:        unw={su_96:.4f}  quietW={sq_96:.4f}')
        print(f'  Best Unweighted:   unw={best_u[0]:.4f} ({best_u[0]-su_96:+.4f})  quietW={best_u[1][2]:.4f} ({best_u[1][2]-sq_96:+.4f})  @ w3_share={best_u[1][0]:.2f}, mix_wlob={best_u[1][1]:.2f}')
        print(f'  Best QuietWeight:  unw={best_q[1][2]:.4f} ({best_q[1][2]-su_96:+.4f})  quietW={best_q[0]:.4f} ({best_q[0]-sq_96:+.4f})  @ w3_share={best_q[1][0]:.2f}, mix_wlob={best_q[1][1]:.2f}')

    print(f'\nALL DONE in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
