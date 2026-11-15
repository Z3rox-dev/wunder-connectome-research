"""Out-of-Period Gatekeeper & Forensic Quiet-Stretch Judge for WorldLOB4 (WLOB4ST_s{300,400,500}).
Evaluates strictly out-of-period (solo-train -> VALID 1873 & HOLD 400):
  1. Trained RGLRUv4 bias-tau percentiles + 5,000-row synthetic freeze stability (h_max & pred_rms).
  2. Standard Unweighted, Fine-Grained Age Breakdown (0..20, 20..100, 100..300, 300..1000, >=1000),
     and Site-Proxy Quiet-Weighted Judge (1x <300, 3x 300..999, 5x >=1000) vs QD, WLOB2ST, WLOB3HZST.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import load, splits, score, Net, predict, D, FASTSCAN
from mirror import MirrorT
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4

FASTSCAN[0] = True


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
        xd = torch.from_numpy(np.array(XX[i0:i1], dtype=np.float32)).cuda().double()
        rg = torch.from_numpy(reg[i0:i1]).cuda().long()

        def gk(z):
            zf = z.reshape(z.shape[0], -1)
            pcf = torch.special.ndtr(zf) * 99.0
            jf = pcf.floor().clamp(0, 98).long()
            p_b = pq[rg]
            g0 = torch.gather(p_b, 1, jf)
            g1 = torch.gather(p_b, 1, (jf + 1).clamp_max(99))
            return (g0 + (pcf - jf) * (g1 - g0)).reshape(z.shape)

        mb = gk(xd[..., 0:11]) @ pA0.T
        ma = gk(xd[..., 11:22]) @ pA1.T
        e = mb[..., 0].round()
        db0 = (-mb[..., 1]).round().clamp(1.0, 256.0)
        da0 = (-ma[..., 1]).round().clamp(1.0, 256.0)
        chg = torch.zeros((i1 - i0, L), dtype=torch.bool, device='cuda')
        chg[:, 0] = True
        chg[:, 1:] = ((e[:, 1:] - db0[:, 1:]) != (-db0[:, :-1])) | ((e[:, 1:] + da0[:, 1:]) != da0[:, :-1])
        chg_np = chg.cpu().numpy()
        ar = np.arange(L, dtype=np.int32)[None, :]
        ages[i0:i1] = ar - np.maximum.accumulate(np.where(chg_np, ar, 0), axis=1)
    return ages


def has_ckpt(name):
    return any(os.path.exists(p) for p in [f'/workspace/cx/agy_exp/runs/{name}.pt', f'/workspace/cx/runs/{name}.pt'])


def find_ckpt(name):
    for p in [f'/workspace/cx/agy_exp/runs/{name}.pt', f'/workspace/cx/runs/{name}.pt']:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


@torch.no_grad()
def inspect_freeze_and_taus(name, VX, RV_all):
    path = find_ckpt(name)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.pop('arch')
    m = (WorldLOB4Net if arch == 'wlob4' else WorldLOB3Net)(ck['dscale'], **cfg).cuda().eval()
    m.load_state_dict(ck['sd'])
    print(f'\n--- FORENSIC CHECK: {name} ({arch}) ---', flush=True)
    for li, cell in enumerate(m.rnn.cells):
        H = cell.H
        b_kf = cell.lin.bias[:H].detach().float().cpu().numpy()
        taus = 1.0 + np.exp(np.clip(b_kf, -20, 15))
        pcts = np.percentile(taus, [10, 50, 75, 90, 99, 100])
        extra = ''
        if hasattr(cell, 'r_kf_b'):
            rk = cell.r_kf_b.detach().float().cpu().numpy()
            extra = ' | r_kf_b mean per reg: ' + ' '.join(f'r{r}:{rk[r].mean():+.3f}' for r in range(4))
        print(f'  L{li} bias-tau [10,50,75,90,99,max]: {[round(float(v), 1) for v in pcts]}{extra}', flush=True)

    # 5,000-row synthetic freeze on 4 representative sequences (r0, r1, r2, r3)
    idxs = [int(np.where(RV_all == r)[0][0]) for r in range(4)]
    x0 = torch.from_numpy(np.array(VX[idxs, :500], dtype=np.float32)).cuda()
    xf = torch.cat([x0, x0[:, 499:500].expand(-1, 5000, -1).clone()], dim=1)
    xf[:, 500:, 109:112] = 0.0
    m.tick_r = torch.tensor([0, 1, 2, 3], device='cuda')
    o0, (rh0, _) = m(xf[:, :500], None)
    of, (rhf, _) = m(xf, None)
    print('  h_max active(t=499) -> frozen(t=5499):',
          [round(h[0].abs().max().item(), 2) for h in rh0], '->',
          [round(h[0].abs().max().item(), 2) for h in rhf], flush=True)
    for r in range(4):
        p_act = o0[r, 450:500, :2].pow(2).mean().sqrt().item()
        p_frz = of[r, -100:, :2].pow(2).mean().sqrt().item()
        print(f'  r{r} pred_rms active={p_act:.3f} -> freeze5000={p_frz:.3f}', flush=True)
    del m
    torch.cuda.empty_cache()


@torch.no_grad()
def pred_fam(cks, XX, idx, mir_obj=None):
    acc = None
    idx = np.asarray(idx)
    for c in cks:
        path = find_ckpt(c)
        ck = torch.load(path, map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg'])
        arch = cfg.get('arch', 'mingru')
        if arch == 'wlob4':
            cfg.pop('arch')
            m = WorldLOB4Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'])
            p = predict_wlob4(m, XX, idx, bs=32, dev='cuda', chunk=2500, amp=True, mir=mir_obj, mirreg=(1, 2, 3))
            del m
        elif arch == 'wlob3':
            cfg.pop('arch')
            m = WorldLOB3Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'])
            p = predict_wlob3(m, XX, idx, bs=32, dev='cuda', chunk=2500, amp=True, mir=mir_obj, mirreg=(1, 2, 3))
            del m
        elif arch == 'wlob2':
            cfg.pop('arch')
            m = WorldLOB2Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'])
            p = predict_wlob2(m, XX, idx, bs=32, dev='cuda', chunk=2500, amp=True)
            del m
        else:
            q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
            m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda().eval()
            m.load_state_dict(ck['sd'])
            p = predict(m, XX, idx, bs=32, chunk=5000)
            del m
        acc = p.astype(np.float32) if acc is None else (acc + p.astype(np.float32))
        torch.cuda.empty_cache()
    return acc / len(cks)


def sc_slice(y, p, w):
    if not np.any(w > 0):
        return np.nan
    return score(y, np.ascontiguousarray(p), w)[0]


def eval_table(title, fams_dict, base_key, y, m, R, C, age):
    print(f'\n==================== {title} ====================', flush=True)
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

    print('\n--- Per-Regime Quiet Breakdown (rows since last i0 quote change) ---')
    qcols = []
    for rk in range(4):
        qcols.append((f'r{rk}<300', (R == rk)[:, None] & (age < 300)))
        qcols.append((f'r{rk}>=300', (R == rk)[:, None] & (age >= 300)))
    qcols.append(('r0>=1000', (R == 0)[:, None] & (age >= 1000)))
    qcols.append(('r3>=1000', (R == 3)[:, None] & (age >= 1000)))
    print(f'{"Family":<16s}' + ''.join(f'{c:>9s}' for c, _ in qcols))
    qvals = {}
    mf = m.astype(np.float32)
    for k, p in fams_dict.items():
        qvals[k] = np.array([sc_slice(y, p, mf * cond) for _, cond in qcols])
        print(f'{k:<16s}' + ''.join(f'{v:9.4f}' for v in qvals[k]))
    for k in fams_dict:
        if k != base_key:
            print(f'{(k+"-"+base_key)[:16]:<16s}' + ''.join(f'{v:+9.4f}' for v in (qvals[k] - qvals[base_key])))

    wq = mf * (1.0 + 2.0 * (age >= 300) + 2.0 * (age >= 1000))
    print('\n--- Site-Proxy Quiet-Weighted (1x <300, 3x 300..999, 5x >=1000) ---')
    print(f'{"Family":<16s}' + ''.join(f'{c:>8s}' for c, _ in cols))
    wvals = {}
    for k, p in fams_dict.items():
        wvals[k] = np.array([score(y[s], np.ascontiguousarray(p[s]), wq[s])[0] for _, s in cols])
        print(f'{k:<16s}' + ''.join(f'{v:8.4f}' for v in wvals[k]))
    for k in fams_dict:
        if k != base_key:
            print(f'{(k+"-"+base_key)[:16]:<16s}' + ''.join(f'{v:+8.4f}' for v in (wvals[k] - wvals[base_key])), flush=True)


def main():
    t0 = time.time()
    X, Y = load('train')
    VX, VY = load('valid')
    sp = splits()
    H = sp['hold']
    UN = np.array([.125, .241, .469, .657])
    RT_all = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1)
    RV_all = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    CT_all = np.load(D + 'lt_cluster_train.npy')
    CV_all = np.load(D + 'lt_cluster_valid.npy')
    VM_all = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32)
    HPM = np.array(np.load(D + 'train_pm.npy', mmap_mode='r')[H], dtype=np.float32)
    yv_all = np.array(VY[:], dtype=np.float32)
    yh = np.array(Y[H], dtype=np.float32)

    inspect_freeze_and_taus('WLOB3HZST_s300', VX, RV_all)
    inspect_freeze_and_taus('WLOB4ST_s300', VX, RV_all)

    age_v = compute_quote_age_gpu(VX, RV_all)
    age_h = compute_quote_age_gpu(X[H], RT_all[H])
    MIR = MirrorT().cuda()

    all_v = np.arange(len(VX))
    seeds = [s for s in (300, 400, 500) if has_ckpt(f'WLOB4ST_s{s}')]
    print(f'Evaluating WLOB4ST seeds found: {seeds}', flush=True)
    assert len(seeds) >= 1, "No WLOB4ST checkpoints found!"

    p_qd_m = pred_fam([f'QD_s{s}' for s in seeds], VX, all_v)
    p_wl3_m = pred_fam([f'WLOB3HZST_s{s}' for s in seeds], VX, all_v, mir_obj=MIR)
    p_wl4_1v = pred_fam([f'WLOB4ST_s{s}' for s in seeds], VX, all_v, mir_obj=None)
    p_wl4_2v = pred_fam([f'WLOB4ST_s{s}' for s in seeds], VX, all_v, mir_obj=MIR)

    p_qd_3s = p_qd_m if len(seeds) == 3 else pred_fam(['QD_s300', 'QD_s400', 'QD_s500'], VX, all_v)
    p_wl2_3s = pred_fam(['WLOB2ST_s300', 'WLOB2ST_s400', 'WLOB2ST_s500'], VX, all_v, mir_obj=MIR)
    p_wl3_3s = p_wl3_m if len(seeds) == 3 else pred_fam(['WLOB3HZST_s300', 'WLOB3HZST_s400', 'WLOB3HZST_s500'], VX, all_v, mir_obj=MIR)

    fams_v = {
        f'QD_{len(seeds)}s': p_qd_m,
        f'WL3HZ_{len(seeds)}s_2v': p_wl3_m,
        f'WL4ST_{len(seeds)}s_1v': p_wl4_1v,
        f'WL4ST_{len(seeds)}s_2v': p_wl4_2v,
        'QD_3s': p_qd_3s,
        'WL2ST_3s_2v': p_wl2_3s,
        'WL3HZ_3s_2v': p_wl3_3s,
        '60WL4+40WL3': 0.60 * p_wl4_2v + 0.40 * p_wl3_3s,
        '50WL4+50QD': 0.50 * p_wl4_2v + 0.50 * p_qd_3s,
        '45WL4+20WL3+35QD': 0.45 * p_wl4_2v + 0.20 * p_wl3_3s + 0.35 * p_qd_3s,
    }
    eval_table(f'PART 1A: OUT-OF-PERIOD VALID (1873 seqs, seeds={seeds})', fams_v, f'WL3HZ_{len(seeds)}s_2v', yv_all, VM_all, RV_all, CV_all, age_v)

    p_qd_h = pred_fam([f'QD_s{s}' for s in seeds], X, H)
    p_wl3_h = pred_fam([f'WLOB3HZST_s{s}' for s in seeds], X, H, mir_obj=MIR)
    p_wl4_h = pred_fam([f'WLOB4ST_s{s}' for s in seeds], X, H, mir_obj=MIR)
    fams_h = {
        f'QD_{len(seeds)}s': p_qd_h,
        f'WL3HZ_{len(seeds)}s_2v': p_wl3_h,
        f'WL4ST_{len(seeds)}s_2v': p_wl4_h,
        '50WL4+50QD': 0.50 * p_wl4_h + 0.50 * p_qd_h,
    }
    eval_table(f'PART 1B: IN-PERIOD HOLD (400 seqs, seeds={seeds})', fams_h, f'WL3HZ_{len(seeds)}s_2v', yh, HPM, RT_all[H], CT_all[H], age_h)
    print(f'\nDONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
