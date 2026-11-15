"""Dual-Gate Wave-6 Evaluator (OOP Solo-Train VALID + Unseen V2 Honest Student Judge).

Supports:
  --mode oop : Gate 1 on main (solo-train WLOB6ST_s300 vs WLOB5ST_s300, WLOB5GST_s300, WLOB4ST_s300, QD_3s
               on all 1,873 unseen OOP valid seqs, including QuietW, per-regime quote-age cells, and WL6+WL5 blends).
  --mode v2  : Gate 2 on main (fixed TQU teacher, paired seed=96 on 937 unseen V2 seqs:
               STW6T_s96 & STW6TR0_s96 vs STW5T_s96, STW5GT_s96, STW4T_s96, STW2C_s96, STQU_3s,
               plus unlabeled teacher fidelity on r0 quiet cells [300-1k, >=1000], freeze5000 stability,
               and V2_even<->V2_odd CV blends).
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
from common import load, splits, score, Net, predict, D, WARM, FASTSCAN
from mirror import MirrorT
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from agy_exp.models_v6 import WorldLOB6Net
from agy_exp.train_wlob6 import predict_wlob6
from agy_exp.eval_wlob4_gate import compute_quote_age_gpu, sc_slice
from agy_exp.eval_wave4_v2 import bootstrap_diff

FASTSCAN[0] = True
SEARCH_DIRS = [
    '/workspace/cx/agy_exp/runs',
    '/workspace/cx/runs',
    '/dev/shm/agy_w5',
    '/dev/shm/cl_r',
]


def find_ckpt(name):
    for d in SEARCH_DIRS:
        p = os.path.join(d, f'{name}.pt')
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def has_ckpt(name):
    return any(os.path.exists(os.path.join(d, f'{name}.pt')) for d in SEARCH_DIRS)


@torch.no_grad()
def inspect_freeze_and_taus_v6(name, VX, RV_all):
    path = find_ckpt(name)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.pop('arch')
    cls = {'wlob6': WorldLOB6Net, 'wlob5': WorldLOB5Net, 'wlob4': WorldLOB4Net, 'wlob3': WorldLOB3Net}[arch]
    m = cls(ck['dscale'], **cfg).cuda().eval()
    m.load_state_dict(ck['sd'], strict=True)
    print(f'\n--- FORENSIC CHECK: {name} ({arch}, cell={cfg.get("cell", "")}) ---', flush=True)
    for li, cell in enumerate(m.rnn.cells):
        if hasattr(cell, 'lin') and hasattr(cell, 'H'):
            H = cell.H
            b_kf = cell.lin.bias[:H].detach().float().cpu().numpy()
        elif hasattr(cell, 'b_proj'):
            b_kf = cell.b_proj.bias.detach().float().cpu().numpy()
        else:
            continue
        extra = ''
        if hasattr(cell, 'r_kf_b'):
            rk = cell.r_kf_b.detach().float().cpu().numpy().reshape(4, -1)
            extra = ' | r_kf_b mean: ' + ' '.join(f'r{r}:{rk[r].mean():+.3f}' for r in range(4))
        if arch == 'wlob6' and hasattr(cell, 'n_row'):
            b_kf_r0 = b_kf[None, :] + (cell.r_kf_b.detach().float().cpu().numpy() if hasattr(cell, 'r_kf_b') else 0.0)
            for tag, sl in (('row0..95', slice(0, cell.n_row)),
                            ('act96..143', slice(cell.n_row, cell.n_row + cell.n_act)),
                            ('ev144..191', slice(cell.n_row + cell.n_act, H))):
                taus = 1.0 + np.exp(np.clip(b_kf[sl], -20, 15))
                pcts = np.percentile(taus, [10, 50, 90, 100])
                print(f'  L{li} [{tag}] bias-tau [10,50,90,max]: {[round(float(v), 1) for v in pcts]}', flush=True)
            if extra:
                print(f'  L{li}{extra}', flush=True)
        else:
            taus = 1.0 + np.exp(np.clip(b_kf, -20, 15))
            pcts = np.percentile(taus, [10, 50, 75, 90, 99, 100])
            print(f'  L{li} bias-tau [10,50,75,90,99,max]: {[round(float(v), 1) for v in pcts]}{extra}', flush=True)

    if hasattr(m, 'rnn') and getattr(m.rnn, 'ev_ring', None) is not None:
        er = m.rnn.ev_ring
        age_w = er.r_age_w.detach().float().cpu().numpy()
        print(f'  EventRingAttn r0..r3 age_w mean: {[round(float(age_w[r].mean()), 3) for r in range(4)]}', flush=True)

    if hasattr(m, 'r_head_dw'):
        dw_rms = m.r_head_dw.detach().float().pow(2).mean(dim=(1, 2)).sqrt().cpu().numpy()
        w0_rms = float(m.head.weight.detach().float().pow(2).mean().sqrt().item())
        print(f'  Untied readout RMS: shared={w0_rms:.4f} | r_head_dw={[round(float(v), 4) for v in dw_rms]}', flush=True)

    idxs = [int(np.where(RV_all == r)[0][0]) for r in range(4)]
    x0 = torch.from_numpy(np.array(VX[idxs, :500], dtype=np.float32)).cuda()
    xf = torch.cat([x0, x0[:, 499:500].expand(-1, 5000, -1).clone()], dim=1)
    xf[:, 500:, 109:112] = 0.0
    m.tick_r = torch.tensor([0, 1, 2, 3], device='cuda')
    o0, (rh0, _) = m(xf[:, :500], None)
    of, (rhf, _) = m(xf, None)
    hs0 = rh0[0] if arch == 'wlob6' else rh0
    hsf = rhf[0] if arch == 'wlob6' else rhf
    print('  state_max active(t=499) -> frozen(t=5499):',
          [round(h[0].abs().max().item(), 2) for h in hs0], '->',
          [round(h[0].abs().max().item(), 2) for h in hsf], flush=True)
    for r in range(4):
        p_act = o0[r, 450:500, :2].pow(2).mean().sqrt().item()
        p_frz = of[r, -100:, :2].pow(2).mean().sqrt().item()
        print(f'  r{r} pred_rms active={p_act:.3f} -> freeze5000={p_frz:.3f}', flush=True)
    del m
    torch.cuda.empty_cache()


@torch.no_grad()
def pred_cks(cks, XX, idx, mir_obj=None, bs=24):
    acc = None
    idx = np.asarray(idx)
    for c in cks:
        path = find_ckpt(c)
        ck = torch.load(path, map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg'])
        arch = cfg.get('arch', 'mingru')
        if arch == 'wlob6':
            cfg.pop('arch')
            m = WorldLOB6Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'], strict=True)
            p = predict_wlob6(m, XX, idx, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir_obj, mirreg=(1, 2, 3))
            del m
        elif arch == 'wlob5':
            cfg.pop('arch')
            m = WorldLOB5Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'], strict=True)
            p = predict_wlob5(m, XX, idx, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir_obj, mirreg=(1, 2, 3))
            del m
        elif arch == 'wlob4':
            cfg.pop('arch')
            m = WorldLOB4Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'], strict=True)
            p = predict_wlob4(m, XX, idx, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir_obj, mirreg=(1, 2, 3))
            del m
        elif arch == 'wlob3':
            cfg.pop('arch')
            m = WorldLOB3Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'], strict=True)
            p = predict_wlob3(m, XX, idx, bs=bs, dev='cuda', chunk=2500, amp=True, mir=mir_obj, mirreg=(1, 2, 3))
            del m
        elif arch == 'wlob2':
            cfg.pop('arch')
            m = WorldLOB2Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'], strict=True)
            p = predict_wlob2(m, XX, idx, bs=bs, dev='cuda', chunk=2500, amp=True)
            del m
        else:
            q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
            m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda().eval()
            m.load_state_dict(ck['sd'], strict=True)
            p = predict(m, XX, idx, bs=32, chunk=5000)
            del m
        acc = p.astype(np.float32) if acc is None else (acc + p.astype(np.float32))
        torch.cuda.empty_cache()
    return acc / len(cks)


def print_full_tables(tag_title, fams, base, y, m, R, C, age):
    cols = [
        ('ALL', R >= 0), ('r0', R == 0), ('r1', R == 1), ('r2', R == 2), ('r3', R == 3),
        ('r3noc1', (R == 3) & (C != 1)),
        ('c0', (R == 3) & (C == 0)), ('c1', (R == 3) & (C == 1)), ('c2', (R == 3) & (C == 2)),
    ]
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    mq = m * qw

    for title, m_use in [(f'{tag_title} — STANDARD UNWEIGHTED', m),
                         (f'{tag_title} — QUIET-WEIGHTED (1x/3x/5x)', mq)]:
        print(f'\n==================== {title} ====================', flush=True)
        print(f'{"Model":<18s}' + ''.join(f'{c:>8s}' for c, _ in cols) + f'   boot_diff +- sd (vs {base})')
        for k, p in fams.items():
            vals = [score(y[s], np.ascontiguousarray(p[s]), m_use[s])[0] for _, s in cols]
            bd, bsd = bootstrap_diff(y, p, fams[base], m_use) if k != base else (0.0, 0.0)
            bstr = f'  {bd:+.4f} +- {bsd:.4f}' if k != base else ''
            print(f'{k:<18s}' + ''.join(f'{v:8.4f}' for v in vals) + bstr, flush=True)

    print(f'\n==================== {tag_title} — PER-REGIME QUOTE-AGE CELLS ====================', flush=True)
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
    print(f'{"Model":<18s}' + ''.join(f'{c:>10s}' for c, _ in qcols))
    for k, p in fams.items():
        row = [sc_slice(y, p, m * cond) for _, cond in qcols]
        print(f'{k:<18s}' + ''.join(f'{v:10.4f}' for v in row), flush=True)


def run_oop(bs=24):
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32)
    UN = np.array([.125, .241, .469, .657], np.float32)
    RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    CV = np.load(D + 'lt_cluster_valid.npy')
    yv = np.asarray(VY[:], dtype=np.float32)
    age_v = compute_quote_age_gpu(VX, RV)
    MIR = MirrorT().cuda()
    all_v = np.arange(len(VX))

    for nm in ['WLOB4ST_s300', 'WLOB5ST_s300', 'WLOB5GST_s300', 'WLOB6ST_s300']:
        if has_ckpt(nm):
            inspect_freeze_and_taus_v6(nm, VX, RV)

    fams = {}
    if all(has_ckpt(f'QD_s{s}') for s in (300, 400, 500)):
        fams['QD_3s'] = pred_cks(['QD_s300', 'QD_s400', 'QD_s500'], VX, all_v, bs=bs)
    if has_ckpt('WLOB3HZST_s300'):
        fams['WL3HZ_s300_2v'] = pred_cks(['WLOB3HZST_s300'], VX, all_v, mir_obj=MIR, bs=bs)
    if has_ckpt('WLOB4ST_s300'):
        fams['WL4ST_s300_2v'] = pred_cks(['WLOB4ST_s300'], VX, all_v, mir_obj=MIR, bs=bs)
    if has_ckpt('WLOB5ST_s300'):
        fams['WL5RG_s300_1v'] = pred_cks(['WLOB5ST_s300'], VX, all_v, mir_obj=None, bs=bs)
        fams['WL5RG_s300_2v'] = pred_cks(['WLOB5ST_s300'], VX, all_v, mir_obj=MIR, bs=bs)
    if has_ckpt('WLOB5GST_s300'):
        fams['WL5GLA_s300_1v'] = pred_cks(['WLOB5GST_s300'], VX, all_v, mir_obj=None, bs=bs)
        fams['WL5GLA_s300_2v'] = pred_cks(['WLOB5GST_s300'], VX, all_v, mir_obj=MIR, bs=bs)
    if has_ckpt('WLOB6ST_s300'):
        fams['WL6RG_s300_1v'] = pred_cks(['WLOB6ST_s300'], VX, all_v, mir_obj=None, bs=bs)
        fams['WL6RG_s300_2v'] = pred_cks(['WLOB6ST_s300'], VX, all_v, mir_obj=MIR, bs=bs)

    if 'WL6RG_s300_2v' in fams and 'WL5RG_s300_2v' in fams:
        fams['55WL6+45WL5RG_2v'] = 0.55 * fams['WL6RG_s300_2v'] + 0.45 * fams['WL5RG_s300_2v']
    if 'WL6RG_s300_2v' in fams and 'WL5GLA_s300_2v' in fams:
        fams['55WL6+45WL5G_2v'] = 0.55 * fams['WL6RG_s300_2v'] + 0.45 * fams['WL5GLA_s300_2v']

    base = 'WL5RG_s300_1v' if 'WL5RG_s300_1v' in fams else list(fams.keys())[0]
    print_full_tables('OOP VALID (1,873 SEQS, SOLO-TRAIN s300)', fams, base, yv, VM, RV, CV, age_v)


def run_v2(bs=24):
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32)
    UN = np.array([.125, .241, .469, .657], np.float32)
    RV_all = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    CV_all = np.load(D + 'lt_cluster_valid.npy')
    sp = splits()
    v2 = sp['v2']
    yv = np.asarray(VY[v2], dtype=np.float32)
    mv = VM[v2]
    Rv = RV_all[v2]
    Cv = CV_all[v2]
    age_all = compute_quote_age_gpu(VX, RV_all)
    age = age_all[v2]
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    mq = mv * qw

    for nm in ['STW4T_s96', 'STW5T_s96', 'STW5GT_s96', 'STW6T_s96', 'STW6TR0_s96']:
        if has_ckpt(nm):
            inspect_freeze_and_taus_v6(nm, VX, RV_all)

    fams = {}
    if has_ckpt('STQU_s96'):
        fams['STQU_s96'] = pred_cks(['STQU_s96'], VX, v2, bs=bs)
    if all(has_ckpt(f'STQU_s{s}') for s in (96, 197, 300)):
        fams['STQU_3s'] = pred_cks(['STQU_s96', 'STQU_s197', 'STQU_s300'], VX, v2, bs=bs)
    for extra in [
        'STW2C_s96', 'STW3T_s96', 'STW4T_s96', 'STW5T_s96', 'STW5GT_s96', 'STW6T_s96', 'STW6TR0_s96'
    ]:
        if has_ckpt(extra):
            fams[extra] = pred_cks([extra], VX, v2, bs=bs)

    if 'STW6T_s96' in fams and 'STW5T_s96' in fams:
        fams['55WL6T+45WL5T'] = 0.55 * fams['STW6T_s96'] + 0.45 * fams['STW5T_s96']
    if 'STW6TR0_s96' in fams and 'STW5T_s96' in fams:
        fams['55WL6TR0+45WL5T'] = 0.55 * fams['STW6TR0_s96'] + 0.45 * fams['STW5T_s96']
    if 'STW6T_s96' in fams and 'STW5GT_s96' in fams:
        fams['55WL6T+45WL5GT'] = 0.55 * fams['STW6T_s96'] + 0.45 * fams['STW5GT_s96']
    if 'STW6TR0_s96' in fams and 'STQU_3s' in fams:
        p_rt = fams['STW6TR0_s96'].copy()
        r0_m = (Rv == 0)
        p_rt[r0_m] = 0.5 * fams['STW6TR0_s96'][r0_m] + 0.5 * fams['STQU_3s'][r0_m]
        fams['r0_50WL6TR0_50STQU'] = p_rt

    base = 'STW5T_s96' if 'STW5T_s96' in fams else list(fams.keys())[0]
    print_full_tables('UNSEEN V2 (937 SEQS, FIXED TQU TEACHER, s96)', fams, base, yv, mv, Rv, Cv, age)

    tch_paths = ['/dev/shm/valid_tchTQU.npy', '/dev/shm/cl_r/valid_tchTQU.npy', '/workspace/cx/data/valid_tchTQU.npy']
    tch_p = next((tp for tp in tch_paths if os.path.exists(tp)), None)
    if tch_p is not None:
        tch = np.asarray(np.load(tch_p, mmap_mode='r')[v2], dtype=np.float32)
        print('\n==================== UNLABELED TEACHER FIDELITY (ALL ROWS >= 99, CORR WITH TQU) ====================', flush=True)
        fcols = [
            ('r0<100', (Rv == 0)[:, None] & (age < 100)),
            ('r0:100-300', (Rv == 0)[:, None] & (age >= 100) & (age < 300)),
            ('r0:300-1k', (Rv == 0)[:, None] & (age >= 300) & (age < 1000)),
            ('r0>=1000', (Rv == 0)[:, None] & (age >= 1000)),
            ('r1>=300', (Rv == 1)[:, None] & (age >= 300)),
            ('r3>=1000', (Rv == 3)[:, None] & (age >= 1000)),
        ]
        print(f'{"Student":<18s}' + ''.join(f'{c:>11s}' for c, _ in fcols))
        valid_step = (np.arange(age.shape[1])[None, :] >= WARM)
        for k, p in fams.items():
            row = []
            for _, cond in fcols:
                msk = cond & valid_step
                if msk.sum() < 10:
                    row.append(np.nan)
                else:
                    a_ = p[msk].ravel().astype(np.float64)
                    b_ = tch[msk].ravel().astype(np.float64)
                    row.append(float(np.corrcoef(a_, b_)[0, 1]))
            print(f'{k:<18s}' + ''.join(f'{v:11.4f}' for v in row), flush=True)

    pairs = []
    if 'STW6T_s96' in fams and 'STW5T_s96' in fams:
        pairs.append(('WL6_T', fams['STW6T_s96'], 'WL5_T', fams['STW5T_s96']))
    if 'STW6TR0_s96' in fams and 'STW5T_s96' in fams:
        pairs.append(('WL6_TR0', fams['STW6TR0_s96'], 'WL5_T', fams['STW5T_s96']))
    if 'STW6T_s96' in fams and 'STQU_3s' in fams:
        pairs.append(('WL6_T', fams['STW6T_s96'], 'STQU_3s', fams['STQU_3s']))
    if 'STW6TR0_s96' in fams and 'STQU_3s' in fams:
        pairs.append(('WL6_TR0', fams['STW6TR0_s96'], 'STQU_3s', fams['STQU_3s']))

    if pairs:
        print('\n==================== CROSS-VALIDATED V2_EVEN <-> V2_ODD BLEND CHECK ====================', flush=True)
        ev = np.arange(len(v2)) % 2 == 0
        od = ~ev
        for n1, p1, n2, p2 in pairs:
            print(f'--- Pair: {n1} vs {n2} ---')
            for r_ in range(4):
                best_e, best_o = (0.5, -1.0), (0.5, -1.0)
                for w_ in np.linspace(0.0, 1.0, 21):
                    pb = w_ * p1 + (1.0 - w_) * p2
                    se = ev & (Rv == r_)
                    so = od & (Rv == r_)
                    ve = score(yv[se], np.ascontiguousarray(pb[se]), mq[se])[0]
                    vo = score(yv[so], np.ascontiguousarray(pb[so]), mq[so])[0]
                    if ve > best_e[1]:
                        best_e = (w_, ve)
                    if vo > best_o[1]:
                        best_o = (w_, vo)
                w_cv_o, w_cv_e = best_e[0], best_o[0]
                p_cv = np.empty_like(p1)
                p_cv[ev] = w_cv_e * p1[ev] + (1.0 - w_cv_e) * p2[ev]
                p_cv[od] = w_cv_o * p1[od] + (1.0 - w_cv_o) * p2[od]
                sr = Rv == r_
                s1 = score(yv[sr], np.ascontiguousarray(p1[sr]), mq[sr])[0]
                s2 = score(yv[sr], np.ascontiguousarray(p2[sr]), mq[sr])[0]
                scv = score(yv[sr], np.ascontiguousarray(p_cv[sr]), mq[sr])[0]
                print(f'  r{r_} QuietW: {n1}={s1:.4f} | {n2}={s2:.4f} | CV-blend={scv:.4f} (w1={w_cv_o:.2f}/{w_cv_e:.2f})', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['oop', 'v2'], required=True)
    ap.add_argument('--bs', type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()
    if args.mode == 'oop':
        run_oop(bs=args.bs)
    else:
        run_v2(bs=args.bs)
    print(f'\nDONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
