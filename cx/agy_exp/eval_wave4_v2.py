"""100% Leak-Free Unseen V2 Student Judge & Cross-Validated Blend Optimizer for Wave 4.
Evaluates strictly on sp['v2'] (937 sequences completely unseen by train, V1, TQU, STQU, STW2C, STW4M, STW4MM):
  1. Forensic post-training check (bias-tau + 5,000-row freeze) on Wave-4 production & honest checkpoints.
  2. Paired seed-96 student comparison (same TQU teacher, train + V1x3, 1-view causal C-inference path):
       STQU_s96 vs STW2C_s96 vs STW4M_s96 (RGLRUv4-g80) vs STW4MM_s96 (MinGRU-v4)
     across Standard Unweighted, Fine-Grained Quote-Age Cells (<100, 100..300, 300..1000, >=1000),
     and Site-Proxy Quiet-Weighted Judge (1x/3x/5x) + 500x Sequence Bootstrap paired t-stats.
  3. Cross-validated (V2_even <-> V2_odd) regime & quote-age blend optimization (--mix_a/b and --qmix_a/b).
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import load, splits, score, Net, predict, D, WARM, FASTSCAN
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4
from agy_exp.eval_wlob4_gate import compute_quote_age_gpu, inspect_freeze_and_taus, sc_slice

FASTSCAN[0] = True
SEARCH_DIRS = ['/workspace/cx/agy_exp/runs', '/workspace/cx/runs', '/dev/shm/agy_w4', '/dev/shm/cl_r']


def find_ckpt(name):
    for d in SEARCH_DIRS:
        p = os.path.join(d, f'{name}.pt')
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def has_ckpt(name):
    return any(os.path.exists(os.path.join(d, f'{name}.pt')) for d in SEARCH_DIRS)


@torch.no_grad()
def pred_cks(cks, XX, idx):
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
            p = predict_wlob4(m, XX, idx, bs=32, dev='cuda', chunk=2500, amp=True, mir=None)
            del m
        elif arch == 'wlob3':
            cfg.pop('arch')
            m = WorldLOB3Net(ck['dscale'], **cfg).cuda().eval()
            m.load_state_dict(ck['sd'])
            p = predict_wlob3(m, XX, idx, bs=32, dev='cuda', chunk=2500, amp=True, mir=None)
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


def seq_moments(y, p, w):
    """Per-sequence sufficient statistics for weighted Pearson correlation so 500x bootstrap is instantaneous."""
    wy = w * y
    s_wyy = (wy * y).sum(axis=1)     # (N, 2)
    s_wy = wy.sum(axis=1)            # (N, 2)
    s_w = w.sum(axis=1)              # (N, 2)
    s_wyp = (wy * p).sum(axis=1)     # (N, 2)
    s_wp = (w * p).sum(axis=1)       # (N, 2)
    s_wpp = (w * p * p).sum(axis=1)  # (N, 2)
    return np.stack([s_wyy, s_wy, s_w, s_wyp, s_wp, s_wpp], axis=1)  # (N, 6, 2)


def score_from_mom(mom_sum):
    """Exact centered weighted Pearson mean across (t0, t1) from summed (6, 2) sufficient statistics (matches common.score to 1e-15)."""
    s_wyy, s_wy, s_w, s_wyp, s_wp, s_wpp = mom_sum
    inv_w = 1.0 / np.maximum(s_w, 1e-30)
    cov = s_wyp - s_wy * s_wp * inv_w
    vy = np.maximum(s_wyy - s_wy * s_wy * inv_w, 0.0)
    vp = np.maximum(s_wpp - s_wp * s_wp * inv_w, 0.0)
    return 0.5 * float(np.sum(cov / np.sqrt(vy * vp + 1e-30)))


def bootstrap_diff(y, p_new, p_ref, w_mask, n_boot=500, seed=42):
    yc = np.clip(y.astype(np.float64), -common.CLIP, common.CLIP)
    pn = np.clip(p_new.astype(np.float64), -common.CLIP, common.CLIP)
    pr = np.clip(p_ref.astype(np.float64), -common.CLIP, common.CLIP)
    w = np.zeros_like(yc, dtype=np.float64)
    w[:, WARM:, :] = w_mask[:, WARM:, None] * np.abs(yc[:, WARM:, :])
    m_new = seq_moments(yc, pn, w)
    m_ref = seq_moments(yc, pr, w)
    rng = np.random.RandomState(seed)
    N = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ix = rng.randint(0, N, size=N)
        diffs[b] = score_from_mom(m_new[ix].sum(0)) - score_from_mom(m_ref[ix].sum(0))
    return float(diffs.mean()), float(diffs.std())


def main():
    VX, VY = load('valid')
    VM = np.load(D + 'valid_m.npy')
    VUNIT = np.load(D + 'valid_unit.npy')
    VC = np.load(D + 'lt_cluster_valid.npy')
    UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    RV_all = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)

    for nm in ['PW4CTMF_s96', 'PW4CTF_s197', 'PW4CTMF_s197', 'PW4MCTMF_s197', 'STW4T_s96', 'STW4M_s96', 'STW4MT_s96']:
        if has_ckpt(nm):
            inspect_freeze_and_taus(nm, VX, RV_all)

    sp = splits()
    v2 = sp['v2']
    yv = np.asarray(VY[v2], dtype=np.float32)
    mv = np.asarray(VM[v2], dtype=np.float32)
    Rv = RV_all[v2]
    Cv = VC[v2]
    age_all = compute_quote_age_gpu(VX, RV_all)
    age = age_all[v2]
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    mq = mv * qw

    fams = {}
    if has_ckpt('STQU_s96'):
        fams['STQU_s96'] = pred_cks(['STQU_s96'], VX, v2)
    if all(has_ckpt(f'STQU_s{s}') for s in (96, 197, 300)):
        fams['STQU_3s'] = pred_cks(['STQU_s96', 'STQU_s197', 'STQU_s300'], VX, v2)
    if has_ckpt('STW2C_s96'):
        fams['STW2C_s96'] = pred_cks(['STW2C_s96'], VX, v2)
    if all(has_ckpt(f'STW2R_s{s}') for s in (96, 197)):
        fams['STW2R_2s'] = pred_cks(['STW2R_s96', 'STW2R_s197'], VX, v2)
    for extra in ['STQUK_s96', 'STW3T_s96', 'STW3M_s96', 'STW4T_s96', 'STW4M_s96', 'STW4MT_s96', 'STW4MM_s96']:
        if has_ckpt(extra):
            fams[extra] = pred_cks([extra], VX, v2)

    w4_rg = fams.get('STW4T_s96', fams.get('STW4M_s96'))
    w4_mg = fams.get('STW4MT_s96', fams.get('STW4MM_s96'))
    if 'STW4T_s96' in fams and 'STW4M_s96' in fams:
        fams['WL4_T+M_50'] = 0.5 * fams['STW4T_s96'] + 0.5 * fams['STW4M_s96']
    if w4_rg is not None and w4_mg is not None:
        fams['WL4_RG+MG_50'] = 0.5 * w4_rg + 0.5 * w4_mg
        fams['WL4_60RG_40MG'] = 0.6 * w4_rg + 0.4 * w4_mg
    if 'STW4M_s96' in fams and w4_mg is not None:
        fams['WL4M_60RG_40MG'] = 0.6 * fams['STW4M_s96'] + 0.4 * w4_mg
    if w4_rg is not None and 'STW2C_s96' in fams:
        fams['WL4+WL2C_50'] = 0.5 * w4_rg + 0.5 * fams['STW2C_s96']

    # Test regime-routed + quote-age gated r0 blend (exact --qmix_a path in build_wlob4_sub.py!)
    if 'STQU_3s' in fams and w4_rg is not None:
        w4_pair = fams.get('WL4_60RG_40MG', w4_rg)
        p_rt100 = w4_pair.copy()
        r0_m = (Rv == 0)
        p_rt100[r0_m] = fams['STQU_3s'][r0_m]
        fams['RT100_r0MG'] = p_rt100

        p_qmix = p_rt100.copy()
        act_r0 = (Rv == 0)[:, None] & (age < 100)
        p_qmix_r0 = np.where(act_r0[..., None], 0.35 * w4_pair + 0.65 * fams['STQU_3s'], fams['STQU_3s'])
        p_qmix[r0_m] = p_qmix_r0[r0_m]
        fams['RT100_qmixA'] = p_qmix

    base = 'STW2C_s96' if 'STW2C_s96' in fams else list(fams.keys())[0]
    cols = [
        ('ALL', Rv >= 0), ('r0', Rv == 0), ('r1', Rv == 1), ('r2', Rv == 2), ('r3', Rv == 3),
        ('r3noc1', (Rv == 3) & (Cv != 1)),
    ]
    for title, m_use in [('UNSEEN V2 (937 seqs) — STANDARD UNWEIGHTED', mv),
                         ('UNSEEN V2 (937 seqs) — QUIET-WEIGHTED (1x/3x/5x)', mq)]:
        print(f'\n==================== {title} ====================', flush=True)
        print(f'{"Student":<16s}' + ''.join(f'{c:>9s}' for c, _ in cols) + '    boot_diff +- sd (vs base)')
        vals = {}
        for k, p in fams.items():
            vals[k] = np.array([score(yv[s], np.ascontiguousarray(p[s]), m_use[s])[0] for _, s in cols])
            bd, bsd = bootstrap_diff(yv, p, fams[base], m_use) if k != base else (0.0, 0.0)
            bstr = f'   {bd:+.4f} +- {bsd:.4f}' if k != base else ''
            print(f'{k:<16s}' + ''.join(f'{v:9.4f}' for v in vals[k]) + bstr, flush=True)

    print('\n==================== UNSEEN V2 — PER-REGIME QUOTE-AGE CELLS ====================', flush=True)
    qcols = [
        ('r0<100', (Rv == 0)[:, None] & (age < 100)),
        ('r0:100-300', (Rv == 0)[:, None] & (age >= 100) & (age < 300)),
        ('r0>=300', (Rv == 0)[:, None] & (age >= 300)),
        ('r1<300', (Rv == 1)[:, None] & (age < 300)),
        ('r1>=300', (Rv == 1)[:, None] & (age >= 300)),
        ('r2<300', (Rv == 2)[:, None] & (age < 300)),
        ('r2>=300', (Rv == 2)[:, None] & (age >= 300)),
        ('r3<300', (Rv == 3)[:, None] & (age < 300)),
        ('r3:300-1k', (Rv == 3)[:, None] & (age >= 300) & (age < 1000)),
        ('r3>=1000', (Rv == 3)[:, None] & (age >= 1000)),
    ]
    print(f'{"Student":<16s}' + ''.join(f'{c:>10s}' for c, _ in qcols))
    for k, p in fams.items():
        row = [sc_slice(yv, p, mv * cond) for _, cond in qcols]
        print(f'{k:<16s}' + ''.join(f'{v:10.4f}' for v in row), flush=True)

    # Cross-validated V2_even <-> V2_odd blend check between RGLRUv4 and MinGRUv4
    if w4_rg is not None and w4_mg is not None:
        print('\n==================== CROSS-VALIDATED V2_EVEN <-> V2_ODD BLEND CHECK ====================', flush=True)
        ev = np.arange(len(v2)) % 2 == 0
        od = ~ev
        for r_ in (1, 2, 3):
            best_e, best_o = (0.5, -1.0), (0.5, -1.0)
            for w_ in np.linspace(0.0, 1.0, 21):
                pb = w_ * w4_rg + (1.0 - w_) * w4_mg
                se = ev & (Rv == r_)
                so = od & (Rv == r_)
                ve = score(yv[se], np.ascontiguousarray(pb[se]), mq[se])[0]
                vo = score(yv[so], np.ascontiguousarray(pb[so]), mq[so])[0]
                if ve > best_e[1]:
                    best_e = (w_, ve)
                if vo > best_o[1]:
                    best_o = (w_, vo)
            w_cv_o = best_e[0]
            w_cv_e = best_o[0]
            p_cv = np.empty_like(w4_rg)
            p_cv[ev] = w_cv_e * w4_rg[ev] + (1.0 - w_cv_e) * w4_mg[ev]
            p_cv[od] = w_cv_o * w4_rg[od] + (1.0 - w_cv_o) * w4_mg[od]
            sr = Rv == r_
            sc_rg = score(yv[sr], np.ascontiguousarray(w4_rg[sr]), mq[sr])[0]
            sc_mg = score(yv[sr], np.ascontiguousarray(w4_mg[sr]), mq[sr])[0]
            sc_cv = score(yv[sr], np.ascontiguousarray(p_cv[sr]), mq[sr])[0]
            print(f'  r{r_} QuietW: RGLRUv4={sc_rg:.4f} | MinGRUv4={sc_mg:.4f} | CV-blend={sc_cv:.4f} (w_rg={w_cv_o:.2f}/{w_cv_e:.2f})', flush=True)


if __name__ == '__main__':
    main()
