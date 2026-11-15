"""Complete out-of-period (train -> valid, all 1,873 sequences) judge for Wave-1 WorldLOB v3 tournament:
Compares QD_ens, WLOB2ST_ens, WLOB3ST (4ep/6ep/8ep, 1v & 2v mirror), WLOB3HZST (4ep/6ep/8ep, 1v & 2v mirror),
AMP vs FP32 parity, tonext buckets (<5, 5..19, >=20), and regime-wise ensembles/mixes.
"""
import os, sys, numpy as np, torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, WARM, CLIP, load, score, FASTSCAN
from mirror import MirrorT
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3

FASTSCAN[0] = True
dev = 'cuda'

Q = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
VX, VY = load('valid')
VM = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:], copy=True)
VM[:, :WARM] = False
yv = np.asarray(VY[:]).astype(np.float32)
yv_c = np.clip(yv, -CLIP, CLIP)
wv = np.abs(yv_c) * VM[..., None]

U = np.load(D + 'valid_unit.npy')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
rv = np.argmin(np.abs(U[:, None] - UNITS[None]), 1)
C_ = np.load(D + 'lt_cluster_valid.npy')
TN = np.load(Q + 'tonext.npy')

cells = [
    ('ALL', rv >= 0),
    ('r0', rv == 0), ('r1', rv == 1), ('r2', rv == 2), ('r3', rv == 3),
    ('r3noc1', (rv == 3) & (C_ != 1)),
    ('c0', (rv == 3) & (C_ == 0)), ('c1', (rv == 3) & (C_ == 1)), ('c2', (rv == 3) & (C_ == 2)),
]


def load_v3(path):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    cfg = dict(ck['cfg'])
    cfg.pop('arch', None)
    m = WorldLOB3Net(ck['dscale'], **cfg).to(dev)
    m.load_state_dict(ck['sd'])
    m.eval()
    return m, ck


def fmt_row(name, p, ref=None):
    vals = [score(yv[s], p[s], VM[s])[0] for _, s in cells]
    d_str = f' ({vals[0] - ref:+.4f})' if ref is not None else '         '
    return f'{name:<22s} ALL:{vals[0]:.4f}{d_str} | ' + ' '.join(f'{c}:{v:.4f}' for (c, _), v in zip(cells[1:], vals[1:]))


def main():
    p_qd = sum(np.load(Q + f'q_QD_s{s}.npz')['v'].astype(np.float32) for s in (300, 400, 500)) / 3.0
    ref_all = score(yv, p_qd, VM)[0]
    print('=== BASELINES (OUT-OF-PERIOD: TRAIN -> ALL 1873 VALID SEQS) ===', flush=True)
    print(fmt_row('QD_ens (3s)', p_qd), flush=True)

    wl2_path = '/tmp/agy_wl2st_ens.npy'
    p_wl2 = np.load(wl2_path).astype(np.float32) if os.path.exists(wl2_path) else None
    if p_wl2 is not None:
        print(fmt_row('WLOB2ST_ens (12ep)', p_wl2, ref_all), flush=True)
        print(fmt_row('0.5*QD + 0.5*WLOB2ST', 0.5 * p_qd + 0.5 * p_wl2, ref_all), flush=True)

    mir = MirrorT().to(dev)
    preds = {}

    for fam in ('WLOB3ST', 'WLOB3HZST'):
        print(f'\n=== {fam} MILESTONES & SEEDS ===', flush=True)
        for s in (300, 400, 500):
            p_fin = f'/workspace/cx/agy_exp/runs/{fam}_s{s}.pt'
            if os.path.exists(p_fin):
                _, ck = load_v3(p_fin)
                print(f'  {fam}_s{s} hist (v1, v2, b):', [(round(h['v1'], 4), round(h['v2'], 4), h['b']) for h in ck.get('hist', [])], flush=True)

        for tag, suf in [('4ep', '_ev2'), ('6ep', '_ev3'), ('8ep', '')]:
            ps_1v = []
            for s in (300, 400, 500):
                pt = f'/workspace/cx/agy_exp/runs/{fam}_s{s}{suf}.pt'
                if not os.path.exists(pt):
                    continue
                m, _ = load_v3(pt)
                p1 = predict_wlob3(m, VX, np.arange(1873), bs=24, dev=dev, chunk=2500, amp=True)
                ps_1v.append(p1)
                if tag == '8ep' and s == 300:
                    # Exact AMP bf16 vs pure FP32 parity check on unseen valid!
                    pfp = predict_wlob3(m, VX, np.arange(256), bs=32, dev=dev, chunk=2500, amp=False)
                    corr_fp = np.corrcoef(p1[:256, WARM:].flatten(), pfp[:, WARM:].flatten())[0, 1]
                    print(f'  [{fam}_s300 AMP vs FP32 parity on 256 seqs]: corr = {corr_fp:.7f}, max_diff = {np.abs(p1[:256, WARM:] - pfp[:, WARM:]).max():.4e}', flush=True)
            if len(ps_1v) == 3:
                ens_1v = sum(ps_1v) / 3.0
                preds[f'{fam}_{tag}_1v'] = ens_1v
                print(fmt_row(f'{fam}_{tag}_1v', ens_1v, ref_all), flush=True)

        # Evaluate 2-view mirror equivariance (mirreg=1,2,3) on best milestone (6ep and 8ep)
        for tag, suf in [('6ep', '_ev3'), ('8ep', '')]:
            if f'{fam}_{tag}_1v' not in preds:
                continue
            ps_2v = []
            for s in (300, 400, 500):
                m, _ = load_v3(f'/workspace/cx/agy_exp/runs/{fam}_s{s}{suf}.pt')
                ps_2v.append(predict_wlob3(m, VX, np.arange(1873), bs=24, dev=dev, chunk=2500, amp=True, mir=mir, mirreg=(1, 2, 3)))
            ens_2v = sum(ps_2v) / 3.0
            preds[f'{fam}_{tag}_2v'] = ens_2v
            print(fmt_row(f'{fam}_{tag}_2v', ens_2v, ref_all), flush=True)

    # Pick best 2v milestone per family
    b_st = max([k for k in preds if k.startswith('WLOB3ST_') and k.endswith('_2v')], key=lambda k: score(yv, preds[k], VM)[0], default=None)
    b_hz = max([k for k in preds if k.startswith('WLOB3HZST_') and k.endswith('_2v')], key=lambda k: score(yv, preds[k], VM)[0], default=None)

    print('\n=== ENSEMBLES & CROSS-FAMILY MIXES ===', flush=True)
    if b_st and b_hz:
        p_v3 = 0.5 * preds[b_st] + 0.5 * preds[b_hz]
        preds['WLOB3_ALL6_2v'] = p_v3
        print(fmt_row('WLOB3 (ST+HZ 6s 2v)', p_v3, ref_all), flush=True)
        for wq in (0.25, 0.35, 0.50):
            pm = wq * p_qd + (1.0 - wq) * p_v3
            print(fmt_row(f'{wq:.2f}*QD + {1-wq:.2f}*WLOB3', pm, ref_all), flush=True)
        if p_wl2 is not None:
            pm3 = 0.35 * p_qd + 0.15 * p_wl2 + 0.50 * p_v3
            print(fmt_row('0.35QD+0.15WL2+0.50WL3', pm3, ref_all), flush=True)

        print('\n=== TONEXT BUCKETS (WLOB3_ALL6_2v vs QD) ===', flush=True)
        pm = 0.35 * p_qd + 0.65 * p_v3
        for r in range(4):
            s = (rv == r)
            parts = []
            for bn, fn in [('<5', lambda t: t < 5), ('5..19', lambda t: (t >= 5) & (t < 20)), ('>=20', lambda t: t >= 20)]:
                msk = VM[s] & fn(TN[s])
                sq = score(yv[s], p_qd[s], msk)[0]
                sw = score(yv[s], p_v3[s], msk)[0]
                sm = score(yv[s], pm[s], msk)[0]
                wsh = (wv[s][fn(TN[s])].sum() / wv[s].sum()) * 100
                parts.append(f'{bn}({wsh:4.1f}%):QD={sq:.4f} V3={sw:.4f}({sw-sq:+.4f}) MIX={sm:.4f}({sm-sq:+.4f})')
            print(f'  r{r}: ' + ' | '.join(parts), flush=True)

        print('\n=== CLIP=6.0 CROSS-REGIME AMPLITUDE CALIBRATION ===', flush=True)
        for nm, p in [('QD_ens', p_qd), ('WLOB3_ALL6_2v', p_v3), ('0.35QD+0.65WLOB3', pm)]:
            pc = np.clip(p, -CLIP, CLIP)
            opts = []
            rs = []
            for r in range(4):
                mr = (rv == r)
                sy = np.sqrt((wv[mr] * yv_c[mr] ** 2).sum() / wv[mr].sum())
                sp_ = np.sqrt((wv[mr] * pc[mr] ** 2).sum() / wv[mr].sum())
                rho = score(yv[mr], p[mr], VM[mr])[0]
                so = rho * sy / sp_
                opts.append(so)
                rs.append(f'r{r}:RMS={sp_:.3f}/opt={rho*sy:.3f}(s*={so:.3f})')
            pr = p.copy()
            for r in range(4):
                pr[rv == r] *= opts[r]
            s_raw = score(yv, p, VM)[0]
            s_opt = score(yv, pr, VM)[0]
            print(f'{nm:<20s} raw={s_raw:.5f} opt_scale={s_opt:.5f} ({s_opt - s_raw:+.5f}) | ' + ' '.join(rs), flush=True)

        # Save cached V3 out-of-period ensemble predictions (fp16) for instant downstream analysis
        np.save('/tmp/agy_wlob3_all6_2v.npy', p_v3.astype(np.float16))


if __name__ == '__main__':
    main()
