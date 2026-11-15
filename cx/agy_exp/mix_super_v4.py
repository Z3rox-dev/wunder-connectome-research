"""Multi-target Grand Super-Teacher mixer & unseen-V2 evaluator for WorldLOB4Net + WorldLOB3Net + WorldLOB2Net + MinGRU Net.
Computes exact 2-view Bid/Ask mirror ensemble predictions ONCE per batch and supports both:
  - Per-regime RMS-matched Super-Teachers (SUPA/SUPB style)
  - Direct raw ensemble prediction export (--dump_raw) for CT2 quote-age cell-conditional assembly!
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, WARM, Net, load, splits, score, FASTSCAN
from agy_exp.models import WorldLOBNet
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.models_v4 import WorldLOB4Net

FASTSCAN[0] = True
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)


def find_ckpt(n):
    for d in ('/dev/shm/agy_w4', '/dev/shm/agy_r2', '/workspace/cx/agy_exp/runs', 'runs'):
        p = os.path.join(d, f'{n}.pt')
        if os.path.exists(p):
            return p
    if os.path.exists(n):
        return n
    raise FileNotFoundError(n)


def load_member(n, dev='cuda'):
    p = find_ckpt(n)
    ck = torch.load(p, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.pop('arch', 'net')
    if arch == 'wlob4':
        m = WorldLOB4Net(ck['dscale'], **cfg).to(dev)
    elif arch == 'wlob3':
        m = WorldLOB3Net(ck['dscale'], **cfg).to(dev)
    elif arch == 'wlob2':
        m = WorldLOB2Net(ck['dscale'], **cfg).to(dev)
    elif arch == 'wlob':
        m = WorldLOBNet(ck['dscale'], **cfg).to(dev)
    else:
        qtd_ = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
        m = Net(ck['dscale'], **{**cfg, 'qtd': qtd_}).to(dev)
    m.load_state_dict(ck['sd'])
    m.eval()
    return arch, m


def far_file(tag, farsuf):
    for f in (
        f'/dev/shm/cl_r/{tag}_tch{farsuf}.npy',
        f'/dev/shm/agy_w4/{tag}_tch{farsuf}.npy',
        f'/dev/shm/agy_r2/{tag}_tch{farsuf}.npy',
        f'/dev/shm/{tag}_tch{farsuf}.npy',
        D + f'{tag}_tch{farsuf}.npy',
    ):
        if os.path.exists(f):
            return np.load(f, mmap_mode='r')
    raise FileNotFoundError(f'{tag}_tch{farsuf}.npy')


@torch.no_grad()
def forward_one(arch, m, xv, r_t, chunk=2500):
    st = None
    ps = []
    if arch in ('wlob4', 'wlob3', 'wlob2', 'wlob'):
        m.tick_r = r_t
        for t in range(0, L, chunk):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o, st = m(xv[:, t:t + chunk], st)
            ps.append(o[..., :2].float())
    else:
        if getattr(m.feat, 'qtd', 0):
            m.feat.um.reg_r = r_t
        if getattr(m, 'tick', 0):
            m.tick_r = r_t
        for t in range(0, L, 5000):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o, st = Net.forward(m, xv[:, t:t + 5000], st)
            ps.append(o[..., :2].float())
    return torch.cat(ps, 1)


@torch.no_grad()
def predict_ensemble(XX, members, reg_arr, idx, mir_mod=None, mir_regs=None, dev='cuda', return_1v=False, mweights=None):
    x = torch.from_numpy(np.asarray(XX[idx])).to(dev).float()
    r_np = reg_arr[idx]
    r_t = torch.from_numpy(r_np).to(dev)
    ws = [1.0 / len(members)] * len(members) if mweights is None else mweights
    pn = torch.zeros(len(idx), L, 2, device=dev, dtype=torch.float32)
    for (arch, m), w_ in zip(members, ws):
        pn = pn + w_ * forward_one(arch, m, x, r_t)
    p1v = pn.clone() if return_1v else None

    if mir_mod is not None and mir_regs:
        msel = np.isin(r_np, list(mir_regs))
        if msel.any():
            sub = torch.from_numpy(np.flatnonzero(msel)).to(dev)
            xm = mir_mod(x[sub], r_t[sub]).half().float()
            pm = torch.zeros(len(sub), L, 2, device=dev, dtype=torch.float32)
            for (arch, m), w_ in zip(members, ws):
                pm = pm + w_ * forward_one(arch, m, xm, r_t[sub]).flip(-1)
            pn[sub] = 0.5 * (pn[sub] + pm)
    return (pn, p1v) if return_1v else pn


def parse_alpha(spec):
    vals = [float(v) for v in spec.split(',')]
    arr = np.full(4, vals[0], np.float32) if len(vals) == 1 else np.asarray(vals, np.float32)
    assert arr.shape == (4,), f'Bad alpha spec: {spec}'
    return arr


def parse_weights(wspec, n):
    if not wspec:
        return None
    ws = [float(v) for v in wspec.split(',') if v]
    assert len(ws) == n, f'Expected {n} weights, got {len(ws)}'
    s = sum(ws)
    return [v / s for v in ws]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outs', default='')
    ap.add_argument('--fars', default='')
    ap.add_argument('--alphas', default='')
    ap.add_argument('--members', required=True)
    ap.add_argument('--weights', default='')
    ap.add_argument('--mode', choices=['v2_eval', 'valid', 'all', 'xfit', 'raw_xfit', 'raw_all'], default='valid')
    ap.add_argument('--outdir', default='/dev/shm/agy_w4')
    ap.add_argument('--raw_name', default='w4', help='Output stem for raw_xfit / raw_all modes')
    ap.add_argument('--mirtch', type=int, default=1)
    ap.add_argument('--mirreg', default='1,2,3')
    ap.add_argument('--bs', type=int, default=24)
    a = ap.parse_args()

    mir_mod = None
    mir_regs = set()
    if a.mirtch:
        from mirror import MirrorT
        mir_mod = MirrorT().cuda()
        mir_regs = set(int(v) for v in a.mirreg.split(',') if v)
        print(f'Two-view mirror teacher active on regimes {sorted(mir_regs)}', flush=True)

    VX, VY = load('valid')
    sp = splits()
    vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    os.makedirs(a.outdir, exist_ok=True)

    if a.mode == 'raw_xfit':
        g_mv, g_mw = a.members.split(':')
        MV = [load_member(n) for n in g_mv.split(',') if n]
        MW = [load_member(n) for n in g_mw.split(',') if n]
        w_mv = parse_weights(a.weights.split(':')[0], len(MV)) if a.weights else None
        w_mw = parse_weights(a.weights.split(':')[1], len(MW)) if a.weights else None
        nv = np.zeros((len(VX), L, 2), np.float16)
        isv2 = np.zeros(len(VX), bool)
        isv2[sp['v2']] = True
        for part, mods, mw_part in ((np.flatnonzero(isv2), MV, w_mv), (np.flatnonzero(~isv2), MW, w_mw)):
            for i in range(0, len(part), a.bs):
                idx = part[i:i + a.bs]
                nv[idx] = predict_ensemble(VX, mods, vreg, idx, mir_mod, mir_regs, mweights=mw_part).cpu().numpy().astype(np.float16)
        out_v = os.path.join(a.outdir, f'valid_{a.raw_name}xf.npy')
        np.save(out_v, nv)
        VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
        VM[:, :WARM] = 0.0
        yv = np.asarray(VY[:], np.float32)
        nv32 = nv.astype(np.float32)
        print(
            f'RAW_XFIT {out_v} | ALL {score(yv, nv32, VM)[0]:.4f} | '
            + ' '.join(f'r{k} {score(yv[vreg == k], nv32[vreg == k], VM[vreg == k])[0]:.4f}' for k in range(4)),
            flush=True,
        )
        return

    if a.mode == 'raw_all':
        MS = [load_member(n) for n in a.members.split(',') if n]
        MW_w = parse_weights(a.weights, len(MS))
        nv = np.zeros((len(VX), L, 2), np.float16)
        for i in range(0, len(VX), a.bs):
            idx = np.arange(i, min(i + a.bs, len(VX)))
            nv[idx] = predict_ensemble(VX, MS, vreg, idx, mir_mod, mir_regs, mweights=MW_w).cpu().numpy().astype(np.float16)
        out_v = os.path.join(a.outdir, f'valid_{a.raw_name}.npy')
        np.save(out_v, nv)
        X, _ = load('train')
        treg = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UNITS[None]), 1)
        out_t = os.path.join(a.outdir, f'train_{a.raw_name}.npy')
        om = np.lib.format.open_memmap(out_t + '.tmp.npy', mode='w+', dtype=np.float16, shape=(len(X), L, 2))
        for i in range(0, len(X), a.bs):
            idx = np.arange(i, min(i + a.bs, len(X)))
            om[idx] = predict_ensemble(X, MS, treg, idx, mir_mod, mir_regs, mweights=MW_w).cpu().numpy().astype(np.float16)
            if i % (a.bs * 50) == 0:
                print(f'raw_all train {i}/{len(X)}', flush=True)
        om.flush()
        del om
        os.rename(out_t + '.tmp.npy', out_t)
        print(f'RAW_ALL_DONE {out_v} {out_t}', flush=True)
        return

    outs = [s.strip() for s in a.outs.split(',') if s.strip()]
    fars = [s.strip() for s in a.fars.split(',') if s.strip()]
    alpha_list = [parse_alpha(s.strip()) for s in a.alphas.split(';') if s.strip()]
    assert len(outs) == len(fars) == len(alpha_list), (outs, fars, alpha_list)

    nv = np.zeros((len(VX), L, 2), np.float32)
    MS, MW_w = None, None
    if a.mode == 'xfit':
        g_mv, g_mw = a.members.split(':')
        MV = [load_member(n) for n in g_mv.split(',') if n]
        MW = [load_member(n) for n in g_mw.split(',') if n]
        w_mv = parse_weights(a.weights.split(':')[0], len(MV)) if a.weights else None
        w_mw = parse_weights(a.weights.split(':')[1], len(MW)) if a.weights else None
        isv2 = np.zeros(len(VX), bool)
        isv2[sp['v2']] = True
        for part, mods, mw_part in ((np.flatnonzero(isv2), MV, w_mv), (np.flatnonzero(~isv2), MW, w_mw)):
            for i in range(0, len(part), a.bs):
                idx = part[i:i + a.bs]
                nv[idx] = predict_ensemble(VX, mods, vreg, idx, mir_mod, mir_regs, mweights=mw_part).cpu().numpy()
    else:
        MS = [load_member(n) for n in a.members.split(',') if n]
        MW_w = parse_weights(a.weights, len(MS))
        for i in range(0, len(VX), a.bs):
            idx = np.arange(i, min(i + a.bs, len(VX)))
            nv[idx] = predict_ensemble(VX, MS, vreg, idx, mir_mod, mir_regs, mweights=MW_w).cpu().numpy()

    VM = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:])
    VM[:, :WARM] = False
    rms = lambda v, k: np.sqrt((v[vreg == k][VM[vreg == k]] ** 2).mean())

    target_stats = []
    for out_name, far_suf, alpha_r in zip(outs, fars, alpha_list):
        FARV = far_file('valid', far_suf)
        fa = np.asarray(FARV[:]).astype(np.float32)
        an = np.array([rms(fa, k) / rms(nv, k) for k in range(4)], np.float32)
        al_v = alpha_r[vreg][:, None, None]
        mv = (1.0 - al_v) * fa + al_v * an[vreg][:, None, None] * nv
        ratio = np.array([rms(mv, k) / rms(fa, k) for k in range(4)], np.float32)
        mv /= ratio[vreg][:, None, None]
        vp = os.path.join(a.outdir, f'valid_tch{out_name}.npy')
        np.save(vp, mv.astype(np.float16))
        print(f'[{out_name}] saved {vp} | amp:', an.round(4), '| ratio:', ratio.round(4), flush=True)
        target_stats.append((out_name, far_suf, alpha_r, an, ratio))

    if a.mode == 'all':
        X, _ = load('train')
        treg = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UNITS[None]), 1)
        train_specs = []
        for out_name, far_suf, alpha_r, an, ratio in target_stats:
            FART = far_file('train', far_suf)
            tp = os.path.join(a.outdir, f'train_tch{out_name}.npy')
            om = np.lib.format.open_memmap(tp, mode='w+', dtype=np.float16, shape=(len(X), L, 2))
            train_specs.append((
                out_name, FART, om,
                torch.tensor(alpha_r, device='cuda'),
                torch.tensor(an, device='cuda'),
                torch.tensor(ratio, device='cuda'),
            ))
        for i in range(0, len(X), a.bs):
            idx = np.arange(i, min(i + a.bs, len(X)))
            r_t = torch.from_numpy(treg[idx]).cuda()
            nv_t = predict_ensemble(X, MS, treg, idx, mir_mod, mir_regs, mweights=MW_w)
            for out_name, FART, om, alt, ant, rt in train_specs:
                fa_t = torch.from_numpy(np.asarray(FART[idx]).astype(np.float32)).cuda()
                al_b = alt[r_t][:, None, None]
                t_out = ((1.0 - al_b) * fa_t + al_b * ant[r_t][:, None, None] * nv_t) / rt[r_t][:, None, None]
                om[idx] = t_out.cpu().numpy().astype(np.float16)
            if i % (a.bs * 50) == 0:
                print(f'train {i}/{len(X)}', flush=True)
        for _, _, om, _, _, _ in train_specs:
            om.flush()

    print('MIX_SUPER_V4_DONE', flush=True)


if __name__ == '__main__':
    main()
