"""Multi-family WorldLOB2 teacher mixer & V2 evaluator with regime-selective two-view Bid/Ask equivariance.
Matches mix_qtd.py's exact per-regime RMS amplitude normalization to FAR while supporting:
  - WorldLOB2Net (arch='wlob2') + WorldLOBNet + standard Net members
  - Two-view Bid/Ask mirror equivariance on selected regimes (--mirtch 1 --mirreg 1,2,3; r0 stays single-view!)
  - Scalar or per-regime mixing weights (--alpha 0.5 or --alpha 0.35,0.50,0.50,0.50)
  - Modes: v2_eval (fast unseen V2 table), valid, all (valid + train memmap), xfit (MV:MW cross-fitted valid)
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

FASTSCAN[0] = True
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)


def find_ckpt(n):
    for d in ('/workspace/cx/agy_exp/runs', '/dev/shm/agy_r2', 'runs'):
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
    if arch == 'wlob2':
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
    for f in (f'/dev/shm/{tag}_tch{farsuf}.npy', f'/dev/shm/agy_r2/{tag}_tch{farsuf}.npy', D + f'{tag}_tch{farsuf}.npy'):
        if os.path.exists(f):
            return np.load(f, mmap_mode='r')
    raise FileNotFoundError(f'{tag}_tch{farsuf}.npy')


@torch.no_grad()
def forward_one(arch, m, xv, r_t, chunk=2500):
    st = None
    ps = []
    if arch in ('wlob2', 'wlob'):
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


def print_v2_report(fa_v2, nv_v2, mv_v2, nv_1v=None, extra_mixes=None):
    VX, VY = load('valid')
    sp = splits()
    I2 = sp['v2']
    VM2 = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I2]
    yv = np.asarray(VY[I2])
    rv = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[I2][:, None] - UNITS[None]), 1)
    C = np.load(D + 'lt_cluster_valid.npy')[I2]
    Q = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
    TN = np.load(Q + 'tonext.npy')[I2] if os.path.exists(Q + 'tonext.npy') else None

    seqc = [('V2', rv >= 0)] + [(f'r{k}', rv == k) for k in range(4)] + [
        ('r3noc1', (rv == 3) & (C != 1)), ('c0', (rv == 3) & (C == 0)),
        ('c1', (rv == 3) & (C == 1)), ('c2', (rv == 3) & (C == 2))
    ]
    rowc = [('r3<20', 3, lambda t: t < 20), ('r3>=20', 3, lambda t: t >= 20),
            ('sm<5', -1, lambda t: t < 5), ('sm>=20', -1, lambda t: t >= 20)] if TN is not None else []
    names = [n for n, _ in seqc] + [n for n, _, _ in rowc]

    def _sc(v):
        out = [score(yv[s], v[s], VM2[s])[0] for _, s in seqc]
        for _, g_, fn in rowc:
            s = (rv == 3) if g_ == 3 else (rv < 3)
            out.append(score(yv[s], v[s], VM2[s] & fn(TN[s]))[0])
        return np.array(out)

    s_fa, s_nv, s_mv = _sc(fa_v2), _sc(nv_v2), _sc(mv_v2)
    print('UNSEEN_V2               ' + ' '.join(f'{n:>8s}' for n in names))
    print(f'{"FAR":<24s}' + ' '.join(f'{x:8.4f}' for x in s_fa))
    if nv_1v is not None:
        s_1v = _sc(nv_1v)
        print(f'{"NEW (1-view)":<24s}' + ' '.join(f'{x:8.4f}' for x in s_1v))
        print(f'{"2-view - 1-view":<24s}' + ' '.join(f'{x:+8.4f}' for x in (s_nv - s_1v)))
    print(f'{"NEW (WLOB2)":<24s}' + ' '.join(f'{x:8.4f}' for x in s_nv))
    print(f'{"NEW - FAR":<24s}' + ' '.join(f'{x:+8.4f}' for x in (s_nv - s_fa)))
    print(f'{"MIX":<24s}' + ' '.join(f'{x:8.4f}' for x in s_mv))
    print(f'{"MIX - FAR":<24s}' + ' '.join(f'{x:+8.4f}' for x in (s_mv - s_fa)), flush=True)
    if extra_mixes:
        for lbl, mv_x in extra_mixes:
            sx = _sc(mv_x)
            print(f'{lbl:<24s}' + ' '.join(f'{x:8.4f}' for x in sx))
            print(f'{"   - FAR":<24s}' + ' '.join(f'{x:+8.4f}' for x in (sx - s_fa)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--far', required=True)
    ap.add_argument('--members', required=True)
    ap.add_argument('--weights', default='', help='Optional comma-separated member weights')
    ap.add_argument('--alpha', default='0.5', help='Scalar or 4 comma-separated floats per regime r0,r1,r2,r3')
    ap.add_argument('--alpha_grid', default='', help='Semicolon-separated alpha specs for v2_eval sweep')
    ap.add_argument('--mode', choices=['v2_eval', 'valid', 'all', 'xfit'], default='valid')
    ap.add_argument('--outdir', default='/dev/shm')
    ap.add_argument('--mirtch', type=int, default=1)
    ap.add_argument('--mirreg', default='1,2,3')
    ap.add_argument('--bs', type=int, default=24)
    a = ap.parse_args()

    def parse_alpha(spec):
        vals = [float(v) for v in spec.split(',')]
        arr = np.full(4, vals[0], np.float32) if len(vals) == 1 else np.asarray(vals, np.float32)
        assert arr.shape == (4,)
        return arr

    alpha_r = parse_alpha(a.alpha)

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
    FARV = far_file('valid', a.far)

    def parse_weights(wspec, n):
        if not wspec:
            return None
        ws = [float(v) for v in wspec.split(',') if v]
        assert len(ws) == n, f'Expected {n} weights, got {len(ws)}'
        s = sum(ws)
        return [v / s for v in ws]

    if a.mode == 'v2_eval':
        MS = [load_member(n) for n in a.members.split(',') if n]
        MW_w = parse_weights(a.weights, len(MS))
        I2 = sp['v2']
        nv2 = np.zeros((len(I2), L, 2), np.float32)
        nv2_1v = np.zeros((len(I2), L, 2), np.float32) if a.mirtch else None
        for i in range(0, len(I2), a.bs):
            idx = I2[i:i + a.bs]
            if a.mirtch:
                p2, p1 = predict_ensemble(VX, MS, vreg, idx, mir_mod, mir_regs, return_1v=True, mweights=MW_w)
                nv2[i:i + a.bs] = p2.cpu().numpy()
                nv2_1v[i:i + a.bs] = p1.cpu().numpy()
            else:
                nv2[i:i + a.bs] = predict_ensemble(VX, MS, vreg, idx, mir_mod, mir_regs, mweights=MW_w).cpu().numpy()
        VM2 = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I2]
        VM2[:, :WARM] = False
        fa2 = np.asarray(FARV[I2]).astype(np.float32)
        rv2 = vreg[I2]
        rms2 = lambda v, k: np.sqrt((v[rv2 == k][VM2[rv2 == k]] ** 2).mean())
        an = np.array([rms2(fa2, k) / rms2(nv2, k) for k in range(4)], np.float32)

        def _make_mix(al_vec):
            al = al_vec[rv2][:, None, None]
            mv_ = (1.0 - al) * fa2 + al * an[rv2][:, None, None] * nv2
            rat_ = np.array([rms2(mv_, k) / rms2(fa2, k) for k in range(4)], np.float32)
            mv_ /= rat_[rv2][:, None, None]
            return mv_, rat_

        mv2, ratio = _make_mix(alpha_r)
        extra = []
        if a.alpha_grid:
            for spec in [s.strip() for s in a.alpha_grid.split(';') if s.strip()]:
                mv_g, _ = _make_mix(parse_alpha(spec))
                extra.append((f'MIX[{spec}]', mv_g))
        print('V2 amplitude FAR/NEW:', an.round(4), '| rms ratio mix/FAR:', ratio.round(4), flush=True)
        print_v2_report(fa2, nv2, mv2, nv_1v=nv2_1v, extra_mixes=extra)
        return

    nv = np.zeros((len(VX), L, 2), np.float32)
    if a.mode == 'xfit':
        g_mv, g_mw = a.members.split(':')
        MV = [load_member(n) for n in g_mv.split(',') if n]
        MW = [load_member(n) for n in g_mw.split(',') if n]
        if a.weights:
            s_mv, s_mw = a.weights.split(':')
            w_mv = parse_weights(s_mv, len(MV))
            w_mw = parse_weights(s_mw, len(MW))
        else:
            w_mv, w_mw = None, None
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
    fa = np.asarray(FARV[:]).astype(np.float32)
    rms = lambda v, k: np.sqrt((v[vreg == k][VM[vreg == k]] ** 2).mean())
    an = np.array([rms(fa, k) / rms(nv, k) for k in range(4)], np.float32)
    al_v = alpha_r[vreg][:, None, None]
    mv = (1.0 - al_v) * fa + al_v * an[vreg][:, None, None] * nv
    ratio = np.array([rms(mv, k) / rms(fa, k) for k in range(4)], np.float32)
    mv /= ratio[vreg][:, None, None]
    print('amplitude FAR/NEW per regime:', an.round(4), '| rms ratio mix/FAR:', ratio.round(4), flush=True)

    os.makedirs(a.outdir, exist_ok=True)
    vp = os.path.join(a.outdir, f'valid_tch{a.out}.npy')
    np.save(vp, mv.astype(np.float16))
    print_v2_report(fa[sp['v2']], nv[sp['v2']], mv[sp['v2']])

    if a.mode == 'all':
        X, _ = load('train')
        FART = far_file('train', a.far)
        treg = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UNITS[None]), 1)
        ant = torch.tensor(an, device='cuda')
        rt = torch.tensor(ratio, device='cuda')
        alt = torch.tensor(alpha_r, device='cuda')
        tp = os.path.join(a.outdir, f'train_tch{a.out}.npy')
        o = np.lib.format.open_memmap(tp, mode='w+', dtype=np.float16, shape=(len(X), L, 2))
        for i in range(0, len(X), a.bs):
            idx = np.arange(i, min(i + a.bs, len(X)))
            r_t = torch.from_numpy(treg[idx]).cuda()
            fa_t = torch.from_numpy(np.asarray(FART[idx]).astype(np.float32)).cuda()
            nv_t = predict_ensemble(X, MS, treg, idx, mir_mod, mir_regs, mweights=MW_w)
            al_b = alt[r_t][:, None, None]
            t_out = ((1.0 - al_b) * fa_t + al_b * ant[r_t][:, None, None] * nv_t) / rt[r_t][:, None, None]
            o[idx] = t_out.cpu().numpy().astype(np.float16)
            if i % (a.bs * 50) == 0:
                print(f'train {i}/{len(X)}', flush=True)
        o.flush()
    print('MIX_WLOB2_DONE', flush=True)


if __name__ == '__main__':
    main()
