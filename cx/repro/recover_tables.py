"""Recover the decode lookup tables (.pt) that the cx/ training code loads from hardcoded paths, using the arrays
embedded in a submission package (weights.npz inside the zip) plus, for the pnl_* unmixing tables, the persistent
`*.um.old.*` buffers stored in any WorldLOB2..5 checkpoint (um_var=3).

usage:
  python recover_tables.py PACKAGE.zip [--ckpt WL_CKPT.pt] [--out-runs /workspace/cx/runs] [--out-agy /workspace/cx/agy_exp]
                                       [--no-qtd] [--check-only]

Writes (keys / shapes / dtypes as read by models_v2..v5, common.UnmixQ/Unmix, pack_wlob2/5, train_wlob*):
  runs/qpx_v2.pt        {q (4,100) f64, A0 (11,11) f64, A1 (11,11) f64, nw float, dvG (4,100) f64, dvQ (4,4) f64}
                        nw recovered from the row norms of the packed A0/nw (A0 orthogonal), A0/A1 chosen so that
                        A0 / nw == packed bit-exactly (see recover_nw).
  runs/qtd_v4.pt        {L, c0, A, rank, sign} (keys read by mirror.Mirror / qt5/mk_mirror_tabs.py), see recover_qtd_v4.
  runs/qtd_v4_sym.pt    {L (4,99) f64, A (4,11,11) f64, med (4,4,11) f64, iqr (4,4,11) f64, dsc (4,4,11) f64,
                         off (4,4,11) f64, c0 (4,) f64}
                        L chosen so torch.exp(L) == packed sl bit-exactly; iqr := max(iqr, 2*dsc) (the only form used:
                        max(iqr,2dsc) and max(iqr/1.35,2dsc) both reproduce exactly with it).
  runs/qdp.pt           {q (4,100) f64, Q (4,4) f64}
  agy_exp/dt_log_knots.pt {log_dt (4,100) f64}
  runs/pnl_{22_33,33_44,74_85,85_96}.pt {theta (11,80) f32, W (11,11) f32, cols (lo,hi), K=80, a=-2.7, b=2.7,
                         mu (11,) f32, sd (11,) f32, dsd (11,) f32}
                        W/mu/sd/dsd copied exactly from the checkpoint; theta chosen so softplus(theta)+0.02 == the
                        checkpoint sl buffer bit-exactly.  Without --ckpt: APPROXIMATE fallback (W = W/sd, mu = -mu/sd,
                        sd = 1, dsd = 1, theta from the packed cumulative table).
                        Do NOT pass a *_soup*.pt checkpoint: weight-averaging perturbs the buffers by ~1 ulp (the
                        'packed bit-exact' check then fails).  theta is solved against THIS machine's torch softplus
                        (vectorised libm), so run the script on the box that will train (verified on AVX2 Linux,
                        torch 2.14; on a Windows torch 2.7 box 1 of 3520 sl entries was unreachable).
  runs/qtd.pt (minGRU, CX_QTD=1 / cfg qtd=1)  APPROXIMATE (float32 precision): {L (4,99), A (4,11,11), med, iqr, dsc}
                        from qtd_cs / qtd_ms (float32 copies) + rt_VA (exact float64 A).
"""
import argparse
import io
import os
import re
import sys
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

PNL_BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96))
FT_D_LAYOUT = (('q', 400), ('A0n', 121), ('A1n', 121), ('dvG', 400), ('dvQ', 16), ('ddq', 400), ('ddQ', 16),
               ('sl', 396), ('cum', 396), ('c0', 4), ('A', 484), ('off', 176), ('med', 176), ('sc', 176),
               ('dsc', 176), ('log_dt', 400))


def load_npz(path):
    if path.endswith('.npz'):
        return dict(np.load(path))
    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.endswith('weights.npz')][0]
        z = np.load(io.BytesIO(zf.read(name)))
        return {k: z[k] for k in z.files}


def split_ft_d(ft_d):
    assert ft_d.dtype == np.float64 and ft_d.size == 3858, (ft_d.dtype, ft_d.size)
    out, o = {}, 0
    for n, k in FT_D_LAYOUT:
        out[n] = ft_d[o:o + k].copy()
        o += k
    return out


_ITYPE = {torch.float32: (torch.int32, 0x7fffffff), torch.float64: (torch.int64, 0x7fffffffffffffff)}


def _key(x):
    """Monotone integer key of a float tensor (adjacent floats -> adjacent keys); the map is its own inverse on ints."""
    it, m = _ITYPE[x.dtype]
    i = x.view(it)
    return i ^ ((i >> (i.element_size() * 8 - 1)) & m)


def _unkey(k, dt):
    it, m = _ITYPE[dt]
    return (k ^ ((k >> (k.element_size() * 8 - 1)) & m)).view(dt)


def solve_exact(fn, target, x0):
    """Per element, the smallest float x near x0 with fn(x) >= target, by bisection on float keys.  fn is evaluated on
    the WHOLE tensor every time (same shape/layout as in the consumers, so vectorised vs scalar libm paths match).
    fn must be monotone non-decreasing.  Returns (x, number of elements where fn(x) != target)."""
    w = 0.05 * x0.abs() + 1e-2
    lo, hi = x0 - w, x0 + w
    for _ in range(60):      # widen brackets until fn(lo) < target <= fn(hi)
        flo, fhi = fn(lo) >= target, fn(hi) < target
        if not (flo.any() or fhi.any()):
            break
        w = w * 2
        lo = torch.where(flo, lo - w, lo)
        hi = torch.where(fhi, hi + w, hi)
    klo, khi = _key(lo.contiguous()), _key(hi.contiguous())
    while bool((khi > klo + 1).any()):      # invariant: fn(lo) < target <= fn(hi)
        kmid = (klo >> 1) + (khi >> 1) + (klo & khi & 1)      # floor((klo + khi) / 2) without overflow
        ge = fn(_unkey(kmid, x0.dtype)) >= target
        khi = torch.where(ge, kmid, khi)
        klo = torch.where(ge, klo, kmid)
    x = _unkey(khi, x0.dtype)
    return x, int((fn(x) != target).sum())


def recover_nw(A0p, A1p, max_ulps=256):
    """qpx_v2 stores A0, A1 (orthogonal, from an SVD Procrustes step in qt2/pxG7.py) and a python float nw = |w[:11]|; consumers
    use A0/nw (packed), Mirror uses A0 and nw separately.  nw is recovered from the row norms of the packed A0/nw, A1/nw
    (orthogonality ~1e-16), then A0/A1 are chosen so that torch CPU A0 / nw == packed bit-exactly; among nw candidates
    within +-max_ulps of the estimate the closest one for which every element is reachable is used."""
    G = torch.cat([(A0p @ A0p.T).diagonal(), (A1p @ A1p.T).diagonal()])
    est = float(1.0 / torch.sqrt(G.mean()))
    cands = [est]
    up = dn = est
    for _ in range(max_ulps):
        up = float(np.nextafter(up, np.inf)); dn = float(np.nextafter(dn, -np.inf)); cands += [up, dn]
    for nw in cands:
        out, bad = [], 0
        for Ap in (A0p, A1p):
            A, nb = solve_exact(lambda a: a / nw, Ap, Ap * nw)
            out.append(A); bad += nb
        if bad == 0:
            dev = [float((A @ A.T - torch.eye(11, dtype=torch.float64)).abs().max()) for A in out]
            return out[0], out[1], nw, {'qpx_v2 nw (recovered)': repr(nw), 'qpx_v2 nw ulps from row-norm estimate': int(abs(np.int64(np.float64(nw).view(np.int64)) - np.int64(np.float64(est).view(np.int64)))),
                                        'qpx_v2 A0/A1 max |A A^T - I|': max(dev)}
    print('WARNING: could not recover nw exactly; falling back to nw=1.0, A = A/nw', file=sys.stderr)
    return A0p.clone(), A1p.clone(), 1.0, {'qpx_v2 nw (recovered)': 'FAILED -> 1.0'}


# volume rank order / signs of the sources (cx/qt4/build_qtd_v3.py, identical in qt5/mk_v3tmp.py and LIBRO_NERO 11-10)
QTD_SIGN = [[0, -1, 1, 1, -1, 1, 1, -1, -1, 1, -1], [0, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1]]
QTD_RANK = [[1, 2, 9, 4, 8, 3, 6, 7, 5, 10], [1, 2, 4, 8, 6, 5, 9, 3, 7, 10]]


def recover_qtd_v4(qtd_sym, z):
    """runs/qtd_v4.pt subset read by mirror.Mirror (-> qt5/mk_mirror_tabs.py): L, c0, A, rank, sign.
    qtd_v4_sym = qtd_v4 with A reordered/oriented to [echo, rank 1..10] (A_sym[b] = A[b][:, vidx] * vsgn, vidx = [0, rank],
    vsgn = [+1 bid / -1 ask, sign[rank]]) and med/iqr/off recomputed; L and c0 unchanged.  Inverting gives A, which is
    checked bit-exactly against rt_VA (= qtd.pt['A'], packed separately; v2/v3/v4 kept that A)."""
    rank = torch.tensor(QTD_RANK, dtype=torch.int64); sign = torch.tensor(QTD_SIGN, dtype=torch.int64)
    As = qtd_sym['A'].numpy(); A = np.zeros_like(As)
    for b in range(4):
        sd = b % 2; vidx = np.concatenate([[0], QTD_RANK[sd]]); vsgn = np.concatenate([[1.0 if sd == 0 else -1.0], np.asarray(QTD_SIGN[sd], np.float64)[QTD_RANK[sd]]])
        A[b][:, vidx] = As[b] * vsgn
    rep = {'qtd_v4 A (from sym) == rt_VA bit-exact': bool('rt_VA' in z and np.array_equal(A, z['rt_VA']))}
    d = {'L': qtd_sym['L'].clone(), 'c0': qtd_sym['c0'].clone(), 'A': torch.from_numpy(A), 'rank': rank, 'sign': sign,
         'note': 'RECOVERED (cx/repro/recover_tables.py) from qtd_v4_sym: only the keys mirror.Mirror reads (L, c0, A, rank, sign); med/iqr/dsc/off/lmed/lsc of the original v4 are NOT included'}
    return d, rep


def recover_main_tables(P):
    rep = {}
    A0, A1, nw, rep_nw = recover_nw(torch.from_numpy(P['A0n'].reshape(11, 11)), torch.from_numpy(P['A1n'].reshape(11, 11)))
    rep.update(rep_nw)
    qpx = {'q': torch.from_numpy(P['q'].reshape(4, 100)), 'A0': A0, 'A1': A1, 'nw': nw,
           'dvG': torch.from_numpy(P['dvG'].reshape(4, 100)), 'dvQ': torch.from_numpy(P['dvQ'].reshape(4, 4))}
    qdp = {'q': torch.from_numpy(P['ddq'].reshape(4, 100)), 'Q': torch.from_numpy(P['ddQ'].reshape(4, 4))}
    dtk = {'log_dt': torch.from_numpy(P['log_dt'].reshape(4, 100))}

    sl = torch.from_numpy(P['sl'].reshape(4, 99))
    L, nbad = solve_exact(lambda v: torch.exp(v.double()), sl, torch.log(sl))
    rep['qtd_v4_sym.L exp mismatches'] = nbad
    cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(torch.exp(L), 1)], 1)[:, :-1]
    rep['qtd_v4_sym cum exact'] = bool((cum.numpy().ravel() == P['cum']).all())
    dsc = torch.from_numpy(P['dsc'].reshape(4, 4, 11))
    sc = torch.from_numpy(P['sc'].reshape(4, 4, 11))
    rep['qtd_v4_sym entries with sc == 2*dsc (true iqr unknown, <= 2*dsc)'] = int((sc == 2 * dsc).sum())
    assert bool((sc >= 2 * dsc).all())
    qtd = {'L': L, 'A': torch.from_numpy(P['A'].reshape(4, 11, 11)), 'med': torch.from_numpy(P['med'].reshape(4, 4, 11)),
           'iqr': sc.clone(), 'dsc': dsc, 'off': torch.from_numpy(P['off'].reshape(4, 4, 11)),
           'c0': torch.from_numpy(P['c0'].reshape(4))}
    return qpx, qtd, qdp, dtk, rep


def _pnl_pack(dp):
    """Exactly the per-table packing of pack_wlob2.build_fe2_tables."""
    K = int(dp['K'])
    psl = F.softplus(dp['theta'].float().expand(11, K)) + 0.02
    pcum = torch.cat([torch.zeros(11, 1, dtype=torch.float32), torch.cumsum(psl, 1)], 1) * ((dp['b'] - dp['a']) / K)
    mu = dp.get('mu', torch.zeros(11)).float()
    sd = dp.get('sd', torch.ones(11)).float()
    return pcum.numpy().ravel(), (dp['W'].float() / sd[:, None]).numpy().ravel(), (-mu / sd).numpy().ravel()


def split_ft_pnl(ft_pnl):
    assert ft_pnl.dtype == np.float32 and ft_pnl.size == 4092
    cums = ft_pnl[:4 * 891].reshape(4, 11, 81)
    ws = ft_pnl[4 * 891:4 * 891 + 4 * 121].reshape(4, 11, 11)
    bs = ft_pnl[4 * 891 + 4 * 121:].reshape(4, 11)
    return cums, ws, bs


def _theta_from_sl(sl):
    t0 = torch.log(torch.expm1((sl.double() - 0.02).clamp_min(1e-30))).float()
    return solve_exact(lambda th: F.softplus(th) + 0.02, sl, t0)


def recover_pnl(ft_pnl, ckpt):
    cums, ws, bs = split_ft_pnl(ft_pnl)
    rep, out = {}, {}
    K, a, b = 80, -2.7, 2.7
    if ckpt:
        sdict = torch.load(ckpt, map_location='cpu', weights_only=False)
        sdict = sdict.get('sd', sdict) if isinstance(sdict, dict) else sdict
        pref = sorted({m.group(1) for k in sdict for m in [re.match(r'^(.*um\.old\.)W0$', k)] if m})
        assert pref, f'no *.um.old.W0 buffer in {ckpt}'
        pre = pref[0]
        for i, (lo, hi) in enumerate(PNL_BLOCKS):
            sl = sdict[f'{pre}sl{i}'].float().contiguous()
            theta, nbad = _theta_from_sl(sl)
            rep[f'pnl_{lo}_{hi} softplus mismatches'] = nbad
            dp = {'theta': theta, 'W': sdict[f'{pre}W{i}'].float().clone(), 'cols': (lo, hi), 'K': K, 'a': a, 'b': b,
                  'mu': sdict[f'{pre}mu{i}'].float().clone(), 'sd': sdict[f'{pre}sd{i}'].float().clone(),
                  'dsd': sdict[f'{pre}dsd{i}'].float().clone()}
            # consistency with the checkpoint's own Unmix cum buffer (common.Unmix formula)
            slr = F.softplus(dp['theta'].expand(11, K)) + 0.02
            cumr = torch.cat([torch.zeros(11, 1), torch.cumsum(slr, 1)], 1) * (b - a) / K
            rep[f'pnl_{lo}_{hi} Unmix cum == ckpt cum'] = bool(torch.equal(cumr, sdict[f'{pre}cum{i}'].float()))
            out[(lo, hi)] = dp
    else:
        print('WARNING: no --ckpt: pnl_* tables are APPROXIMATE (W=W/sd, mu=-mu/sd, sd=1, dsd=1, theta from cum)', file=sys.stderr)
        for i, (lo, hi) in enumerate(PNL_BLOCKS):
            sl = torch.from_numpy(np.diff(cums[i].astype(np.float64), axis=1) / ((b - a) / K)).float()
            theta, _ = _theta_from_sl(sl)
            out[(lo, hi)] = {'theta': theta, 'W': torch.from_numpy(ws[i].copy()), 'cols': (lo, hi), 'K': K, 'a': a, 'b': b,
                             'mu': torch.from_numpy(-bs[i].copy()), 'sd': torch.ones(11), 'dsd': torch.ones(11)}
    for i, (lo, hi) in enumerate(PNL_BLOCKS):
        c, w, bb = _pnl_pack(out[(lo, hi)])
        rep[f'pnl_{lo}_{hi} packed bit-exact'] = bool((c == cums[i].ravel()).all() and (w == ws[i].ravel()).all() and (bb == bs[i].ravel()).all())
    return out, rep


def recover_qtd_mingru(z):
    """runs/qtd.pt (UnmixQ variant 0xx, used by the minGRU nets with cfg qtd=1).  Only float32 copies of L/med/iqr/dsc
    survive in the package (agy_exp/build_wlob4_sub._qtables): cs = [cum - cum[49] (100), sl (99)], ms = [med - cum49*A.sum(1), sc, dsc];
    A is exact via rt_VA (build_wlob5_sub: rt_VA = qtd.pt['A'])."""
    cs = z['qtd_cs'].astype(np.float64)
    ms = z['qtd_ms'].astype(np.float64)
    A = torch.from_numpy(z['rt_VA'].astype(np.float64).copy())
    sl = torch.from_numpy(cs[:, 100:].copy())
    L = torch.log(sl)
    sl_r = torch.exp(L)
    cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl_r, 1)], 1)
    med = torch.from_numpy(ms[..., :11].copy()) + cum[:, 49][:, None, None] * A.sum(1)[None]
    sc = torch.from_numpy(ms[..., 11:22].copy())
    dsc = torch.from_numpy(ms[..., 22:33].copy())
    q = {'L': L, 'A': A, 'med': med, 'iqr': sc.clone(), 'dsc': dsc}
    # round-trip through the packer (_qtables) at float32
    cumc = cum - cum[:, 49:50]
    medc = q['med'] - cum[:, 49][:, None, None] * A.sum(1)[None]
    cs2 = torch.cat([cumc, sl_r], 1).float().numpy()
    ms2 = torch.cat([medc, torch.maximum(q['iqr'], 2 * dsc), dsc], 2).float().numpy()
    rep = {'qtd.pt cs float32 matches': f"{int((cs2 == z['qtd_cs']).sum())}/{cs2.size}",
           'qtd.pt ms float32 matches': f"{int((ms2 == z['qtd_ms']).sum())}/{ms2.size}",
           'qtd.pt cs max rel err': float(np.max(np.abs(cs2 - z['qtd_cs']) / np.maximum(np.abs(z['qtd_cs']), 1e-30))),
           'qtd.pt ms max abs err': float(np.max(np.abs(ms2 - z['qtd_ms'])))}
    return q, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('package')
    ap.add_argument('--ckpt', default=None, help='any WorldLOB2..5 checkpoint (um_var=3) with *.um.old.* buffers, e.g. checkpoints/wl5_bases_archive/PW5CT6_s96.pt')
    ap.add_argument('--out-runs', default='/workspace/cx/runs')
    ap.add_argument('--out-agy', default='/workspace/cx/agy_exp')
    ap.add_argument('--no-qtd', action='store_true', help='do not write the approximate minGRU runs/qtd.pt')
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()

    z = load_npz(a.package)
    P = split_ft_d(z['wlob5_ft_d'])
    qpx, qtd4, qdp, dtk, rep = recover_main_tables(P)
    pnl, rep_p = recover_pnl(z['wlob5_ft_pnl'], a.ckpt)
    rep.update(rep_p)
    qv4, rep_v4 = recover_qtd_v4(qtd4, z)
    rep.update(rep_v4)
    files = {os.path.join(a.out_runs, 'qpx_v2.pt'): qpx, os.path.join(a.out_runs, 'qtd_v4_sym.pt'): qtd4, os.path.join(a.out_runs, 'qtd_v4.pt'): qv4,
             os.path.join(a.out_runs, 'qdp.pt'): qdp, os.path.join(a.out_agy, 'dt_log_knots.pt'): dtk}
    for (lo, hi), dp in pnl.items():
        files[os.path.join(a.out_runs, f'pnl_{lo}_{hi}.pt')] = dp
    if not a.no_qtd and 'qtd_cs' in z:
        qm, rep_q = recover_qtd_mingru(z)
        rep.update(rep_q)
        files[os.path.join(a.out_runs, 'qtd.pt')] = qm
    for k, v in rep.items():
        print(f'  {k}: {v}')
    if a.check_only:
        return
    for f, d in files.items():
        os.makedirs(os.path.dirname(f), exist_ok=True)
        torch.save(d, f)
        print('wrote', f)


if __name__ == '__main__':
    main()
