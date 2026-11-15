"""Slice discovery, step 2: per-descriptor slice scan of conditional bias / slope of y on p (|y|-weighted), cross-fitted V1<->V2.
For each descriptor: bins (V1 quantiles within regime) x regime x target -> shrunk affine readout a+b*p; apply to the other half;
report metric gain vs the per-regime affine readout. Also: sequence-clustered z of slice bias in V1 and V2, slope ratios,
calibration by p-quantile, sign-error slices, sequence-level random-bin null controls.
Input: npz from slice_feats.py (argv[1]). Writes a compact result npz next to it (argv[2])."""
import sys, numpy as np
Z = np.load(sys.argv[1]); OUT = sys.argv[2]
F = Z['F']; names = list(Z['names']); y = np.clip(Z['y'], -2, 2).astype(np.float64); p = np.clip(Z['p'], -2, 2).astype(np.float64)
reg = Z['reg'].astype(np.int64); half = Z['half'].astype(np.int64); seq = Z['seq'].astype(np.int64); cl = Z['cl']
N = len(y); W = np.abs(y); NB = 10; TAU = float(sys.argv[3]) if len(sys.argv) > 3 else .01
H = [half == 0, half == 1]
print('rows', N, 'V1', H[0].sum(), 'V2', H[1].sum(), 'descriptors', F.shape[1], flush=True)

def wp(yy, pp, ww):
    s = ww.sum(); my = (ww * yy).sum() / s; mp = (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def score(P, k, sub=None):
    k = k if sub is None else k & sub
    return np.mean([wp(y[k, t], P[k, t], W[k, t]) for t in range(2)])
def regscores(P, k):
    o = [score(P, k)] + [score(P, k, reg == g) for g in range(4)] + [score(P, k, (reg == 3) & (cl != 1))]
    return np.array(o)
LAB = ['all', 'r0', 'r1', 'r2', 'r3', 'r3noc1']

def fit_affine(gid, G, k, t, prior=None, tau=0.0):
    """|y|-weighted LS y ~ a + b p per group gid (0..G-1) on rows k; ridge toward prior (G,2) with strength tau * group-weight-of-regime."""
    w = W[k, t]; pp = p[k, t]; yy = y[k, t]; g = gid[k]
    S = lambda v: np.bincount(g, v, minlength=G)
    s0, s1, s2, sy, spy = S(w), S(w * pp), S(w * pp * pp), S(w * yy), S(w * pp * yy)
    if prior is None: prior = np.zeros((G, 2)); lam0 = lam1 = np.zeros(G)
    else: lam0 = tau[0]; lam1 = tau[1]
    A = np.stack([np.stack([s0 + lam0, s1], -1), np.stack([s1, s2 + lam1], -1)], -2)
    bvec = np.stack([sy + lam0 * prior[:, 0], spy + lam1 * prior[:, 1]], -1)
    A = A + 1e-9 * np.eye(2)
    return np.linalg.solve(A, bvec[..., None])[..., 0], s0

# --- 0. baselines: raw, per-regime affine (fit on one half, apply on the other)
P0 = p.copy()
regco = {}
Preg = np.zeros_like(p)
for h in range(2):
    for t in range(2):
        co, _ = fit_affine(reg, 4, H[h], t); regco[h, t] = co
        Preg[H[1 - h], t] = co[reg[H[1 - h]], 0] + co[reg[H[1 - h]], 1] * p[H[1 - h], t]
for h in range(2):
    k = H[1 - h]
    print(f'fit V{h+1} -> eval V{2-h}:  raw ' + ' '.join(f'{l} {v:.4f}' for l, v in zip(LAB, regscores(P0, k))) +
          '\n                     regaff d ' + ' '.join(f'{l} {v:+.5f}' for l, v in zip(LAB, regscores(Preg, k) - regscores(P0, k))), flush=True)
for h in range(2):
    for t in range(2): print(f'  regime affine V{h+1} t{t}: a', np.round(regco[h, t][:, 0], 4), 'b', np.round(regco[h, t][:, 1], 3))
base_rs = {h: regscores(Preg, H[1 - h]) for h in range(2)}

def binize(v, h):
    """bin ids 0..NB-1 from quantiles of v within regime on half h (fit side); NaN -> extra bin NB."""
    b = np.full(N, NB, np.int64)
    for g in range(4):
        kg = reg == g; vv = v[kg & H[h] & np.isfinite(v)]
        if len(vv) == 0: continue
        e = np.unique(np.quantile(vv, np.linspace(0, 1, NB + 1)[1:-1]))
        fin = kg & np.isfinite(v); b[fin] = np.searchsorted(e, v[fin], side='right')
    return b

def slice_eval(binid, h, nbin, sign_split=False):
    """fit per (regime, bin[, sign p]) affine on half h, shrunk to the regime affine; apply on the other half. Return new P on other half."""
    Pn = Preg.copy()
    out = {}
    for t in range(2):
        gid = reg * nbin + binid
        G = 4 * nbin
        if sign_split: gid = gid * 2 + (p[:, t] > 0); G *= 2
        rco = regco[h, t]
        prior = rco[np.arange(G) // (G // 4)]
        # tau: fraction of the regime's fit-half weight (pseudo-rows at the regime solution)
        wr = np.bincount(reg[H[h]], W[H[h], t], minlength=4); p2 = np.bincount(reg[H[h]], W[H[h], t] * p[H[h], t] ** 2, minlength=4) / wr
        gr = np.arange(G) // (G // 4)
        tau = (TAU * wr[gr], TAU * wr[gr] * p2[gr])
        co, wsum = fit_affine(gid, G, H[h], t, prior, tau)
        k = H[1 - h]
        Pn[k, t] = co[gid[k], 0] + co[gid[k], 1] * p[k, t]
        out[t] = (co, wsum, gid)
    return Pn, out

def bias_table(binid, nbin, t, h):
    """per (regime,bin): weight share, bias of y - regaff(p) (fit on half 0 for both halves' reference), clustered z, slope ratio"""
    rows = []
    for hh in range(2):
        k = H[hh]; co = regco[0, t]
        r = y[k, t] - (co[reg[k], 0] + co[reg[k], 1] * p[k, t]); w = W[k, t]; gid = reg[k] * nbin + binid[k]
        G = 4 * nbin
        sw = np.bincount(gid, w, minlength=G); swr = np.bincount(gid, w * r, minlength=G); bias = swr / np.maximum(sw, 1e-12)
        # sequence-clustered SE
        key = gid * 2000 + seq[k]; uk, inv = np.unique(key, return_inverse=True)
        Ws = np.bincount(inv, w); Rs = np.bincount(inv, w * r); gk = uk // 2000
        var = np.bincount(gk, (Rs - bias[gk] * Ws) ** 2, minlength=G) / np.maximum(sw, 1e-12) ** 2
        z = bias / np.sqrt(var + 1e-30)
        rows.append((sw, bias, z))
    return rows

# --- 1. per-descriptor scan
res = []
rng = np.random.RandomState(0)
cand = [(n, F[:, j].astype(np.float64)) for j, n in enumerate(names)]
# null controls: random bins assigned per sequence (sequence-level noise) and per 500-row block
for c in range(5):
    sb = rng.randint(0, NB, seq.max() + 1); cand.append((f'NULLseq{c}', sb[seq].astype(np.float64) + rng.rand(N) * .1))
for c in range(3):
    blk = seq * 50 + Z['row'] // 400; sb = rng.randint(0, NB, blk.max() + 1); cand.append((f'NULLblk{c}', sb[blk].astype(np.float64) + rng.rand(N) * .1))
per_desc = {}
for n, v in cand:
    g = []
    for h in range(2):
        b = binize(v, h)
        Pn, _ = slice_eval(b, h, NB + 1)
        Ps, _ = slice_eval(b, h, NB + 1, sign_split=True)
        g.append((regscores(Pn, H[1 - h]) - base_rs[h], regscores(Ps, H[1 - h]) - base_rs[h]))
    d = np.array([[a for a, _ in g], [s for _, s in g]])   # (variant, h, LAB)
    per_desc[n] = d
    res.append((n, d[0, :, 0].mean(), d[0, 0, 0], d[0, 1, 0], d[1, :, 0].mean()))
    print(f'{n:14s} affine V1->V2 {d[0,0,0]:+.5f} V2->V1 {d[0,1,0]:+.5f} | per-regime(V1->V2) ' + ' '.join(f'{l} {x:+.4f}' for l, x in zip(LAB[1:], d[0, 0, 1:])) +
          f' | sign-split mean {d[1,:,0].mean():+.5f}', flush=True)
res.sort(key=lambda r: -r[1])
print('\n=== ranking by mean cross-fit gain (affine per regime x bin), vs per-regime affine ===')
for r in res[:25]: print(f'  {r[0]:14s} mean {r[1]:+.5f}  V1->V2 {r[2]:+.5f}  V2->V1 {r[3]:+.5f}  signsplit {r[4]:+.5f}')
nul = [r for r in res if r[0].startswith('NULL')]
print('  NULL controls:', ' '.join(f'{r[0]} {r[1]:+.5f}' for r in nul))

# --- 2. bias tables for top descriptors (V1 and V2 bias vs V1-fitted regime affine, clustered z, slopes)
top = [r[0] for r in res if not r[0].startswith('NULL')][:12]
print('\n=== slice bias tables (bias = E_w[y - regaff_V1(p)], z clustered by sequence; slope ratio b_bin/b_regime) ===')
for n in top:
    v = dict(cand)[n]; b = binize(v, 0)
    for t in range(2):
        tab = bias_table(b, NB + 1, t, 0)
        # per-bin slopes on each half (unshrunk)
        sl = []
        for hh in range(2):
            co, _ = fit_affine(reg * (NB + 1) + b, 4 * (NB + 1), H[hh], t); sl.append(co[:, 1] / regco[hh, t][np.arange(4 * (NB + 1)) // (NB + 1), 1])
        lines = []
        for gi in range(4 * (NB + 1)):
            (w1, b1, z1), (w2, b2, z2) = [(tab[hh][0][gi], tab[hh][1][gi], tab[hh][2][gi]) for hh in range(2)]
            if w1 == 0: continue
            g = gi // (NB + 1); share = w1 / W[H[0], t].sum()
            if (abs(z1) > 3 and abs(z2) > 2 and np.sign(b1) == np.sign(b2)) or (abs(sl[0][gi] - 1) > .25 and abs(sl[1][gi] - 1) > .25 and np.sign(sl[0][gi] - 1) == np.sign(sl[1][gi] - 1) and share > .003):
                kq = (reg == g) & (b == gi % (NB + 1)) & H[0]
                lo, hi = (np.nanmin(v[kq]), np.nanmax(v[kq])) if kq.any() else (np.nan, np.nan)
                lines.append(f'    t{t} r{g} bin{gi%(NB+1):2d} [{lo:.3g},{hi:.3g}] wshare {share:.4f}  bias V1 {b1:+.4f} (z {z1:+.1f}) V2 {b2:+.4f} (z {z2:+.1f})  slope ratio V1 {sl[0][gi]:.2f} V2 {sl[1][gi]:.2f}')
        if lines: print(f'  -- {n}'); print('\n'.join(lines))

# --- 3. calibration by p quantile (per regime, 20 bins of p_t), extreme |p|
print('\n=== calibration: per regime, bins of p_t (V1 quantiles); E_w[y]/E_w[regaff(p)] and sign-error rate, V1 | V2 ===')
for t in range(2):
    for g in range(4):
        kg = reg == g; e = np.quantile(p[kg & H[0], t], [.01, .05, .1, .25, .5, .75, .9, .95, .99])
        b = np.searchsorted(e, p[:, t])
        lines = []
        for bi in range(len(e) + 1):
            st = []
            for hh in range(2):
                k = kg & H[hh] & (b == bi); w = W[k, t]; co = regco[0, t][g]
                fit = co[0] + co[1] * p[k, t]
                st.append((w.sum() / W[kg & H[hh], t].sum(), (w * y[k, t]).sum() / w.sum(), (w * fit).sum() / w.sum(), (w * (np.sign(y[k, t]) != np.sign(p[k, t]))).sum() / w.sum()))
            lines.append(f'b{bi:2d} ' + ' | '.join(f'w {a:.3f} Ey {c:+.3f} Efit {d:+.3f} signerr {e_:.2f}' for a, c, d, e_ in st))
        print(f'  t{t} r{g}:'); print('\n'.join('     ' + l for l in lines))

# piecewise-linear (monotone, knots at V1 p-quantiles) readout per regime -> cross-fit
print('\n=== piecewise-linear readout in p per regime (knots at quantiles .05 .25 .5 .75 .95), cross-fit ===')
def pwl(pp, knots): return np.c_[np.ones(len(pp)), pp, *[np.maximum(pp - kk, 0) for kk in knots]]
for h in range(2):
    Pn = Preg.copy()
    for t in range(2):
        for g in range(4):
            kf = (reg == g) & H[h]; ka = (reg == g) & H[1 - h]
            kn = np.quantile(p[kf, t], [.05, .25, .5, .75, .95])
            A = pwl(p[kf, t], kn); w = W[kf, t]
            co = np.linalg.lstsq(A * np.sqrt(w)[:, None], y[kf, t] * np.sqrt(w), rcond=None)[0]
            Pn[ka, t] = pwl(p[ka, t], kn) @ co
    print(f'  fit V{h+1}: d vs regaff ' + ' '.join(f'{l} {v:+.5f}' for l, v in zip(LAB, regscores(Pn, H[1 - h]) - base_rs[h])))
np.savez(OUT, res=np.array([(r[0], r[1], r[2], r[3], r[4]) for r in res], dtype=object), top=np.array(top),
         per_desc_names=np.array(list(per_desc.keys())), per_desc=np.stack(list(per_desc.values())))
