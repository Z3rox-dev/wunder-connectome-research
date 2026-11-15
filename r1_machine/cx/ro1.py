"""Post-hoc readout study on the dumped head outputs of an honest WorldLOB5 student (scored rows of V2): temperature of the per-bucket logits (T), temperature of the hazard gate (Tg),
weight w between the 15-bin "y" readout and the 32-bin spread-aware "z" readout.  Deployable as data only (head weights and the w15 constant of the packed model).
Honest estimate: parameters chosen on one half of the V2 sequences and applied to the other half (both directions), paired bootstrap over sequences.
usage: ro1.py DUMPNAME"""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx')
from fbm import RV, age_all, D, CLIP
torch.set_num_threads(16)
z = np.load(f'/dev/shm/lvl/{sys.argv[1]}.npz'); seq = z['seq']; row = z['row']; O = torch.from_numpy(z['out'].astype(np.float32)); spr = torch.from_numpy(z['spr']); H = int(z['hz']); NY, NZ = 15, 32; NT = NY + NZ
m1r = torch.from_numpy(z['m1r']); m0r = torch.from_numpy(z['m0r']); w15 = z['w15']; zg = torch.from_numpy(z['z_grid']); zu = z['z_units']
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); AG = age_all(); us = np.unique(seq); y = np.zeros((len(seq), 2)); age = np.zeros(len(seq))
for s in us: i = seq == s; y[i] = np.clip(np.asarray(Y[s]).astype(np.float64)[row[i]], -CLIP, CLIP); age[i] = np.asarray(AG[s])[row[i]]
reg = RV[seq]; p_saved = O[:, :2].numpy().astype(np.float64); lgc = O[:, 2 + 2 * NT:2 + 2 * NT + H * 2 * NT].reshape(-1, H, 2, NT); gl = O[:, -H:]
si = np.searchsorted(us, seq); rs = np.random.RandomState(0); half = (rs.permutation(len(us)) % 2)[si]
def readout(idx, r, T=1.0, Tg=1.0):
    """-> p_y, p_z (n, 2) for the rows idx (all of regime r)"""
    g = torch.softmax(gl[idx] / Tg, -1)[:, :, None, None]; lc = lgc[idx]
    pr_y = (g * torch.softmax(lc[..., :NY] / T, -1)).sum(1); pr_z = (g * torch.softmax(lc[..., NY:] / T, -1)).sum(1)
    py = (pr_y * m1r[r][None]).sum(-1) / ((pr_y * m0r[r][None]).sum(-1) + 1e-4)
    yk = (float(zu[r]) * (zg[None, None, :] - spr[idx][:, None, None])).clamp(-CLIP, CLIP); pz = (pr_z * (yk.abs() * yk)).sum(-1) / ((pr_z * yk.abs()).sum(-1) + 1e-4)
    return py.numpy().astype(np.float64), pz.numpy().astype(np.float64)
def mom(p, yy, sidx, n):
    out = np.zeros((n, 2, 6))
    for k in (0, 1):
        w = np.abs(yy[:, k]); cols = [w, w * yy[:, k], w * p[:, k], w * yy[:, k] ** 2, w * p[:, k] ** 2, w * yy[:, k] * p[:, k]]
        for j, c in enumerate(cols): out[:, k, j] = np.bincount(sidx, weights=c, minlength=n)
    return out
def sc(Mm):
    r = []
    for k in (0, 1):
        s, sy, sp, syy, spp, syp = Mm[:, k].sum(0); cov = syp / s - sy * sp / s ** 2; vy = syy / s - (sy / s) ** 2; vp_ = spp / s - (sp / s) ** 2; r.append(cov / np.sqrt(max(vy * vp_, 1e-30)))
    return float(np.mean(r))
TS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]; WS = [0.0, 0.15, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]; TG = [0.7, 1.0, 1.4]
for r in sorted(set(reg.tolist())):
    idx = np.flatnonzero(reg == r); yy = y[idx]; ur = np.unique(seq[idx]); sidx = np.searchsorted(ur, seq[idx]); n = len(ur); hf = half[idx]; ag = age[idx]
    py0, pz0 = readout(idx, r); p0 = w15[r] * py0 + (1 - w15[r]) * pz0; M0 = mom(p0, yy, sidx, n)
    print(f'\n== r{r}: scored rows {len(idx)}, {n} sequences; saved p reproduced to {np.abs(p0 - p_saved[idx]).max():.4f}; default (T 1, Tg 1, w {w15[r]:.2f}) score {sc(M0):.4f}; y readout alone {sc(mom(py0, yy, sidx, n)):.4f}, z readout alone {sc(mom(pz0, yy, sidx, n)):.4f}')
    res = {}
    for Tg in TG:
        for T in TS:
            py, pz = readout(idx, r, T, Tg)
            for w in WS: res[(T, Tg, w)] = mom(w * py + (1 - w) * pz, yy, sidx, n)
    print('   score by T (rows) and w (columns), Tg = 1:   w = ' + ' '.join(f'{w:6.2f}' for w in WS))
    for T in TS: print(f'      T {T:4.2f}                                  ' + ' '.join(f'{sc(res[(T, 1.0, w)]):.4f}' for w in WS))
    print('   gate temperature at T 1, default w: ' + '  '.join(f'Tg {Tg}: {sc(res[(1.0, Tg, min(WS, key=lambda v: abs(v - w15[r])))]):.4f}' for Tg in TG))
    # honest: choose on one half of the sequences, apply to the other
    seqhalf = np.array([hf[sidx == j][0] for j in range(n)]); gains = []; picks = []; Mx = np.zeros_like(M0)
    for h in (0, 1):
        tr = seqhalf == h; te = ~tr; best = max(res, key=lambda k: sc(res[k][tr])); picks.append(best); Mx[te] = res[best][te]
    r2 = np.random.RandomState(3); d = []
    for _ in range(1000): i = r2.randint(0, n, n); d.append(sc(Mx[i]) - sc(M0[i]))
    print(f'   cross-fitted choice {picks}: {sc(Mx):.4f} vs default {sc(M0):.4f} -> {np.mean(d) * 1e4:+.1f}e-4 +- {np.std(d) * 1e4:.1f} (P>0 {np.mean(np.array(d) > 0):.2f})')
    best_all = max(res, key=lambda k: sc(res[k])); print(f'   in-sample best {best_all}: {sc(res[best_all]):.4f}')
    for lab, sub in (('age < 20', ag < 20), ('20-100', (ag >= 20) & (ag < 100)), ('100-300', (ag >= 100) & (ag < 300)), ('>= 300', ag >= 300)):
        if sub.sum() < 3000: continue
        def scs(k): Mm = mom_sub.get(k); return sc(Mm)
        mom_sub = {}
        for T in (0.9, 1.0, 1.1, 1.2, 1.35):
            py, pz = readout(idx[sub], r, T, 1.0)
            for w in (0.0, 0.3, 0.5, 0.75, 1.0): mom_sub[(T, w)] = mom(w * py + (1 - w) * pz, yy[sub], sidx[sub], n)
        bk = max(mom_sub, key=lambda k: sc(mom_sub[k])); wd = min((0.0, 0.3, 0.5, 0.75, 1.0), key=lambda v: abs(v - w15[r]))
        print(f'      cell {lab:8s}: default-ish (T 1, w {wd}) {sc(mom_sub[(1.0, wd)]):.4f}; best in-sample {bk} {sc(mom_sub[bk]):.4f}; w=0 {sc(mom_sub[(1.0, 0.0)]):.4f}  w=1 {sc(mom_sub[(1.0, 1.0)]):.4f}  T 1.2 {sc(mom_sub[(1.2, wd)]):.4f}  T 0.9 {sc(mom_sub[(0.9, wd)]):.4f}')
