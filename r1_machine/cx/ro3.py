"""does the y/z readout mix (w15) want to depend on the row's age?  honest WL5 student, V2 scored rows, r1-r3.
per regime: score of a constant w on each age cell (within-cell weighted Pearson), then a per-cell schedule chosen on one half of the
sequences and applied to the other (cross-fit) against the best constant chosen the same way."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx')
from fbm import RV, age_all, D, CLIP
torch.set_num_threads(16)
z = np.load('/dev/shm/lvl/dumpW5T.npz'); seq = z['seq']; row = z['row']; O = torch.from_numpy(z['out'].astype(np.float32)); spr = torch.from_numpy(z['spr']); H = int(z['hz']); NY, NZ = 15, 32; NT = NY + NZ
m1r = torch.from_numpy(z['m1r']); m0r = torch.from_numpy(z['m0r']); w15 = z['w15']; zg = torch.from_numpy(z['z_grid']); zu = z['z_units']
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); AG = age_all(); us = np.unique(seq); y = np.zeros((len(seq), 2)); age = np.zeros(len(seq))
for s in us: i = seq == s; y[i] = np.clip(np.asarray(Y[s]).astype(np.float64)[row[i]], -CLIP, CLIP); age[i] = np.asarray(AG[s])[row[i]]
reg = RV[seq]; lgc = O[:, 2 + 2 * NT:2 + 2 * NT + H * 2 * NT].reshape(-1, H, 2, NT); gl = O[:, -H:]
def readout(idx, r, T=1.0):
    g = torch.softmax(gl[idx], -1)[:, :, None, None]; lc = lgc[idx]
    pr_y = (g * torch.softmax(lc[..., :NY] / T, -1)).sum(1); pr_z = (g * torch.softmax(lc[..., NY:] / T, -1)).sum(1)
    py = (pr_y * m1r[r][None]).sum(-1) / ((pr_y * m0r[r][None]).sum(-1) + 1e-4)
    yk = (float(zu[r]) * (zg[None, None, :] - spr[idx][:, None, None])).clamp(-CLIP, CLIP); pz = (pr_z * (yk.abs() * yk)).sum(-1) / ((pr_z * yk.abs()).sum(-1) + 1e-4)
    return py.numpy().astype(np.float64), pz.numpy().astype(np.float64)
def wp(yy, pp, m=None):
    out = []
    for k in (0, 1):
        w = np.abs(yy[:, k]) * (1.0 if m is None else m); s = w.sum(); my = (w * yy[:, k]).sum() / s; mp = (w * pp[:, k]).sum() / s
        out.append((w * (yy[:, k] - my) * (pp[:, k] - mp)).sum() / np.sqrt((w * (yy[:, k] - my) ** 2).sum() * (w * (pp[:, k] - mp) ** 2).sum()))
    return float(np.mean(out))
GR = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0]; EDG = [20, 100, 300, 1000]; CN = ['0-20', '20-100', '100-300', '300-1k', '>=1k']
for r in (1, 2, 3):
    idx = np.flatnonzero(reg == r); yy = y[idx]; py, pz = readout(idx, r); c = np.digitize(age[idx], EDG); ur = np.unique(seq[idx]); half = (np.searchsorted(ur, seq[idx]) % 2 == 0)
    print(f'\n== r{r} (default w {w15[r]:.2f}): within-cell score by constant w')
    print(f"{'cell':10s}{'share':>7s}" + ''.join(f'{g:>8.2f}' for g in GR))
    wtot = np.abs(yy).sum()
    for cc in range(5):
        q = c == cc
        print(f'{CN[cc]:10s}{np.abs(yy[q]).sum() / wtot:7.3f}' + ''.join(f'{wp(yy[q], g * py[q] + (1 - g) * pz[q]):8.4f}' for g in GR))
    print(f"{'all':10s}{1.0:7.3f}" + ''.join(f'{wp(yy, g * py + (1 - g) * pz):8.4f}' for g in GR))
    # cross-fit: schedule per cell (coordinate ascent on the pooled score of the fitting half) vs best constant
    res_s = []; res_c = []; sched = []
    for fit, app in ((half, ~half), (~half, half)):
        gc = max(GR, key=lambda g: wp(yy[fit], g * py[fit] + (1 - g) * pz[fit]))
        w = np.full(5, gc)
        for it in range(3):
            for cc in range(5):
                best = max(GR, key=lambda g: wp(yy[fit], np.where((c[fit] == cc)[:, None], g, w[c[fit]][:, None]) * py[fit] + (1 - np.where((c[fit] == cc)[:, None], g, w[c[fit]][:, None])) * pz[fit])); w[cc] = best
        wa = w[c[app]][:, None]; res_s.append(wp(yy[app], wa * py[app] + (1 - wa) * pz[app])); res_c.append(wp(yy[app], gc * py[app] + (1 - gc) * pz[app])); sched.append((gc, w.copy()))
    print(f'cross-fit: per-cell schedule {np.mean(res_s):.4f} vs best constant {np.mean(res_c):.4f} -> {(np.mean(res_s) - np.mean(res_c)) * 1e4:+.1f}e-4   (halves {(res_s[0] - res_c[0]) * 1e4:+.1f} / {(res_s[1] - res_c[1]) * 1e4:+.1f});  schedules {sched[0][0]} {sched[0][1]} | {sched[1][0]} {sched[1][1]}')
