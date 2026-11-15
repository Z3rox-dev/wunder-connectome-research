"""fresh3 (b): 2-fold (by sequence) out-of-sample test of cheap post-hoc corrections of the 8-member LE8T ensemble.
Fits per regime x target WLS (weights |clip y|, = the metric's weights) on half the valid sequences, scores the other half
with the global weighted Pearson exactly as nm_compare.wp (clip +-2, weights |y|, mean over targets)."""
import numpy as np, sys
T = np.load(sys.argv[1])
si, y, mem, age, a, reg, C = T['si'], T['y'], T['mem'].astype(np.float32), T['age'], T['a'], T['reg'], T['C']
p = mem.mean(0); sd = mem.std(0)
rg = reg[si]; cl = C[si]

def wp(pr, yy, sel):
    o = []
    for t in range(2):
        Y = np.clip(yy[sel, t], -2, 2); P = np.clip(pr[sel, t], -2, 2); w = np.abs(Y).astype(np.float64); s = w.sum()
        my, mp = (w * Y).sum() / s, (w * P).sum() / s
        o.append((w * (Y - my) * (P - mp)).sum() / np.sqrt((w * (Y - my) ** 2).sum() * (w * (P - mp) ** 2).sum()))
    return np.mean(o)

def feats(name, t):
    o = 1 - t; pt, po = p[:, t], p[:, o]
    z = sd[:, t]; la = np.log1p(np.minimum(age, 5000))
    F = [np.ones_like(pt), pt]
    if 'x' in name: F += [po]
    if 'd' in name: F += [z, pt * z / (np.abs(pt).mean() + 1e-6), z * np.sign(pt)]
    if 'g' in name: F += [pt * la, la]
    if 'm' in name:   # member-level stacking: individual members (lets WLS weight members)
        F += [mem[k, :, t] for k in range(1, 8)]
    return np.stack(F, 1).astype(np.float64)

rs = np.random.RandomState(1); perm = rs.permutation(len(reg)); halves = [np.sort(perm[:len(reg) // 2]), np.sort(perm[len(reg) // 2:])]
inh = [np.isin(si, h) for h in halves]
models = sys.argv[2].split(',') if len(sys.argv) > 2 else ['', 'x', 'd', 'g', 'xd', 'm']
cells = [('ALL', None)] + [(f'r{g}', g) for g in range(4)]
for f in range(2):
    tr, te = inh[f], inh[1 - f]
    base = wp(p, y, te)
    print(f'fold {f}: base ens8 ALL {base:.5f} ' + ' '.join(f'r{g} {wp(p, y, te & (rg == g)):.4f}' for g in range(4)), flush=True)
    for nm in models:
        q = p.copy()
        for t in range(2):
            F = feats(nm, t)
            for g in range(4):
                a_ = tr & (rg == g); b_ = (rg == g)
                Y = np.clip(y[a_, t], -2, 2); w = np.abs(Y)
                A = F[a_] * w[:, None]
                beta = np.linalg.lstsq(A.T @ F[a_] + 1e-6 * np.eye(F.shape[1]), A.T @ Y, rcond=None)[0]
                q[b_, t] = F[b_] @ beta
        print(f'   [{nm or "affine"}] ALL {wp(q, y, te) - base:+.5f} ' + ' '.join(f'r{g} {wp(q, y, te & (rg == g)) - wp(p, y, te & (rg == g)):+.4f}' for g in range(4))
              + f' r3noc1 {wp(q, y, te & (rg == 3) & (cl != 1)) - wp(p, y, te & (rg == 3) & (cl != 1)):+.4f}', flush=True)
