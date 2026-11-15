"""fresh3 (c): does the causal mask probability P(scored|x) (mq_MQ64, V2 only) carry calibration information for the
ensemble on scored rows?  2-fold by sequence within V2; WLS per regime x target; metric as nm_compare.wp."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import splits
T = np.load(sys.argv[1])
si, ri, y, mem, reg, C, age = T['si'], T['ri'], T['y'], T['mem'].astype(np.float32), T['reg'], T['C'], T['age']
v2 = splits()['v2']; pos = -np.ones(len(reg), int); pos[v2] = np.arange(len(v2))
k = pos[si] >= 0
si, ri, y, mem, age = si[k], ri[k], y[k], mem[:, k], age[k]
MQ = np.load('/dev/shm/mq_MQ64_v2.npy', mmap_mode='r')
mq = np.asarray(MQ)[:, 99:][pos[si], ri].astype(np.float64)
lq = np.log(np.clip(mq, 1e-4, 1 - 1e-4) / (1 - np.clip(mq, 1e-4, 1 - 1e-4)))
print('V2 scored rows', len(si), 'mq on scored: mean', mq.mean(), 'q10/50/90', np.percentile(mq, [10, 50, 90]))
p = mem.mean(0); rg = reg[si]
def wp(pr, yy, sel):
    o = []
    for t in range(2):
        Y = np.clip(yy[sel, t], -2, 2); P = np.clip(pr[sel, t], -2, 2); w = np.abs(Y).astype(np.float64); s = w.sum()
        my, mp = (w * Y).sum() / s, (w * P).sum() / s
        o.append((w * (Y - my) * (P - mp)).sum() / np.sqrt((w * (Y - my) ** 2).sum() * (w * (P - mp) ** 2).sum()))
    return np.mean(o)
# binned diagnostic: per-regime WLS slope of y on p within mq quintiles
for g in range(4):
    s_ = rg == g; qs = np.percentile(lq[s_], [20, 40, 60, 80])
    b = np.digitize(lq[s_], qs); out = []
    for j in range(5):
        Y = np.clip(y[s_][b == j, 0], -2, 2); P = p[s_][b == j, 0]; w = np.abs(Y)
        out.append(f'{np.sum(w * (P - np.average(P, weights=w)) * Y) / np.sum(w * (P - np.average(P, weights=w)) ** 2):.3f}')
    print(f'r{g} WLS slope y~p (t0) by mq quintile:', out)
rs = np.random.RandomState(2); perm = rs.permutation(len(v2)); H = [perm[:len(v2) // 2], perm[len(v2) // 2:]]
inh = [np.isin(pos[si], h) for h in H]
for f in range(2):
    tr, te = inh[f], inh[1 - f]; base = wp(p, y, te)
    for nm in ['affine', 'mq']:
        q = p.copy()
        for t in range(2):
            F = [np.ones(len(p)), p[:, t]]
            if nm == 'mq': F += [p[:, t] * lq, lq, p[:, t] * lq ** 2]
            F = np.stack(F, 1)
            for g in range(4):
                a_ = tr & (rg == g); Y = np.clip(y[a_, t], -2, 2); w = np.abs(Y)
                beta = np.linalg.solve((F[a_] * w[:, None]).T @ F[a_] + 1e-6 * np.eye(F.shape[1]), (F[a_] * w[:, None]).T @ Y)
                q[rg == g, t] = F[rg == g] @ beta
        print(f'fold {f} base {base:.5f} [{nm}] ALL {wp(q, y, te) - base:+.5f} ' + ' '.join(f'r{g} {wp(q, y, te & (rg == g)) - wp(p, y, te & (rg == g)):+.4f}' for g in range(4)), flush=True)
