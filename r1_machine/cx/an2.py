"""Analysis 2: (c) age-conditional causal smoothing of predictions inside a quiet stretch; (d) bootstrap noise of paired package differences."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx')
from fbeval import *
np.set_printoptions(linewidth=200, precision=4, suppress=True)
have = lambda n: os.path.exists(PRED + n + '.npy')
y = Y()[V2]; m = M()[V2]; rv = RV[V2]; age = AGE()[V2]
def smooth(p, A0, alpha, mode='ema'):
    """p (S, L, 2) float32; inside a stretch, from age >= A0 on: q_t = (1-alpha) q_{t-1} + alpha p_t (ema) or running mean since A0 (mean)."""
    q = p.copy(); cur = p[:, 0].copy(); cnt = np.zeros(p.shape[0], np.float32)
    for t in range(1, p.shape[1]):
        a = age[:, t]; on = a >= A0; start = on & (age[:, t - 1] < A0) | (on & (a == 0))
        if mode == 'ema': new = (1 - alpha) * cur + alpha * p[:, t]
        else:
            cnt = np.where(on & ~start, cnt + 1, 1.0); new = cur + (p[:, t] - cur) / cnt[:, None]
        cur = np.where((on & ~start)[:, None], new, p[:, t]); q[:, t] = cur
    return q
def reg(p, r, lo=0, hi=10 ** 9):
    s = rv == r; mm = m[s] * ((age[s] >= lo) & (age[s] < hi)); return wc(p[s], y[s], mm)
targets = [('W2R', ['STW2R_s96', 'STW2R_s197']), ('W2R_single', ['STW2R_s96']), ('OLDB', ['STB_s96', 'STB_s197']), ('OLDA_single', ['STQU_s96']), ('W3T_single', ['STW3T_s96'])]
print('== (c) causal smoothing inside quiet stretches: delta x1e4 vs unsmoothed, per regime [all | age>=100 | >=300 | >=1000]')
for nm, lst in targets:
    lst = [n for n in lst if have(n)]
    if not lst: continue
    p = ens(lst)[V2].astype(np.float32)
    base = {r: [reg(p, r), reg(p, r, 100), reg(p, r, 300), reg(p, r, 1000)] for r in range(4)}
    print(f'\n{nm}: base ' + ' | '.join(f'r{r} ' + ' '.join(f'{v:.4f}' for v in base[r]) for r in range(4)))
    for mode, A0, al in [('ema', 20, .5), ('ema', 50, .3), ('ema', 100, .3), ('ema', 100, .1), ('ema', 100, .03), ('ema', 300, .1), ('ema', 300, .03), ('ema', 300, .01), ('mean', 100, 0), ('mean', 300, 0), ('mean', 1000, 0)]:
        q = smooth(p, A0, al, mode)
        print(f'  {mode} A0={A0:4d} a={al:<5} ' + ' | '.join(f'r{r} ' + ' '.join(f'{(v - b) * 1e4:+6.1f}' for v, b in zip([reg(q, r), reg(q, r, 100), reg(q, r, 300), reg(q, r, 1000)], base[r])) for r in range(4)), flush=True)
# (d) bootstrap of paired differences with per-sequence moments
print('\n== (d) bootstrap sd of the paired global difference (x1e4) for a test of n sequences drawn like V2')
def moments(p):
    out = np.zeros((len(V2), 2, 6))
    for k in (0, 1):
        yy = y[..., k].astype(np.float64); pp = np.clip(p[..., k].astype(np.float64), -2, 2); w = np.abs(yy) * m
        out[:, k] = np.stack([w.sum(1), (w * yy).sum(1), (w * pp).sum(1), (w * yy * yy).sum(1), (w * pp * pp).sum(1), (w * yy * pp).sum(1)], 1)
    return out
def sc(mo):
    r = []
    for k in (0, 1):
        s, sy, sp_, syy, spp, syp = mo[:, k].sum(0); my = sy / s; mp = sp_ / s
        r.append((syp / s - my * mp) / np.sqrt((syy / s - my * my) * (spp / s - mp * mp)))
    return float(np.mean(r))
def boot(pa, pb, n, B=400, seed=0):
    ma, mb = moments(pa), moments(pb); rng = np.random.RandomState(seed); d = []
    for _ in range(B):
        ii = rng.randint(0, len(V2), n); d.append(sc(ma[ii]) - sc(mb[ii]))
    return sc(ma) - sc(mb), float(np.std(d))
def compose(base, repl, regs):
    p = base.copy()
    for r in regs: p[rv == r] = repl[rv == r]
    return p
OA = ens([n for n in ('STQU_s96', 'STQU_s197', 'STQU_s300') if have(n)])[V2].astype(np.float32)
cases = []
if have('STQU_s96') and have('STQU_s197'): cases.append(('seed vs seed (STQU s96 vs s197), all regimes', P('STQU_s96')[V2].astype(np.float32), P('STQU_s197')[V2].astype(np.float32)))
if have('STB_s96'): OB = ens(['STB_s96', 'STB_s197'])[V2].astype(np.float32); cases.append(('r3: old-B recipe vs old-A recipe', compose(OA, OB, [3]), OA))
if have('STW2R_s96'):
    W2 = ens(['STW2R_s96', 'STW2R_s197'])[V2].astype(np.float32)
    cases += [('r3: WL2 vs old-A', compose(OA, W2, [3]), OA), ('r1+r2: WL2 vs old-A', compose(OA, W2, [1, 2]), OA), ('r1+r2+r3: WL2 vs old-A', compose(OA, W2, [1, 2, 3]), OA)]
for nm, a, b in cases:
    for n in (500, 1000, 1970):
        d, sd = boot(a, b, n); print(f'  {nm:48s} n={n:5d}: delta {d * 1e4:+6.1f}  sd {sd * 1e4:5.1f}', flush=True)
