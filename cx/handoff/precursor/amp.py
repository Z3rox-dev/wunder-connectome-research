"""Step 3: is the model mis-scaled in long waits? Per rows-since-last-change (age, causal) bucket: weighted-LS scale (and offset)
of y on p, fit on one half, applied on the other; r3 cells + global delta. Also a finer variant age x |p| bin."""
import numpy as np
from ev import *
age = col('age')
AB = [0, 5, 20, 50, 100, 200, 500, 1000, 10 ** 9]
b = np.digitize(age, AB) - 1
def fitscale(f, off):
    out = np.zeros((len(AB) - 1, 2, 2))
    for k in range(2):
        yk = np.clip(Y[:, k], -2, 2); w = np.abs(yk); pk = np.clip(P[:, k], -2, 2)
        cg = (w * yk * pk)[f].sum() / (w * pk * pk)[f].sum()
        for j in range(len(AB) - 1):
            s = f & (b == j)
            if off:
                A = np.c_[pk[s], np.ones(s.sum())] * np.sqrt(w[s])[:, None]; sol = np.linalg.lstsq(A, yk[s] * np.sqrt(w[s]), rcond=None)[0]
            else: sol = [(w * yk * pk)[s].sum() / (w * pk * pk)[s].sum(), 0]
            out[j, k] = [sol[0] / cg, sol[1] / cg]          # relative to the global scale (pooled corr invariant to a global factor within r3? no: keep relative)
    return out
for h in (1, 0):
    f, e = HALFV != h, HALFV == h; base = P[e]
    report('ens8 raw', h, base)
    for off in (False, True):
        S = fitscale(f, off); be = b[e]; pr = np.zeros_like(base)
        for k in range(2): pr[:, k] = S[be, k, 0] * base[:, k] + S[be, k, 1]
        print('   fitted (rel scale, off) per age bucket t0:', ' '.join(f'{AB[j]}:{S[j, 0, 0]:.2f}/{S[j, 0, 1]:+.2f}' for j in range(len(AB) - 1)))
        report('age-bucket scale' + ('+offset' if off else ''), h, pr, base)
        # in-sample (oracle of this lever) on the eval half itself
        S2 = fitscale(e, off); pr2 = np.zeros_like(base)
        for k in range(2): pr2[:, k] = S2[be, k, 0] * base[:, k] + S2[be, k, 1]
        report('   in-sample (upper bound)', h, pr2, base)
    # global r3 scale only (sanity: how much does r3 amplitude alone move the global metric)
    for a in (.8, .9, 1.1, 1.2): report(f'r3 global x{a}', h, a * base, base)
