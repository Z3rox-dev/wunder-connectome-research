"""Scalar c0 per regime: c0 * T_a == off_a (mod 1) for the 22 sources (bid + ask), T = column sums of A.  Enumerate c0 = (off_a + k)/T_a from the source with the largest |T|."""
import torch, numpy as np
d = torch.load('/workspace/cx/runs/qtd_v2.pt', weights_only=False); off = d['off'].numpy(); A = d['A'].numpy()
T = np.concatenate([A[0].sum(0), A[1].sum(0)])
for r in range(4):
    f = np.concatenate([(off[r, 0] + off[r, 2]) / 2, (off[r, 1] + off[r, 3]) / 2]); a = int(np.abs(T).argmax()); others = np.arange(22) != a
    best = []
    for k0 in range(-6_000_000, 6_000_000, 500_000):
        k = np.arange(k0, k0 + 500_000, dtype=np.float64); c0 = (f[a] + k) / T[a]; m = np.abs(c0) <= 3e6
        if not m.any(): continue
        c0 = c0[m]; E = c0[:, None] * T[None, others] - f[None, others]; E = np.abs(E - np.round(E)); nsat = (E < .02).sum(1); emax = E.max(1)
        j = np.argsort(-nsat)[:5]; best += list(zip(nsat[j], -emax[j], c0[j]))
    best.sort(reverse=True)
    print(f'r{r}: top c0 candidates (constraints satisfied of 21, max error):', [(int(n), round(-e, 4), round(c, 3)) for n, e, c in best[:5]], flush=True)
