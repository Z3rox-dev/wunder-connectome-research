"""Baseline (8 LE8T) score by row position bucket and regime: size of the cold-start loss."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from plots.forensic_common import *
B = base(); Y = np.asarray(VY); M = np.asarray(VM).copy(); M[:, :99] = False
edges = [99, 500, 1000, 2000, 4000, 8000, 14000, 20000]
pos = np.arange(20000)
tot_w = {}
for g in list(range(4)) + ['all']:
    s = (REG == g) if g != 'all' else np.ones(len(REG), bool)
    row = []
    for a, b in zip(edges[:-1], edges[1:]):
        mm = M[s].copy(); mm[:, :a] = False; mm[:, b:] = False
        w = (np.abs(np.clip(Y[s], -2, 2)).sum(-1) * mm).sum()
        row.append(f'{a}-{b}: {score(Y[s], B[s], mm):.4f} (w {w / 1e3:.0f}k)')
    print(g, ' | '.join(row), flush=True)
