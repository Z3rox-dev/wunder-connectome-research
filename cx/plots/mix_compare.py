"""Ensemble mixes of cached valid predictions (train-only models, all valid, scored rows): python plots/mix_compare.py NAME=f1,f2,..[@w] ...
Each argument = one ensemble (mean of files); optional @w after a second group: 'A+B' syntax NAME=A1,A2|B1,B2@0.3 -> (1-w)*mean(A)+w*mean(B)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); sys.argv, args = sys.argv[:1], sys.argv[1:]
exec(open('/workspace/cx/plots/nm_compare.py').read().split('R, N =')[0])
ld = lambda f: np.load(f)['v'][ids][:, 99:].astype(np.float32)
cache = {}
def L(f):
    if f not in cache: cache[f] = ld(f)
    return cache[f]
for a in args:
    nm, spec = a.split('='); w = None
    if '@' in spec: spec, w = spec.split('@'); w = float(w)
    gs = [g.split(',') for g in spec.split('|')]
    ms = [sum(L(f) for f in g) / len(g) for g in gs]
    P = ms[0] if len(ms) == 1 else (1 - w) * ms[0] + w * ms[1]
    print(f'{nm:14s} ' + ' '.join(f'{s} {wp(P, m, sel):.4f}' for s, sel in SEL), flush=True)
