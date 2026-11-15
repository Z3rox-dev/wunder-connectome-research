import numpy as np, sys, zipfile, io
def ld(p):
    if p.endswith('.zip'):
        with zipfile.ZipFile(p) as z: return dict(np.load(io.BytesIO(z.read('weights.npz')), allow_pickle=True)), {n: z.read(n) for n in z.namelist() if not n.endswith('.npz')}
    return dict(np.load(p, allow_pickle=True)), {}
a, fa = ld(sys.argv[1]); b, fb = ld(sys.argv[2]); ka, kb = set(a), set(b)
print('keys only in A:', sorted(ka - kb)[:20], '| only in B:', sorted(kb - ka)[:20]); same = 0; diff = []
for k in sorted(ka & kb):
    x, y = a[k], b[k]
    if x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y): same += 1
    else: diff.append((k, x.shape, y.shape, float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) if x.shape == y.shape else None))
print('identical arrays:', same, 'different:', len(diff)); [print('  ', d) for d in diff[:30]]
for n in sorted(set(fa) | set(fb)): print('file', n, 'identical' if fa.get(n) == fb.get(n) else f'DIFFERENT ({len(fa.get(n, b""))} vs {len(fb.get(n, b""))} bytes)')
