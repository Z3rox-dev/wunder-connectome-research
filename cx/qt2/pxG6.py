"""Price block, step G6: for r2/r3 start from G3.npz (exact on |k|=1 echoes) and test whether the remaining echo-pattern transitions are |k| = 2 (or 3) echoes: include them with that k, re-solve, re-classify."""
import sys; sys.argv = [sys.argv[0], sys.argv[1]]
src = open('/workspace/cx/qt2/pxG4.py').read().split('# stage A: r0 alone')[0].replace("g = np.load(f'/workspace/cx/qt2/G_r{R}.npz'); q = g['q']; w0 = g['w']", "q = np.concatenate([[0], np.cumsum(np.load('/workspace/cx/qt2/G3.npz')['dq'][R])]); w0 = np.load('/workspace/cx/qt2/G3.npz')['w']")
exec(src)
w = np.load('/workspace/cx/qt2/G3.npz')['w']
def show(R, tag):
    d = D[R]; print(f'r{R} {tag}: exact share {d["inl"].mean():.4f} of {len(d["inl"])} | |k| counts {dict(zip(*np.unique(np.abs(d["k"][d["inl"]]).astype(int), return_counts=True)))} | plateaus {(d["dq"] < 1e-6).sum()}', flush=True)
for R in range(4):
    d = D[R]; d['k'], d['res'], d['inl'] = classify(R, w, .001); show(R, 'start')
    for cand in (2, 3, 2):
        if d['inl'].mean() > .9995: break
        sg = np.sign(d['Pa'][:, 9] - d['Pb'][:, 9]); old = (d['dq'].copy(), d['k'].copy(), d['inl'].copy()); out = ~d['inl']; d['k'] = np.where(out, sg * cand, d['k']); d['inl'] = sg != 0
        for it in range(3):
            (d['dq'],), _ = solve((R,), w_fixed=w, seed=20 + it, nmax=200000); k2, res2, inl2 = classify(R, w, .001)
            if it < 2: d['k'] = np.where(inl2, k2, d['k'])
        if inl2.mean() > old[2].mean() + 1e-4: d['k'], d['res'], d['inl'] = k2, res2, inl2; show(R, f'accepted outliers as k={cand}')
        else: d['dq'], d['k'], d['inl'] = old; show(R, f'rejected k={cand} (would give {inl2.mean():.4f})')
    if (~d['inl']).any(): print('   residual of the non-exact ones, quantiles 10/50/90%:', np.quantile(d['res'][~d['inl']], [.1, .5, .9]))
np.savez('/workspace/cx/qt2/G6.npz', dq=np.stack([D[R]['dq'] for R in range(4)]), w=w); print('saved G6')
