"""Price block, step G5: rescue stage. Starts from G3.npz (w exact, maps fitted on |k|=1 echoes) and re-admits echo transitions with |k| >= 2 whose columns agree on one integer."""
import sys; sys.argv = [sys.argv[0], sys.argv[1]]
src = open('/workspace/cx/qt2/pxG4.py').read().split('# stage A: r0 alone')[0].replace("g = np.load(f'/workspace/cx/qt2/G_r{R}.npz'); q = g['q']; w0 = g['w']", "q = np.concatenate([[0], np.cumsum(np.load('/workspace/cx/qt2/G3.npz')['dq'][R])]); w0 = np.load('/workspace/cx/qt2/G3.npz')['w']")
exec(src)
w = np.load('/workspace/cx/qt2/G3.npz')['w']; big = np.abs(w) > .05
for R in range(4):
    d = D[R]
    for it in range(6):
        d['k'], d['res'], d['inl'] = classify(R, w, .001 if it else .002); dU = Gq(d['dq'], d['Pa']) - Gq(d['dq'], d['Pb']); sg = np.sign(d['Pa'][:, 9] - d['Pb'][:, 9])
        kj = (dU[:, big] / w[big]) * sg[:, None]; r = np.round(kj); good = (np.abs(kj - r) < .03) & (r >= 1); mode = np.zeros(len(r)); agree = np.zeros(len(r), int)
        for kk in range(1, 12): c = (good & (r == kk)).sum(1); upd = c > agree; mode[upd] = kk; agree[upd] = c[upd]
        resc = ~d['inl'] & (agree >= 8); n0 = d['inl'].sum(); d['k'] = np.where(resc, sg * mode, d['k']); d['inl'] = d['inl'] | resc
        print(f'  r{R} it{it}: exact inliers {n0 / len(sg):.4f}, rescued {resc.sum()} (k of rescued: {dict(zip(*np.unique(mode[resc].astype(int), return_counts=True)))}), plateaus {(d["dq"] < 1e-6).sum()}', flush=True)
        if resc.sum() == 0 and it > 0: break
        (d['dq'],), _ = solve((R,), w_fixed=w, seed=10 + it, nmax=200000)
    d['k'], d['res'], d['inl'] = classify(R, w, .001); print(f'r{R} FINAL: exact share {d["inl"].mean():.4f} of {len(sg)} | |k| counts {dict(zip(*np.unique(np.abs(d["k"][d["inl"]]).astype(int), return_counts=True)))} | plateaus {(d["dq"] < 1e-6).sum()} | residual of the non-exact ones, quantiles 10/50/90%: {np.quantile(d["res"][~d["inl"]], [.1, .5, .9]) if (~d["inl"]).any() else None}', flush=True)
np.savez('/workspace/cx/qt2/G5.npz', dq=np.stack([D[R]['dq'] for R in range(4)]), w=w); print('saved')
