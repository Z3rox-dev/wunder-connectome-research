"""dp block: lattice analysis of the class effects from dpA (alpha = effect of the current value Y(t), beta = effect of the previous value Y(t-1))."""
import numpy as np, sys, pickle
np.set_printoptions(linewidth=250, precision=4, suppress=True)
r = int(sys.argv[1]); D = pickle.load(open(f'/workspace/cx/qt3/dpA_r{r}.pkl', 'rb')); th = D['th']; nk = D['nk']; cu = D['cu']; hc, tc, cmap, cnt, keep, rest = D['hc'], D['tc'], D['cmap'], D['cnt'], D['keep'], D['rest']
E = th[nk:].reshape(len(cu), 8); al = E[:, :4]; be = E[:, 4:]; res = np.abs(D['res']).reshape(-1, 4).max(1); good = res < 1e-4
# class usage weights
wh = np.zeros(len(cu)); wt = np.zeros(len(cu)); np.add.at(wh, cmap[hc[keep]], cnt[keep]); np.add.at(wt, cmap[tc[keep]], cnt[keep]); c0 = cmap[tc[rest]]
print(f'regime {r}: classes {len(cu)}, states {len(keep)}, fitted within 1e-4: {good.mean():.4f} (row-weighted {cnt[keep][good].sum() / cnt[keep].sum():.4f})')
both = (wh > 0) & (wt > 0); print('classes used as head and as tail:', both.sum(), '| head only', ((wh > 0) & (wt == 0)).sum(), '| tail only', ((wh == 0) & (wt > 0)).sum())
a0 = al - al[c0]; b0 = be - be[c0]; o = np.argsort(-(wh + wt))[:16]
print('top classes by weight: alpha - alpha(rest) | beta - beta(rest) | sum')
for c in o: print(f'  class {c:4d} w_head {wh[c]:9.0f} w_tail {wt[c]:9.0f} | {a0[c]} | {b0[c]} | {a0[c] + b0[c]}')
for nm, X in (('alpha', a0[wh > 0]), ('beta', b0[wt > 0]), ('alpha+beta', (a0 + b0)[both])):
    sv = np.linalg.svd(X, compute_uv=False); print(f'singular values of the {nm} effects ({len(X)} classes):', sv)
pickle.dump(dict(a0=a0, b0=b0, wh=wh, wt=wt, c0=c0), open(f'/workspace/cx/qt3/dpB_r{r}.pkl', 'wb'))
