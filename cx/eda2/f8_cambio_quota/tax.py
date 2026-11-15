import numpy as np, collections, sys
sys.path.insert(0, '.'); from build import RN
R = np.load('rows.npy', mmap_mode='r'); c = {n: np.asarray(R[:, k]) for k, n in enumerate(RN)}
UN = np.array([.125, .241, .469, .657]); u = UN[c['reg'].astype(int)]
def wp1(y, p, w):
    s = w.sum(); my = (w * y).sum() / s; mp = (w * p).sum() / s
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
Y0 = np.clip(c['y0'] * u, -2, 2); Y1 = np.clip(c['y1'] * u, -2, 2)
print('base', .5 * (wp1(Y0, np.clip(c['p0'], -2, 2), np.abs(Y0)) + wp1(Y1, np.clip(c['p1'], -2, 2), np.abs(Y1))))
W = .5 * (np.abs(Y0) + np.abs(Y1))
for g in range(4):
    s = c['reg'] == g; Wg = W[s].sum()
    key = list(zip(c['sp'][s].astype(int), c['nb'][s].astype(int), c['na'][s].astype(int)))
    lab = list(zip(c['y0'][s].astype(int), c['y1'][s].astype(int)))
    d = collections.defaultdict(collections.Counter); dw = collections.Counter()
    for k, l, w in zip(key, lab, W[s]): d[k][l] += w; dw[k] += w
    pur = sum(cc.most_common(1)[0][1] for cc in d.values()) / Wg
    print(f'\nregime {g} tick {UN[g]}: weight-purity of label given NEXT transition (s, dbid, dask) = {pur:.3f}; scored rows {s.sum()}')
    for k, w in dw.most_common(12):
        top = d[k].most_common(3)
        print(f'  s={k[0]} next d(bid,ask)=({k[1]:+d},{k[2]:+d}) weight {w / Wg:.3f}  labels ' + ', '.join(f'{l}:{v / w:.2f}' for l, v in top))
