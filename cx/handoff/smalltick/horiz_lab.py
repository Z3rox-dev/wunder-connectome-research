"""Effective label horizon on small ticks: corr of label mid-offset (yt0-yt1)/2 with decoded future mid path over n events / H rows."""
import numpy as np, tab
from multiprocessing import Pool
def one(s):
    G = tab.build(s); mt = G['meta']; lab = (mt[:, 7] - mt[:, 8]) / 2; return np.c_[lab, G['o_path2'], np.abs(mt[:, 3])]
for g in range(3):
    ids = np.flatnonzero(tab.reg == g)[:60]
    with Pool(12) as p: A = np.concatenate(p.map(one, ids))
    lab, O, w = A[:, 0], A[:, 1:-1], A[:, -1]
    nm = [f'ev{n+1}' for n in [0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47, 63]] + ['max64', 'min64'] + [f'mx{n}' for n in (8, 16, 32, 64)] + [f'mn{n}' for n in (8, 16, 32, 64)] + [f'row+{h}' for h in (5, 20, 50, 100, 200, 500, 1000)]
    def wcor(a, b): a = a - np.average(a, weights=w); b = b - np.average(b, weights=w); return np.average(a * b, weights=w) / np.sqrt(np.average(a * a, weights=w) * np.average(b * b, weights=w))
    print(f'r{g} |lab| mean {np.average(np.abs(lab), weights=w):.2f} ticks;', ' '.join(f'{n}:{wcor(lab, O[:, i]):.2f}' for i, n in enumerate(nm) if not n.startswith('m')), flush=True)
    print(f'r{g} sign agreement:', ' '.join(f'{n}:{np.average(np.sign(lab) == np.sign(O[:, i]), weights=w):.3f}' for i, n in enumerate(nm) if n.startswith('ev') or n.startswith('row')), flush=True)
