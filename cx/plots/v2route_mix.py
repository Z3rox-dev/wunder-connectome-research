"""SITE-MIX JUDGE: V2 score of routed combinations (small ticks from avg of A models, large tick from avg of B models) with regimes
RE-WEIGHTED to the TRAIN regime mix (sequence weights train_share/valid_share, as eval_mix 'train-mix valid'), next to the plain V2 score.
Question: does the re-weighted judge reproduce the site ordering (RT2 .66644, RT31 .66643, RT34 .66763, RT29 .66797, RT32 .66822, RT33 .66776)?
python plots/v2route_mix.py NAME=A1+A2/B1+B2 ..."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
v2 = splits()['v2']; VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
US = np.array([0.125, 0.241, 0.469, 0.657]); reg = lambda U: np.argmin(np.abs(U[:, None] - US[None]), 1)
rt = reg(np.load(D + 'train_unit.npy')); rv = reg(np.load(D + 'valid_unit.npy'))
tm = np.bincount(rt, minlength=4) / len(rt); vm = np.bincount(rv, minlength=4) / len(rv); sw = (tm / vm)[rv]
y = np.asarray(VY[v2]).astype(np.float32); m = np.asarray(VM[v2]).astype(np.float32) * (np.arange(L) >= 99); mw = m * sw[v2][:, None]; r2 = rv[v2]
print('train mix', np.round(tm, 3), 'valid mix', np.round(vm, 3))
cache = {}
def avg(s):
    out = 0
    for n in s.split('+'):
        if n not in cache: cache[n] = np.load(f'/dev/shm/q_{n}.npz')['v'][v2].astype(np.float32)
        out = out + cache[n]
    return out / len(s.split('+'))
for spec in sys.argv[1:]:
    name, rs = spec.split('='); a, b = rs.split('/'); P = np.where((r2 == 3)[:, None, None], avg(b), avg(a))
    print(f'{name:6s} V2 {score(y, P, m)[0]:.5f} | train-mix V2 {score(y, P, mw)[0]:.5f}', flush=True)
