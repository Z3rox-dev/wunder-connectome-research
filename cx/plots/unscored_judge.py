"""HIDDEN-MASK JUDGE: the test mask is hidden and may select moments unlike the valid mask. Score cached V2 predictions of proxies on
(a) scored rows (valid mask), (b) UNSCORED rows (need_prediction & not is_scored), (c) all rows, per tick regime, to see whether
(b)/(c) order the large-tick B variants like the site did (site minus RT2: L3 -.0014, HP07wd -.0009, HP07 -.0008, HP03 -.0007,
hier160 -.0003, KD90 -.0001, wd.003 +.0001). args: cached q_ names."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
v2 = splits()['v2']; VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
y = np.asarray(VY[v2]).astype(np.float32); ms = np.asarray(VM[v2]).astype(np.float32); need = (np.arange(L) >= 99).astype(np.float32)
mu = (1 - ms) * need; ms = ms * need; ma = need[None].repeat(len(v2), 0)
reg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[v2][:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
print('V2 seqs', len(v2), 'per regime', np.bincount(reg).tolist(), '| scored share of required rows %.3f' % (ms.sum() / ma.sum()))
for n in sys.argv[1:]:
    f = f'/dev/shm/q_{n}.npz'
    if not os.path.exists(f): print(n, 'missing'); continue
    p = np.load(f)['v'][v2].astype(np.float32); out = []
    for g in range(4):
        s = reg == g
        out.append([score(y[s], p[s], m[s])[0] for m in (ms, mu, ma)])
    o = np.array(out)
    print(f'{n:12s} ' + ' | '.join(f'r{g} sc {o[g,0]:.4f} un {o[g,1]:.4f} all {o[g,2]:.4f}' for g in range(4)), flush=True)
