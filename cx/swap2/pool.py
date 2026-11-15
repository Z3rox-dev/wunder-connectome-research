"""All 4-member groups vs the pooled LE8T controls (8 seeds) on ALL valid: ensemble scores per cell. Caches: /dev/shm/q_* (main) and cache_s2/ (s2)."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); yv = np.asarray(VY[:]); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:])
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); C = np.load(D + 'lt_cluster_valid.npy')
cells = [('ALL', np.ones(1873, bool))] + [(f'r{k}', rv == k) for k in range(4)] + [(f'c{g}', C == g) for g in range(3)]
def get(n):
    for f in (f'/dev/shm/q_{n}.npz', f'/workspace/cx/cache_s2/q_{n}.npz'):
        if os.path.exists(f): return np.load(f)['v'].astype(np.float32)
    raise FileNotFoundError(n)
def ens(names): return sum(get(n) for n in names) / len(names)
def sc(v): return [score(yv[s], v[s], VM[s])[0] for _, s in cells]
G = {'LE8T 300-600 (main pool)': [f'LE8T_s{s}' for s in (300, 400, 500, 600)], 'LE8T 700-1000 (main pool)': [f'LE8T_s{s}' for s in (700, 800, 900, 1000)],
     'LE8PCTL 300-600 (s2 ctl)': [f'LE8PCTL_s{s}' for s in (300, 400, 500, 600)],
     'SW2 all reg (main)': [f'LE8SW2_s{s}' for s in (700, 800, 900, 1000)], 'SW2M r1r2 (main)': [f'LE8SW2M_s{s}' for s in (700, 800, 900, 1000)],
     'SW2S small (s2)': [f'LE8SW2S_s{s}' for s in (300, 400, 500, 600)], 'SW2M r1r2 (s2)': [f'LE8SW2M_s{s}' for s in (300, 400, 500, 600)]}
for extra in sys.argv[1:]:
    nm, pre, seeds = extra.split(':'); G[nm] = [f'{pre}_s{s}' for s in seeds.split(',')]
R = {}
for k, v in G.items():
    try: R[k] = sc(ens(v))
    except FileNotFoundError as e: print('missing', e); continue
ref = (np.array(R['LE8T 300-600 (main pool)']) + np.array(R['LE8T 700-1000 (main pool)'])) / 2
print(f'{"group (4 members)":30s}' + ''.join(f'{n:>9s}' for n, _ in cells))
print(f'{"mean of 2 LE8T groups":30s}' + ''.join(f'{x:9.4f}' for x in ref))
for k, v in R.items(): print(f'{k:30s}' + ''.join(f'{x - y:+9.4f}' for x, y in zip(v, ref)))
