"""Generic paired comparison A vs B (label members) on ALL valid: python cmp_g.py PREFIX_A PREFIX_B SEED..."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.asarray(VY[:])
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); C = np.load(D + 'lt_cluster_valid.npy')
def get(n):
    f = f'/dev/shm/q_{n}.npz'
    if os.path.exists(f): return np.load(f)['v'].astype(np.float32)
    import common; common.PATH[0] = 'PATH' in n; cands = [f'runs/{n}_last.pt', f'runs/{n}.pt']; fn = [c for c in cands if os.path.exists(c)][0]
    ck = torch.load(fn, weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    v = predict(m, VX, np.arange(1873), bs=32); np.savez(f, v=v.astype(np.float16)); return v
cells = [('ALL', np.ones(1873, bool))] + [(f'r{k}', rv == k) for k in range(4)] + [(f'c{g}', C == g) for g in range(3)]
def sc(v): return [score(yv[s], v[s], VM[s])[0] for _, s in cells]
PA, PB = sys.argv[1], sys.argv[2]; seeds = sys.argv[3:]; A = {}; B = {}
print('                ' + ' '.join(f'{n:>8s}' for n, _ in cells))
for s in seeds:
    A[s] = get(f"{PA}_s{s}"); B[s] = get(f"{PB}_s{s}")
    a, b = sc(A[s]), sc(B[s]); print(f's{s} AUX-CTL    ' + ' '.join(f'{x - y:+8.4f}' for x, y in zip(a, b)), f'| CTL ALL {b[0]:.4f}', flush=True)
ea, eb = sum(A.values()) / len(A), sum(B.values()) / len(B); a, b = sc(ea), sc(eb)
print(f'ENS{len(seeds)} AUX       ' + ' '.join(f'{x:8.4f}' for x in a)); print(f'ENS{len(seeds)} CTL       ' + ' '.join(f'{x:8.4f}' for x in b))
print(f'ENS{len(seeds)} AUX-CTL   ' + ' '.join(f'{x - y:+8.4f}' for x, y in zip(a, b)))
