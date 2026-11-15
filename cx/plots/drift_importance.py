"""Importance drift: permutation importance of input groups on TRAIN-HOLDOUT (same period as training) vs VALID (later period),
for a baseline student and a shared-encoder student. A group much more useful on holdout than on valid = relationship that does not
transfer across periods (candidate to neutralise). Same number of sequences per set, matched regime mix (valid resampled to holdout units)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); UV = np.load(D + 'valid_unit.npy')
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); UT = np.load(D + 'train_unit.npy'); sp = splits(); idh = sp['hold']
rng = np.random.default_rng(0); N = 240
hsel = rng.choice(idh, N, replace=False)
# valid sequences matched to the holdout regime mix
vsel = []
for u in UT[hsel]:
    cand = np.flatnonzero(np.abs(UV - u) < 0.03); vsel.append(rng.choice(cand))
vsel = np.array(vsel)
G = [('i0 px', list(range(0, 22))), ('i0 vol', list(range(22, 44))), ('i0 trades', list(range(44, 52))), ('i1 all', list(range(52, 104))),
     ('a0 a1 a4', [104, 105, 108]), ('a2 a3', [106, 107]), ('a5', [109]), ('a6', [110]), ('a7', [111])]
def run(name):
    ck = torch.load(f'/workspace/cx/runs/{name}.pt', weights_only=False); model = Net(ck['dscale'], **ck['cfg']).cuda().eval(); model.load_state_dict(ck['sd'])
    res = {}
    for tag, XX, YY, idx, mk in (('holdout', X, Y, hsel, lambda i: np.asarray(PM[i]).astype(np.float32)), ('valid', VX, VY, vsel, lambda i: VM[i])):
        x = np.asarray(XX[idx], dtype=np.float32); y = np.asarray(YY[idx]); m = mk(idx)
        base = score(y, predict(model, x, np.arange(len(idx)), bs=24), m)[0]; drops = []
        for nm, cols in G:
            xs = x.copy(); xs[:, :, cols] = np.roll(x[:, :, cols], 1, axis=0)
            drops.append(base - score(y, predict(model, xs, np.arange(len(idx)), bs=24), m)[0])
        res[tag] = (base, drops)
    print(f'== {name}: base holdout {res["holdout"][0]:.4f} valid {res["valid"][0]:.4f}')
    for k, (nm, _) in enumerate(G):
        h, v = res['holdout'][1][k], res['valid'][1][k]
        print(f'  {nm:10s} drop holdout {h:.4f}  valid {v:.4f}  ratio v/h {v / h if h > 1e-4 else float("nan"):.2f}', flush=True)
for n in sys.argv[1:]: run(n)
