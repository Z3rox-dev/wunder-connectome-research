"""Attach causal window state (state of the 2000 rows before the current 1000-row block) and sequence-level cluster to the scored
valid rows of f4's state table (large tick), with model preds (forensic_base: 8 LE8T train-only)."""
import numpy as np, sys, os
os.chdir('/workspace/cx/eda2/f4_prevedibilita'); sys.path.insert(0, '.')
from common_f4 import load_valid, add_derived, wp, wp1
c = add_derived(load_valid()); os.chdir('/workspace/cx/eda2/f6_stati')
W = np.load('windows.npz'); bv = W['bv']; labv = W['labv']
pos = -np.ones(1873, int); pos[bv] = np.arange(len(bv))
big = c['reg'] == 3
row = c['row'].astype(int); seq = c['seqi']
j = row // 1000 - 2
st = np.full(len(row), -1)
ok = big & (j >= 0)
st[ok] = labv[pos[seq[ok]], np.minimum(j[ok], labv.shape[1] - 1)]
c['st'] = st
np.savez('rows_big.npz', **{k: v[big] for k, v in c.items()})
print('rows big', big.sum(), 'with causal state', ok.sum(), 'state counts', np.bincount(st[ok]))
