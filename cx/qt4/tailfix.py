"""Re-run the tail fit (relative window search) on all regimes using vrefit_out.npz (r2 with the corrected unit is refitted in build_qtd_v2)."""
import numpy as np, sys
sys.argv = ['vr_lib']; exec(open('/workspace/cx/qt4/vr_lib.py').read())
o = np.load('/workspace/cx/qt4/vrefit_out.npz'); Q = o['Q'].copy(); A2[0] = o['A0'].copy(); A2[1] = o['A1'].copy()
for R in (0, 1, 3):
    D = load(R, 20, 5); q = tail_fit(Q[R], D, R)
