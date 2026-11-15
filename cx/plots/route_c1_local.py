"""LOCAL end-to-end check of sub-market routing (make_csub9 package built from V1-trained analogs): run the package's PredictionModel row by row
on all V2 large-tick sequences (out of sample for these models), once as built (routed) and once with the c1 switch disabled (B only).
usage: python plots/route_c1_local.py <pkg_dir>"""
import sys, os, importlib.util, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
pkg = sys.argv[1]
spec = importlib.util.spec_from_file_location('solution', os.path.join(pkg, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
VX = np.load(D + 'valid_x.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); Cl = np.load(D + 'lt_cluster_valid.npy'); v2 = splits()['v2']; big = v2[np.abs(U[v2] - 0.657) < 0.03]
class DP: pass
def run(switch):
    m = mod.PredictionModel(); P = np.zeros((len(big), L, 2), np.float32); subs = []
    if not switch: m._probe = lambda: False
    for j, i in enumerate(big):
        x = np.asarray(VX[i], np.float32)
        for t in range(L):
            d = DP(); d.seq_ix = int(i); d.step_in_seq = t; d.need_prediction = t >= 99; d.state = x[t]
            y = m.predict(d)
            if y is not None: P[j, t] = y
        subs.append(bool(m.sub))
    return P, np.array(subs)
y = np.asarray(VY[big], np.float32); mm = np.asarray(VM[big], np.float32) * (np.arange(L) >= 99)
PR, S = run(True); c1 = Cl[big] == 1
print(f'V2 large-tick seqs {len(big)} | switched {S.sum()} | true c1 {c1.sum()} | agreement {(S == c1).mean():.3f}', flush=True)
PB, _ = run(False)
print(f'large tick: B only {score(y, PB, mm)[0]:.4f} | routed {score(y, PR, mm)[0]:.4f}')
print(f'non-c1 seqs: B only {score(y[~c1], PB[~c1], mm[~c1])[0]:.4f} | routed {score(y[~c1], PR[~c1], mm[~c1])[0]:.4f}')
