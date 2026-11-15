"""Does every r3 net of the package contribute?  Runs one r3 sequence with the state code off and hand-fixed pool weights.  usage: deadnet.py PACKAGE_DIR [NROW]"""
import numpy as np, sys, os, importlib.util
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
class DataPoint:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(self, a, b, c, d): self.seq_ix = a; self.step_in_seq = b; self.need_prediction = c; self.state = d
Z = np.load(os.environ.get('ZDATA', '/root/k/zdata_r3.npz')); X = Z['X']; reg = Z['reg']; seqs = Z['seqs']; N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
i3 = [i for i in range(len(seqs)) if reg[i] == 3][:2]
sub = sys.argv[1]; spec = importlib.util.spec_from_file_location('s_pkg', os.path.join(sub, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
def run(w, ro=None):
    m = mod.PredictionModel(); nb = len(m.B.wl.Wf)
    if w is not None:
        for i, W in enumerate(m.B.wl.Wf):
            W[3] = w[i]
            if ro is not None: W[7] = ro
        m._pr = None
    out = []
    for i in i3:
        P = np.zeros((N, 2), np.float32)
        for t in range(N):
            y = m.predict(DataPoint(int(seqs[i]), t, t >= 99, X[i][t]))
            if y is not None: P[t] = y
        out.append(P)
    return np.stack(out), nb, [float(W[3]) for W in m.B.wl.Wf], [float(W[7]) for W in m.B.wl.Wf]
P0, nb, w0, r0 = run(None)
print('package', sub, '| r3 nets', nb, '| default pool weights', w0, 'readouts', r0, '| sequences', [int(seqs[i]) for i in i3])
print('  default run (state code on): rms %.4f' % float(np.sqrt((P0[:, 99:] ** 2).mean())))
E = np.eye(nb)
S = []
for k in range(nb):
    Pk, _, wk, _ = run(E[k].tolist(), 0.68); S.append(Pk); print('  only net %d (weights %s, readout .68): rms %.4f  finite %s' % (k, wk, float(np.sqrt((Pk[:, 99:] ** 2).mean())), bool(np.isfinite(Pk).all())))
for a in range(nb):
    for b in range(a + 1, nb):
        c = np.corrcoef(S[a][:, 99:].ravel(), S[b][:, 99:].ravel())[0, 1]; print('  corr net %d vs net %d: %.4f' % (a, b, c))
if nb == 3:
    Pt, _, _, _ = run([0.45, 0.0, 0.55], 0.68); mix = 0.45 * S[0] + 0.55 * S[2]
    print('  weights [.45, 0, .55]: rms %.4f | max diff to .45*net0 + .55*net2: %.2e | max diff to .45*net0 alone: %.2e' % (float(np.sqrt((Pt[:, 99:] ** 2).mean())), float(np.abs(Pt - mix).max()), float(np.abs(Pt - 0.45 * S[0]).max())))
