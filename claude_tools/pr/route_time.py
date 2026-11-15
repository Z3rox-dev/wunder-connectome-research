"""One-core time of the r3 side of a package per route: state code on (default) or off with hand-fixed pool weights.
Rows are fed as float32 rows of a C-contiguous array, exactly like the official scorer.
usage: route_time.py PKGDIR NROW CONFIG...     CONFIG = default | comma list of regime-3 pool weights of the nets of engine B"""
import numpy as np, sys, os, time, importlib.util
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
class DataPoint:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(self, a, b, c, d): self.seq_ix = a; self.step_in_seq = b; self.need_prediction = c; self.state = d
Z = np.load(os.environ.get('ZDATA', '/root/k/zdata_r3.npz')); X = Z['X']; reg = Z['reg']; seqs = Z['seqs']
sub = sys.argv[1]; N = int(sys.argv[2]); cfgs = sys.argv[3:]
i3 = [i for i in range(len(seqs)) if reg[i] == 3][:int(os.environ.get('NSEQ', '2'))]
spec = importlib.util.spec_from_file_location('s_pkg', os.path.join(sub, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
XS = [np.ascontiguousarray(X[i][:N], np.float32) for i in i3]
print('package', os.path.basename(sub.rstrip('/')), '| rows', N, '| r3 sequences', [int(seqs[i]) for i in i3], '| NO_VNNI', os.environ.get('WLOB_NO_VNNI'))
for c in cfgs:
    m = mod.PredictionModel(); Wf = m.B.wl.Wf
    if c != 'default':
        w = [float(v) for v in c.split(',')]; assert len(w) == len(Wf), (len(w), len(Wf))
        for i, W in enumerate(Wf): W[3] = w[i]
        m._pr = None
    tt = 0.0; rms = 0.0; fin = True; ends = []
    for j, i in enumerate(i3):
        x = XS[j]; P = np.zeros((N, 2), np.float32); t0 = time.perf_counter()
        for t in range(N):
            y = m.predict(DataPoint(int(seqs[i]), t, t >= 99, x[t]))
            if y is not None: P[t] = y
        tt += time.perf_counter() - t0; rms += float((P[99:] ** 2).mean()); fin = fin and bool(np.isfinite(P).all()); ends.append([round(float(W[3]), 6) for W in Wf])
    print('  %-22s %6.1f us/row | rms %.4f finite %s | pool weights at the end of each sequence %s' % (c, tt / (N * len(i3)) * 1e6, (rms / len(i3)) ** .5, fin, ends), flush=True)
