"""Exactness test of the state-dependent r3 readout: the routed package must reproduce, row by row, the fixed-readout reference package that matches the readout chosen at each stage.
usage: prtest.py ROUTED_DIR REF_VALID_DIR REF_TRAIN_DIR     (reference packages built with the 'valid' and the 'train' readout)"""
import numpy as np, sys, os, importlib.util, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
class DataPoint:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(self, a, b, c, d): self.seq_ix = a; self.step_in_seq = b; self.need_prediction = c; self.state = d
Z = np.load(os.path.dirname(os.path.abspath(__file__)) + '/zdata.npz'); X = Z['X']; reg = Z['reg']; seqs = Z['seqs']; N = int(os.environ.get('NROW', '20000'))
def run(sub, log=False):
    spec = importlib.util.spec_from_file_location('s_' + os.path.basename(sub.rstrip('/')), os.path.join(sub, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); m = mod.PredictionModel()
    if log: m._pr_log = []
    P = np.zeros((len(seqs), N, 2), np.float32); t0 = time.perf_counter()
    for i, s in enumerate(seqs):
        x = X[i]
        for t in range(N):
            y = m.predict(DataPoint(int(s), t, t >= 99, x[t]))
            if y is not None: P[i, t] = y
    return P, (m._pr_log if log else None), time.perf_counter() - t0, m
PR, LOG, tr, m = run(sys.argv[1], True); PV, _, tv, _ = run(sys.argv[2]); PT, _, tt, _ = run(sys.argv[3])
ro = m._pr['ro']; ns = m._pr['n']; print('sequences', len(seqs), 'regimes', reg.tolist(), '| readout train/valid', ro, '| time routed %.1fs  references %.1fs %.1fs' % (tr, tv, tt))
worst = 0.0; nlog = 0
for i, s in enumerate(seqs):
    if reg[i] != 3:
        d = max(float(np.abs(PR[i] - PV[i]).max()), float(np.abs(PR[i] - PT[i]).max())); worst = max(worst, d); print(f'seq {int(s)} r{int(reg[i])}: identical to both references: max diff {d:.2e}'); continue
    lg = [e for e in LOG if e[0] == int(s)]; nlog += len(lg); edges = [e[1] for e in lg] + [N]; line = f'seq {int(s)} r3:'
    assert [e[1] for e in lg] == [n for n in ns if n <= N], (lg, ns)
    for (sq, n0, logit, w), n1 in zip(lg, edges[1:]):
        ref = PV[i] if abs(w - ro[1]) < 1e-6 else PT[i]; oth = PT[i] if abs(w - ro[1]) < 1e-6 else PV[i]
        d = float(np.abs(PR[i, n0:n1] - ref[n0:n1]).max()); do = float(np.abs(PR[i, n0:n1] - oth[n0:n1]).max()); worst = max(worst, d)
        line += f' [{n0},{n1}) logit {logit:+.2f} -> w15 {w:.2f}: diff to its reference {d:.1e} (to the other {do:.2f})'
    print(line)
print('finite', bool(np.isfinite(PR).all()), '| worst difference to the matching reference %.3e' % worst, '| stage decisions logged', nlog, '| PRTEST', 'OK' if worst < 1e-6 else 'FAIL')
