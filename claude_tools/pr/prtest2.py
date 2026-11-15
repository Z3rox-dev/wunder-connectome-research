"""Exactness test of the state router (readout + net choice by state) on regime 3: the routed package must reproduce, row by row, a run of the SAME package with the state code
switched off and the weights fixed by hand to the configuration chosen at each stage (4 reference runs: state train / valid x standby net still running / switched off).
usage: prtest2.py PACKAGE_DIR      (env NROW = rows per sequence, default 20000; NSEQ = max number of sequences)"""
import numpy as np, sys, os, importlib.util, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
class DataPoint:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(self, a, b, c, d): self.seq_ix = a; self.step_in_seq = b; self.need_prediction = c; self.state = d
Z = np.load(os.environ.get('ZDATA', os.path.dirname(os.path.abspath(__file__)) + '/zdata.npz')); X = Z['X']; reg = Z['reg']; seqs = Z['seqs']; N = int(os.environ.get('NROW', '20000'))
ns_ = int(os.environ.get('NSEQ', '999')); X = X[:ns_]; reg = reg[:ns_]; seqs = seqs[:ns_]
sub = sys.argv[1]; spec = importlib.util.spec_from_file_location('s_pkg', os.path.join(sub, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
def run(cfg=None, only=None):
    m = mod.PredictionModel(); P = np.zeros((len(seqs), N, 2), np.float32); assert m._pr is not None; has_mw = getattr(m, '_pr_mw', None) is not None
    if cfg is None: m._pr_log = []
    else:
        st, final = cfg; ro = m._pr['ro']
        for i, W in enumerate(m.B.wl.Wf):
            W[7] = ro[st]
            if has_mw:
                mw = m._pr_mw; t = float(mw[st, i])
                if t <= 0.0 and not final and (mw[0, i] > 0.0 or mw[1, i] > 0.0): t = m._pr_eps
                W[3] = t
        m._pr = None                       # state code off: the weights set above stay for the whole run
    t0 = time.perf_counter()
    for i, s in enumerate(seqs):
        if only is not None and not only[i]: continue
        x = X[i]
        for t in range(N):
            y = m.predict(DataPoint(int(s), t, t >= 99, x[t]))
            if y is not None: P[i, t] = y
    return P, m, time.perf_counter() - t0
PR, m, tr = run(); LOG = m._pr_log; ro = m._pr['ro']; ns = m._pr['n']; HASMW = getattr(m, '_pr_mw', None) is not None; nk = m._pr_nk if HASMW else len(ns); r3 = (reg == 3)
REF = {}; tref = []
for st in (0, 1):
    for final in (False, True):
        if not HASMW and not final: REF[(st, final)] = None; tref.append(0.0); continue
        REF[(st, final)], _, t_ = run((st, final), only=(r3 if (st, final) != (1, True) else None)); tref.append(t_)
rows3 = int(r3.sum()) * N; rows = len(seqs) * N
print('sequences', len(seqs), 'regimes', reg.tolist(), '| readout train/valid', ro, '| pool', (m._pr_mw.tolist() if HASMW else 'fixed (readout only)'), '| net stages', nk)
print('time: routed %.1fs = %.1f us/row | package default weights, state code off (all sequences) %.1fs = %.1f us/row' % (tr, 1e6 * tr / rows, tref[3], 1e6 * tref[3] / rows))
worst = 0.0; nlog = 0; nsw = 0
for i, s in enumerate(seqs):
    if reg[i] != 3:
        d = float(np.abs(PR[i] - REF[(1, True)][i]).max()); worst = max(worst, d); print(f'seq {int(s)} r{int(reg[i])}: identical to the package without state code: max diff {d:.2e}'); continue
    lg = [e for e in LOG if e[0] == int(s)]; nlog += len(lg); edges = [e[1] for e in lg] + [N]; line = f'seq {int(s)} r3:'
    assert [e[1] for e in lg] == [n for n in ns if n <= N], (lg, ns); states = [1 if abs(e[3] - ro[1]) < 1e-6 else 0 for e in lg]
    for k, ((sq, n0, logit, w), n1) in enumerate(zip(lg, edges[1:])):
        st = states[k]; stn = states[min(k, nk - 1)]; final = (k >= nk - 1) or not HASMW     # net state: follows the readout state up to the last net stage, then frozen
        if st == stn: ref = REF[(st, final)][i]
        else: ref = None                                           # readout and net disagree (only possible after the last net stage): not covered by the 4 references
        if ref is None: line += f' [{n0},{n1}) logit {logit:+.2f} readout {st} net {stn}: (mixed, skipped)'; continue
        d = float(np.abs(PR[i, n0:n1] - ref[n0:n1]).max()); do = float(np.abs(PR[i, n0:n1] - REF[(1 - st, final)][i][n0:n1]).max()); worst = max(worst, d)
        line += f' [{n0},{n1}) logit {logit:+.2f} -> {"valid" if st else "train"}: diff {d:.1e} (other {do:.2f})'
    nsw += int(len(set(states)) > 1); print(line)
print('finite', bool(np.isfinite(PR).all()), '| worst difference to the matching reference %.3e' % worst, '| stage decisions logged', nlog, '| r3 sequences that changed state', nsw, '| PRTEST2', 'OK' if worst < 1e-6 else 'FAIL')
