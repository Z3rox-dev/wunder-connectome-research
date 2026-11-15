"""Official step-by-step scoring WITHOUT a temporary parquet: same calls as utils.ScorerStepByStep.score (DataPoint, validate_sequence, GlobalAccumulator) on a subset of row groups read
directly from valid.parquet.  usage: chk_nofile.py SUBDIR N STEP OFFSET OUTNPZ  -> prints score, per-regime score, us/row; saves scored-row predictions for cross-package comparison."""
import sys, os, time, importlib.util, numpy as np, pyarrow.parquet as pq
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
SP = '/workspace/wnn_connectome_starterpack'; sys.path.insert(0, SP); import utils
from utils import DataPoint, FEATURE_COLUMNS, TARGET_COLUMNS, SEQUENCE_LENGTH
sub, n, step, off, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
pf = pq.ParquetFile(SP + '/datasets/valid.parquet'); groups = list(range(off, off + n * step, step))
spec = importlib.util.spec_from_file_location('solution', os.path.join(sub, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
t_init = time.perf_counter(); model = mod.PredictionModel(); t_init = time.perf_counter() - t_init
acc = utils.GlobalAccumulator(); U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
Y = []; P = []; R = []; tpred = 0.0
for g in groups:
    table = pf.read_row_group(g, use_threads=False); seq, need = utils.validate_sequence(table)
    feats = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32); tg = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
    pr = np.full((SEQUENCE_LENGTH, 2), np.nan, np.float32); t0 = time.perf_counter()
    for st in range(SEQUENCE_LENGTH):
        v = model.predict(DataPoint(seq, st, bool(need[st]), feats[st]))
        if not need[st]: assert v is None
        else:
            v = np.asarray(v, np.float32); assert v.shape == (2,) and np.isfinite(v).all(); pr[st] = v
    tpred += time.perf_counter() - t0
    m = table['is_scored'].to_numpy().astype(bool) & need; acc.add(tg, pr, m); Y.append(tg[m]); P.append(pr[m]); R.append(np.full(m.sum(), rv[g]))
res = acc.result(); Y = np.concatenate(Y); P = np.concatenate(P); R = np.concatenate(R)
per = {r: round(float(np.mean([utils.weighted_pearson(Y[R == r, t], P[R == r, t]) for t in (0, 1)])), 5) for r in range(4) if (R == r).any()}
print({k: res[k] for k in ('t0', 't1', 'weighted_pearson', 'selected_rows')}, 'per regime', per, 'seqs', len(groups), f'| init {t_init:.1f}s | predict us/row {tpred / (len(groups) * SEQUENCE_LENGTH) * 1e6:.1f}', flush=True)
np.savez(out, Y=Y, P=P, R=R, groups=np.array(groups))
