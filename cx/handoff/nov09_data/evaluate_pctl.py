"""Read-only CPU comparison of cached PCTL controls with the legacy LE8T pool."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path('/workspace/cx')
OUT = ROOT / 'handoff/nov09_data'
RESULTS = ROOT / 'handoff/nov09/results'
EVALUATOR = ROOT / 'handoff/nov09_pipeline/evaluate_precision.py'
sys.path.insert(0, str(EVALUATOR.parent))
import evaluate_precision as ep

with np.load(RESULTS / 'valid_scored_layout.npz') as z:
    layout = {k: np.asarray(z[k]) for k in z.files}
offsets = layout['offsets']
y = np.load(RESULTS / 'valid_scored_y.npy', mmap_mode='r')
mask = np.load(ROOT / 'data/valid_m.npy', mmap_mode='r')
assert np.array_equal(offsets, np.r_[0, np.cumsum(np.count_nonzero(mask[:, 99:], axis=1))])
v1, v2 = ep.splits()
assert np.array_equal(np.flatnonzero(layout['v1']), v1)
assert np.array_equal(np.flatnonzero(layout['v2']), v2)
with np.load(ROOT / 'handoff/nov09_eval/selection_features.npz') as z:
    excluded = np.asarray(z['te'])
clean = layout['v2'].copy()
clean[excluded] = False
assert int(clean.sum()) == 737
if 'v2_clean' in layout:
    assert np.array_equal(clean, layout['v2_clean'])
layout['v2_clean'] = clean

sources = []
individual = {}
mean = np.zeros(y.shape, np.float32)
for seed in (300, 400, 500, 600):
    path = ROOT / f'cache_s2/q_LE8PCTL_s{seed}.npz'
    with np.load(path) as z:
        p = z['v']
    assert p.shape == (1873, 20000, 2) and p.dtype == np.float16
    q = np.empty(y.shape, np.float16)
    for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        q[lo:hi] = p[i, 99:][np.asarray(mask[i, 99:], dtype=bool)]
    del p
    mean += q
    individual[f'LE8PCTL_s{seed}'] = ep.metrics(ep.moments(y, q, offsets), layout)
    sources.append(dict(path=str(path), size_bytes=path.stat().st_size,
                        key='v', dtype='float16', shape=[1873, 20000, 2]))
    del q
    print('read', seed, flush=True)
mean /= 4
pred_path = OUT / 'LE8PCTL_ensemble4.legacy.scored.npy'
np.save(pred_path, mean)
mm = ep.moments(y, mean, offsets)
met = ep.metrics(mm, layout)

base = [np.load(RESULTS / f'LE8T_s{s}.legacy.scored.npy', mmap_mode='r') for s in ep.SEEDS]
controls = {}
comparison = {}
for name, members in [('LE8T8', base), ('LE8T4_s300_s600', base[:4]), ('LE8T4_s700_s1000', base[4:])]:
    bm = ep.moments(y, ep.mean_pred(members), offsets)
    controls[name] = ep.metrics(bm, layout)
    comparison[name] = dict(delta_by_slice={k: v - controls[name][k] for k, v in met.items()})
    if name == 'LE8T8':
        for tag, subset in [('all_valid', None), ('V2', layout['v2']), ('V2_clean737', clean)]:
            comparison[name][tag] = ep.bootstrap_delta(mm, bm, reps=1000, subset=subset)

report = dict(
    role='Supplementary historical control; never a replacement for the eight-member LE8T reference.',
    ensemble=dict(members=list(individual), metrics=met, scored_predictions=str(pred_path)),
    individual=individual, baseline=controls, comparison=comparison,
    sources=sources, evaluator=str(EVALUATOR), evaluator_sha256=hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
    layout_source=str(RESULTS / 'valid_scored_layout.npz'), rows=int(offsets[-1]),
    excluded_V2_ids_sha256=hashlib.sha256(excluded.astype(np.int64).tobytes()).hexdigest(),
    notes=[
        'CPU only; imported and reused evaluate_precision.moments, metrics, mean_pred and bootstrap_delta.',
        'Only scored rows >=99, target and prediction clipping +/-2, float64 global metric moments.',
        'Four historical graph1/fast1/compile1 KD0 controls, recipe job_p2.sh:4-7; original caches unmodified.',
        'PCTL controls were historically weaker than the LE8T reference; using them alone can inflate gains.',
        'Prediction caches preserve historical BF16 evaluation and float16 storage.',
        'Bootstrap resamples sequences and does not include training-seed uncertainty.',
        'The 200 V2 probe sequences are excluded from the same clean737 subset used by the Nov9 evaluator.',
    ])
path = OUT / 'pctl_control_report.json'
path.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(dict(report=str(path), metrics=met, delta_vs_LE8T8=comparison['LE8T8']['delta_by_slice']), indent=2), flush=True)
