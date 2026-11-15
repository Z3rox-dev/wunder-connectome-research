"""Fixed CPU-only complementarity check. Run only after the parent's go-ahead.

No prediction generation, training, polling, hyperparameter search, or writes to
the original scored caches. Without --run this only prints the fixed design.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path('/workspace/cx')
OUT = ROOT / 'handoff/nov09_data'
SCORED = ROOT / 'handoff/nov09/results'
EVALUATOR = ROOT / 'handoff/nov09_pipeline/evaluate_precision.py'
PREFIXES = ('N9FP', 'N9UM', 'N9MASK', 'N9IL')
SEEDS = (300, 400, 500, 600)
MODELS = tuple(f'{prefix}_s{seed}' for prefix in PREFIXES for seed in SEEDS)
LEGACY = tuple(f'LE8T_s{seed}' for seed in (300, 400, 500, 600, 700, 800, 900, 1000))
VARIANTS = ('own', 'export')
sys.path.insert(0, str(EVALUATOR.parent))
import evaluate_precision as ep


def load_layout():
    with np.load(SCORED / 'valid_scored_layout.npz') as z:
        layout = {key: np.asarray(z[key]) for key in z.files}
    v1, v2 = ep.splits()
    assert np.array_equal(np.flatnonzero(layout['v1']), v1)
    assert np.array_equal(np.flatnonzero(layout['v2']), v2)
    with np.load(ROOT / 'handoff/nov09_eval/selection_features.npz') as z:
        excluded = np.asarray(z['te'])
    assert len(excluded) == 200 and len(np.unique(excluded)) == 200
    assert np.isin(excluded, v2).all()
    clean = layout['v2'].copy()
    clean[excluded] = False
    assert int(clean.sum()) == 737
    if 'v2_clean' in layout:
        assert np.array_equal(clean, layout['v2_clean'])
    layout['v2_clean'] = clean
    return layout, excluded


def bootstrap_slices(layout):
    return dict(all_valid=None, V2=layout['v2'], V2_clean737=layout['v2_clean'],
                **{f'r{r}': layout['regime'] == r for r in range(4)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Compute the fixed comparisons after explicit go-ahead.')
    args = parser.parse_args()
    design = dict(new_models=list(MODELS), legacy_models=list(LEGACY), variants=list(VARIANTS),
                  comparisons=['equal_weight_new16_vs_legacy8', 'equal_weight_all24_vs_legacy8'],
                  output=str(OUT / 'combined_final.json'), bootstrap_replicates=1000,
                  selection='No selection or tuning: all four families and all four seeds retained.')
    if not args.run:
        print(json.dumps(design, indent=2))
        return

    paths = {f'{name}.legacy': SCORED / f'{name}.legacy.scored.npy' for name in LEGACY}
    paths.update({f'{name}.{variant}': SCORED / f'{name}.{variant}.scored.npy'
                  for variant in VARIANTS for name in MODELS})
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Required scored predictions are missing; no polling or partial comparison: ' + ', '.join(missing))
    layout, excluded = load_layout()
    offsets = layout['offsets']
    y = np.load(SCORED / 'valid_scored_y.npy', mmap_mode='r')
    assert y.shape == (int(offsets[-1]), 2)
    arrays = {key: np.load(path, mmap_mode='r') for key, path in paths.items()}
    assert all(value.shape == y.shape for value in arrays.values())
    legacy = [arrays[f'{name}.legacy'] for name in LEGACY]
    baseline_moments = ep.moments(y, ep.mean_pred(legacy), offsets)
    baseline_metrics = ep.metrics(baseline_moments, layout)
    controls4 = {
        'first4_s300_s600': ep.metrics(ep.moments(y, ep.mean_pred(legacy[:4]), offsets), layout),
        'last4_s700_s1000': ep.metrics(ep.moments(y, ep.mean_pred(legacy[4:]), offsets), layout),
    }
    ensembles = {}
    for variant in VARIANTS:
        new = [arrays[f'{name}.{variant}'] for name in MODELS]
        ensembles[variant] = {}
        for name, members in [('new16', new), ('all24', new + legacy)]:
            # Equal weight per model: all24 gives new16 weight 2/3 and legacy8 1/3.
            prediction = ep.mean_pred(members)
            assert np.isfinite(prediction).all()
            mm = ep.moments(y, prediction, offsets)
            del prediction
            met = ep.metrics(mm, layout)
            delta = {key: value - baseline_metrics[key] for key, value in met.items()}
            ci = {tag: ep.bootstrap_delta(mm, baseline_moments, reps=1000, seed=9011, subset=subset)
                  for tag, subset in bootstrap_slices(layout).items()}
            precision = ('new members evaluated at their own configured precision; comparison baseline is historical BF16'
                         if variant == 'own' else
                         'new members evaluated in FP32; comparison baseline is historical BF16')
            if variant == 'export' and name == 'all24':
                precision = 'MIXED PRECISION ENSEMBLE: 16 new FP32 predictions plus 8 historical BF16 predictions'
            ensembles[variant][name] = dict(
                member_count=len(members), weight_per_member=1 / len(members),
                new_members=[f'{model}.{variant}' for model in MODELS],
                legacy_members=([f'{model}.legacy' for model in LEGACY] if name == 'all24' else []),
                precision_label=precision, metrics=met,
                vs_LE8T8=dict(delta_by_slice=delta, sequence_bootstrap=ci))
            print(json.dumps(dict(event='combined_result', variant=variant, ensemble=name,
                                  metrics=met, delta_vs_LE8T8=delta)), flush=True)
    report = dict(
        design=design, baseline=dict(name='LE8T8 historical BF16', metrics=baseline_metrics),
        homogeneous_legacy4_references=controls4, ensembles=ensembles,
        evaluator=str(EVALUATOR), evaluator_sha256=hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        sources={key: dict(path=str(path), bytes=path.stat().st_size, dtype=str(arrays[key].dtype))
                 for key, path in paths.items()},
        layout_source=str(SCORED / 'valid_scored_layout.npz'), rows=int(offsets[-1]),
        excluded_V2_ids_sha256=hashlib.sha256(excluded.astype(np.int64).tobytes()).hexdigest(),
        component_reports={prefix: str(SCORED / filename) for prefix, filename in zip(
            PREFIXES, ('fp32_final.json', 'unmix_final.json', 'mask_final.json', 'interleave_final.json'))},
        notes=[
            'Fixed complementarity check, not an equal-member-count comparison: new16 and all24 are compared with legacy8.',
            'No search over weights, subsets, families or seeds; every new model has equal weight.',
            'The separate homogeneous four-member family comparisons remain the relevant same-size screens; the combined result does not replace them.',
            'The two historical four-member references are included for context only; neither makes a 16-vs-8 or 24-vs-8 comparison equal-size.',
            'Historical checkpoints are not contemporary matched training controls, so this does not isolate a causal benefit of an individual change.',
            'All24 uses equal per-model weights: new families jointly contribute 2/3 and the historical baseline 1/3.',
            'Own and export are reported separately; export all24 is explicitly mixed FP32-new/BF16-historical, not an all-FP32 ensemble.',
            'Only scored rows >=99; targets and predictions clipped +/-2; float64 global weighted-correlation moments.',
            'Bootstrap resamples whole independent sequences with paired candidate/control draws, not training seeds.',
            'V1 selected checkpoints. clean737 excludes the 200 V2 mask-probe sequences but is not a historically untouched holdout.',
            'This is a local complementarity measurement, not a leaderboard result or a deployable package.',
            'CPU only; no original caches, evaluator, core code or experiment registries modified.',
        ])
    path = OUT / 'combined_final.json'
    tmp = path.with_suffix('.json.partial')
    tmp.write_text(json.dumps(report, indent=2) + '\n')
    tmp.replace(path)
    print('REPORT ' + str(path), flush=True)


if __name__ == '__main__':
    main()
