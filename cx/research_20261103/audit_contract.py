#!/usr/bin/env python3
"""Read-only dataset/scorer audit and streaming package smoke benchmark.

Outputs only to --output. These scores are *in-sample diagnostics*, never OOS
evidence: both production packages have trained on validation. No GPU required.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NT"):
    os.environ[key] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/workspace/cx')
KIT = Path('/workspace/wnn_connectome_starterpack')
sys.path.insert(0, str(KIT))
import utils


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_package(path):
    spec = importlib.util.spec_from_file_location('audit_' + path.name, path / 'solution.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def play(model, features, seq, stop=None):
    n = len(features) if stop is None else stop
    predictions = np.full((n, 2), np.nan, np.float32)
    for step in range(n):
        out = model.predict(utils.DataPoint(seq, step, step >= utils.WARMUP, features[step]))
        if step < utils.WARMUP:
            assert out is None, 'warm-up must return None'
        else:
            arr = np.asarray(out)
            assert arr.shape == (2,), 'incorrect prediction shape'
            predictions[step] = arr
    assert np.isfinite(predictions[utils.WARMUP:]).all()
    return predictions


def package_snapshot(path):
    return {name: digest(path / name) for name in ('solution.py', 'weights.npz', 'mgu16x.c', 'mgu16x_avx2.so')
            if (path / name).exists()}


def audit(args):
    out = {'purpose': 'contract checks and small-sample local runtime; no generalization claim',
           'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'python': platform.python_version(), 'numpy': np.__version__,
           'official_sources': ['https://wundernn.io/connectome/docs/data_overview',
                                'https://wundernn.io/connectome/docs/faq'],
           'source_sha256': {str(p): digest(p) for p in
                            [ROOT / 'common.py', KIT / 'utils.py', Path(__file__)]}}
    if hasattr(os, 'sched_getaffinity'):
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {available[-1]})
        out['cpu_affinity'] = sorted(os.sched_getaffinity(0))
    arrays = {}
    for name in ('train_x', 'train_y', 'train_pm', 'valid_x', 'valid_y', 'valid_m'):
        path = ROOT / 'data' / (name + '.npy')
        arr = np.load(path, mmap_mode='r')
        arrays[name] = {'shape': list(arr.shape), 'dtype': str(arr.dtype), 'bytes': path.stat().st_size}
    out['arrays'] = arrays
    sys.path.insert(0, str(ROOT))
    from common import splits, score
    split = splits()
    out['splits'] = {name: {'count': len(ids), 'sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
                          'first_10_array_indices': ids[:10].tolist()} for name, ids in split.items()}
    assert len(np.intersect1d(split['v1'], split['v2'])) == 0
    assert np.array_equal(np.sort(np.r_[split['v1'], split['v2']]), np.arange(arrays['valid_x']['shape'][0]))
    out['split_semantics'] = 'RandomState(0), train permutation then valid permutation; not chronological'
    reg = np.argmin(abs(np.load(ROOT / 'data/valid_unit.npy')[:, None] -
                       np.array([.125, .241, .469, .657])[None]), axis=1)
    out['valid_regime_counts'] = np.bincount(reg, minlength=4).tolist()
    ids = np.array([int(s) for r in range(4) for s in np.flatnonzero(reg == r)[:args.per_regime]])
    pf = pq.ParquetFile(KIT / 'datasets/valid.parquet')
    blocks = []
    for index in ids:
        table = pf.read_row_group(int(index), use_threads=False)
        seq, need = utils.validate_sequence(table)
        x = np.column_stack([table[c].to_numpy() for c in utils.FEATURE_COLUMNS]).astype(np.float32)
        y = np.column_stack([table[c].to_numpy() for c in utils.TARGET_COLUMNS]).astype(np.float32)
        mask = table['is_scored'].to_numpy().astype(bool) & need
        assert np.array_equal(mask, np.load(ROOT / 'data/valid_m.npy', mmap_mode='r')[index])
        assert np.array_equal(y, np.load(ROOT / 'data/valid_y.npy', mmap_mode='r')[index])
        assert seq == int(np.load(ROOT / 'data/valid_seq.npy', mmap_mode='r')[index])
        blocks.append((index, seq, x, y, mask))
    input_hashes = [hashlib.sha256(b[2].tobytes()).hexdigest() for b in blocks]
    out['sample_indices'] = ids.tolist()
    out['sample_regimes'] = reg[ids].tolist()
    out['packages'] = {}
    for package_name in args.packages:
        path = ROOT / 'sub' / package_name
        before = package_snapshot(path)
        module = load_package(path)
        t0 = time.perf_counter()
        model = module.PredictionModel()
        init_s = time.perf_counter() - t0
        z = np.load(path / 'weights.npz')
        dims = {tag: z[tag + '_dims'].tolist() for tag in ('a', 'b')}
        z.close()
        timings = []
        scores = []
        stored = None
        for repeat in range(args.repeats):
            # A new replay is a new dataset; the interface resets on seq_ix
            # changes, so repeating the final ID immediately is not a new block.
            if repeat:
                model = module.PredictionModel()
            predictions = []
            seconds = []
            acc = utils.GlobalAccumulator()
            # Reverse order on alternate passes to expose stale state/routing.
            order = list(range(len(blocks)))
            if repeat % 2:
                order.reverse()
            per_index = {}
            for b in order:
                index, seq, x, y, mask = blocks[b]
                t0 = time.perf_counter()
                p = play(model, x, seq)
                seconds.append((b, time.perf_counter() - t0))
                acc.add(y, p, mask)
                per_index[b] = p
            predictions = np.stack([per_index[b] for b in range(len(blocks))])
            if stored is not None:
                np.testing.assert_array_equal(predictions[:, utils.WARMUP:], stored[:, utils.WARMUP:])
            stored = predictions
            scores.append(acc.result())
            timings.append([{'index': int(blocks[b][0]), 'regime': int(reg[blocks[b][0]]),
                             'microseconds_per_row': sec / utils.SEQUENCE_LENGTH * 1e6}
                            for b, sec in seconds])
        y = np.stack([b[3] for b in blocks]); mask = np.stack([b[4] for b in blocks])
        local, local_targets = score(y, stored, mask)
        direct = [utils.weighted_pearson(y[..., k][mask], stored[..., k][mask]) for k in (0, 1)]
        np.testing.assert_allclose(local_targets, direct, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(direct, [scores[-1]['t0'], scores[-1]['t1']], atol=1e-12, rtol=1e-12)
        # Compare fresh A with A after B: reset must discard every recurrent,
        # normalization, routing and calibration state from the previous sequence.
        fresh = module.PredictionModel()
        a, b = blocks[0], blocks[-1]
        first = play(fresh, a[2], a[1], 512)
        play(fresh, b[2], b[1], 512)
        replay = play(fresh, a[2], a[1], 512)
        np.testing.assert_array_equal(first[99:], replay[99:])
        assert input_hashes == [hashlib.sha256(b[2].tobytes()).hexdigest() for b in blocks]
        assert package_snapshot(path) == before, 'source/weights changed during audit'
        by_regime = {str(r): float(np.median([t['microseconds_per_row'] for run in timings
                                            for t in run if t['regime'] == r])) for r in range(4)}
        proportion = np.bincount(reg, minlength=4) / len(reg)
        representative = float(sum(proportion[r] * by_regime[str(r)] for r in range(4)))
        out['packages'][package_name] = {
            'sha256': before, 'dimensions': dims, 'initialization_seconds': init_s,
            'checks': {'warmup_none': True, 'output_shape_and_finite': True,
                       'sequence_reset_replay_exact': True, 'all_sample_inputs_unchanged': True,
                       'scorer_parity_atol_1e-12': True,
                       'reversed_sequence_order_exact': args.repeats > 1},
            'diagnostic_in_sample_score': scores[-1], 'common_score': local,
            'timings': timings, 'median_us_by_regime': by_regime,
            'validation_mix_us_per_row': representative,
            'local_39_4M_rows_minutes_excluding_io': representative * 39.4 / 60,
            'timing_limitations': 'Python callback + shape/copy checks; excludes parquet I/O and startup. '
                                  'Small sample, occupied host, local CPU only; not a server deadline guarantee.',
            'parity_scope': 'Scorer parity only; does not certify every specialized C readout against PyTorch.'}
        print(json.dumps({'package': package_name, 'checks': 'PASS', 'us_per_row': representative,
                          'local_minutes': representative * 39.4 / 60}), flush=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + '\n')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packages', nargs='+', default=['RT52', 'RT72_SUPER'])
    parser.add_argument('--per-regime', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--output', default=str(Path(__file__).with_name('contract_results.json')))
    args = parser.parse_args()
    if args.per_regime < 1 or args.repeats < 1:
        parser.error('per-regime and repeats must be positive')
    audit(args)
