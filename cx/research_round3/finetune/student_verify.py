"""CPU-only verification of the locked student endpoint; no new inference."""
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'student_transfer'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correlation(a):
    # Independent normalized-moment formulation of weighted Pearson.
    total = np.sum(a, axis=0)
    mass, ey, ep, eyy, epp, eyp = (total / total[:, :1]).T
    assert np.all(mass == 1)
    return (eyp - ey * ep) / np.sqrt((eyy - ey**2) * (epp - ep**2))


def main():
    torch.set_num_threads(1)
    result = json.loads((OUT / 'v2_results.json').read_text())
    lock = json.loads((OUT / 'evaluation_lock.json').read_text())
    protocol = json.loads((HERE / 'student_transfer_protocol.json').read_text())
    migration = json.loads((HERE / 'student_runtime_migration.json').read_text())
    assert result['evaluation_lock_sha256'] == sha(OUT / 'evaluation_lock.json')
    assert lock['training_protocol_sha256'] == sha(HERE / 'student_transfer_protocol.json')
    assert lock['common_sha256'] == sha(lock['common_path'])
    assert lock['evaluator_runtime_sha256'] == sha(lock['evaluator_runtime_path'])
    assert lock['script_sha256'] == sha(HERE / 'student_evaluate.py')
    assert lock['classifier_sha256'] == sha(lock['classifier'])
    assert lock['runtime_migration_manifest_sha256'] == sha(HERE / 'student_runtime_migration.json')
    for old, expected in protocol['source_hashes'].items():
        actual = migration['frozen_common'] if old == '/workspace/cx/common.py' else old
        assert sha(actual) == expected, actual
    for row in migration['files']:
        for kind in ['original', 'runtime', 'diff']:
            assert sha(row[kind]) == row[kind + '_sha256']

    cache = np.load(OUT / 'v2_moments.npz')
    rng = np.random.RandomState(0)
    rng.permutation(10607)
    permutation = rng.permutation(1873)
    fit = np.sort(permutation[:936])
    held = np.sort(permutation[936:])
    assert np.array_equal(cache['ids'], held)
    assert protocol['fit_indices'] == fit.tolist()
    assert not set(fit) & set(held)
    mask = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
    rows = sum(int(mask[int(i), 99:].sum()) for i in held)
    assert rows == result['scored_rows'] == 1759996
    assert len(held) == result['sequences'] == 937

    error = 0.0
    for name, record in result['scores'].items():
        a = cache[name]
        assert a.shape == (937, 2, 6) and np.isfinite(a).all()
        predicted = correlation(a)
        error = max(error, float(np.max(np.abs(predicted - record['targets']))))
        error = max(error, abs(float(predicted.mean()) - record['mean']))
        for regime in range(4):
            choose = cache['regime'] == regime
            rec = result['by_regime'][str(regime)]
            assert int(choose.sum()) == rec['sequences']
            error = max(error, abs(float(correlation(a[choose]).mean()) - rec['scores'][name]))
    assert error < 1e-12

    checkpoints = {}
    originals = {}
    for seed in lock['source_seeds']:
        rec = lock['models_frozen'][f'original_{seed}']
        originals[seed] = torch.load(rec['path'], map_location='cpu', weights_only=False)
    for name, rec in lock['models_frozen'].items():
        assert sha(rec['path']) == rec['sha256']
        ck = torch.load(rec['path'], map_location='cpu', weights_only=False)
        source = originals[int(name.rsplit('_', 1)[1])]
        assert ck['cfg'] == source['cfg']
        assert np.array_equal(np.asarray(ck['dscale']), np.asarray(source['dscale']))
        assert all(torch.isfinite(x).all() for x in ck['sd'].values())
        assert {k: tuple(v.shape) for k, v in ck['sd'].items()} == {k: tuple(v.shape) for k, v in source['sd'].items()}
        for k in ['m1', 'm0']:
            assert torch.equal(ck['sd'][k], source['sd'][k])
        if not name.startswith('original'):
            m = ck['manifest']
            assert m['fit_indices'] == fit.tolist()
            assert m['protocol_sha256'] == lock['training_protocol_sha256']
            assert len(ck['history']) == 4 and m['new_KD'] is False
            assert m['active_anchor'] == (.01 if name.startswith('combined') else 0.)
        checkpoints[name] = {'sha256': rec['sha256'], 'finite': True,
                             'decoder_unchanged': True, 'cfg_and_shapes_unchanged': True}
    report = {
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'mode': 'CPU-only independent normalized moment recomputation; no repeated V2 inference',
        'maximum_score_error': error, 'fit_sequences': len(fit), 'v2_sequences': len(held),
        'scored_rows': rows, 'fit_v2_disjoint': True,
        'protocol_sha256': lock['training_protocol_sha256'],
        'common_frozen_sha256': lock['common_sha256'],
        'all_preregistered_sources_verified_under_frozen_runtime_map': True,
        'checkpoints': checkpoints,
        'results_sha256': sha(OUT / 'v2_results.json'),
        'moments_sha256': sha(OUT / 'v2_moments.npz'),
        'verification_script_sha256': sha(__file__),
        'limitations': 'Moment verification does not repeat inference or independently reconstruct all raw predictions. Bootstrap intervals are descriptive for a conditionally executed endpoint on historically reused V2.'}
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
