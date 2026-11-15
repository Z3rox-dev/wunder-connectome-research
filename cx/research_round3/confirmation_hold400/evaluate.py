"""Fixed, diagnostic hold400 confirmation. Never opens Valid data or labels.

All model, blend and comparison choices come from existing V1 locks. There is
no fitting, coefficient selection, or candidate promotion in this script.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
os.environ['CX_FASTSCAN'] = '1'
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path('/workspace/cx')
HERE = Path(__file__).resolve().parent
LOCKDIR = ROOT/'research_round3/confirmation/matched_finetune'
sys.path.insert(0, str(ROOT))
# Exact original lock hash recovered locally; live common.py has a concurrent
# unrelated change in its predict() helper. No live/shared source is modified.
sys.path.insert(0, str(HERE))
import common_frozen
sys.modules['common'] = common_frozen
from common_frozen import Net, splits
sys.path.insert(0, str(ROOT/'research_round2/ensemble'))
from run_conditional_ensemble import FAMILIES, static_apply


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def moments(y, p, extra):
    y = np.clip(y, -2, 2).astype(np.float64)
    p = np.clip(p, -2, 2).astype(np.float64)
    w = abs(y)*extra[:, None]
    return np.stack([w.sum(0), (w*y).sum(0), (w*p).sum(0),
                     (w*y*y).sum(0), (w*p*p).sum(0), (w*y*p).sum(0)], axis=-1)


def correlations(total):
    w, y, p, yy, pp, yp = np.moveaxis(total, -1, 0)
    return (yp-y*p/w)/np.sqrt(np.maximum(yy-y*y/w, 1e-30)*np.maximum(pp-p*p/w, 1e-30))


def regime(x, clf):
    w = np.asarray(x[:99], np.float32)
    dw = abs(np.diff(w, axis=0))
    features = np.r_[w.mean(0), w.std(0), dw.mean(0), (dw > 1e-6).mean(0)]
    return int(np.argmax(((features-clf['mu'])/clf['sd'])@clf['coef'].T+clf['b']))


def prepare():
    paths = [LOCKDIR/'final_checkpoint_lock.json', LOCKDIR/'supplemental_checkpoint_lock.json']
    primary, supplement = [json.loads(p.read_text()) for p in paths]
    assert supplement['primary_checkpoint_lock_sha256'] == sha(paths[0])
    groups = {**primary['groups'], **supplement['groups']}
    selection = {**primary['selection'], **supplement['selection']}
    expected_alpha = dict(head_only=.25, combined=.5, full_ft=.5, b2p=.5)
    assert set(groups) == set(expected_alpha)
    for name, alpha in expected_alpha.items():
        assert selection[name]['alpha'] == alpha
    hashes = {str(p): sha(p) for p in paths}
    asset_aliases = {str(ROOT/'common.py'): str(HERE/'common_frozen.py')}
    for lock in (primary, supplement):
        for path, digest in lock['asset_sha256'].items():
            runtime_path = asset_aliases.get(path, path)
            assert sha(runtime_path) == digest, 'Changed frozen asset: '+runtime_path
            hashes[runtime_path] = digest
    source_provenance = {}
    expected_fit = splits()['v1'].tolist()
    for name, members in groups.items():
        assert len(members) == 2
        for member in members:
            path = member['frozen']
            assert sha(path) == member['sha256']
            hashes[path] = member['sha256']
            manifest = member['manifest']
            assert sorted(manifest['fit_indices']) == expected_fit
            assert member['checkpoint_epoch'] == 3
            source = manifest['source_checkpoint']
            assert sha(source) == manifest['source_sha256']
            hashes[source] = manifest['source_sha256']
            log = ROOT/'logs'/(Path(source).stem.removesuffix('_last')+'.log')
            line = next(t for t in log.read_text().splitlines() if t.startswith('Namespace('))
            expr = ast.parse(line[:line.rfind(')')+1], mode='eval').body
            args = {v.arg: ast.literal_eval(v.value) for v in expr.keywords}
            checks = dict(subset='', init='', kd=0., vrep=0, validonly='', nseq=0, trainp='', fold='', look='')
            for key, value in checks.items():
                assert args[key] == value, (source, key, args[key])
            hashes[str(log)] = sha(log)
            source_provenance[source] = dict(log=str(log), checked_arguments=checks,
                fit_rule='train.py default common.splits.fit excludes common.splits.hold',
                refit_rule='All 936 Valid V1 sequences; distinct namespace from Train hold400')
    for path in [Path(__file__), ROOT/'train.py', ROOT/'research_round2/ensemble/run_conditional_ensemble.py',
                 ROOT/'research_round2/ensemble/train_holdout_moments.npz']:
        hashes[str(path)] = sha(path)
    names = ['static']+[name+suffix for name in groups for suffix in ['_pair', '_blend']]
    comparisons = []
    for name in groups:
        comparisons += [(name+'_pair', 'static'), (name+'_blend', 'static')]
    for a, b in [('combined', 'head_only'), ('b2p', 'full_ft'), ('combined', 'full_ft'),
                 ('b2p', 'head_only'), ('full_ft', 'head_only'), ('combined', 'b2p')]:
        comparisons += [(a+'_pair', b+'_pair'), (a+'_blend', b+'_blend')]
    protocol = dict(phase='fixed hold400 diagnostic confirmation; no selection',
        alphas=expected_alpha, groups={n:[m['sha256'] for m in mm] for n, mm in groups.items()},
        names=names, comparisons=comparisons, source_provenance=source_provenance,
        primary_endpoint=['combined_blend', 'head_only_blend'],
        supplementary_endpoint=['b2p_blend', 'full_ft_blend'],
        bootstrap='3000 paired whole-sequence resamples; seed82103; CI95 and CI97.5',
        gpu_cap_bytes=3*1024**3, batch_size=8, chunk_length=1000, precision='bfloat16 autocast',
        metric='clip y,p +/-2; abs(clipped y); global per-target Pearson; mean two targets',
        masks=['uniform rows99:20000', 'train_pm rows99:20000'],
        caveats=['True Train scoring mask unavailable: both metrics diagnostic, not official challenge scores.',
                 'Hold400 has been reused historically; it is not an untouched final test.',
                 'No hold result can select model, alpha, gating or estimator.',
                 'The strong static control uses reused original-family caches; provenance has legacy limitations.',
                 'No STETT/student evaluated: those were trained on all Train sequences.',
                 'Original LE8TM pair has no hold cache; no extra inference beyond eight requested refits.'],
        frozen_sha256=hashes, runtime_asset_aliases=asset_aliases,
        source_recovery='common_frozen.py exactly matches upstream common.py lock hash; see common_frozen.recovery.json')
    save_json(HERE/'protocol.json', protocol)
    return groups, protocol


def main():
    assert not (HERE/'results.json').exists(), 'Fixed evaluation already exists'
    started = time.time()
    groups, protocol = prepare()
    protocol_digest = sha(HERE/'protocol.json')
    old = np.load(ROOT/'research_round2/ensemble/train_holdout_moments.npz')
    hold = splits()['hold']
    assert np.array_equal(old['holdout'], hold)
    assert len(np.intersect1d(hold, splits()['fit'])) == 0
    X = np.load(ROOT/'data/train_x.npy', mmap_mode='r')
    Y = np.load(ROOT/'data/train_y.npy', mmap_mode='r')
    PM = np.load(ROOT/'data/train_pm.npy', mmap_mode='r')
    clf = np.load(ROOT/'runs/regime_clf.npz')
    reg = np.asarray([regime(X[s], clf) for s in hold])
    assert np.array_equal(reg, old['regime'])
    P = np.zeros((400, 20000, 3, 2), np.float32)
    for j, (family, members) in enumerate(FAMILIES.items()):
        for name in members:
            with np.load(f'/dev/shm/q_{name}.npz') as z:
                cached = z['h']
                assert cached.shape == (400, 20000, 2)
                P[:, :, j] += cached.astype(np.float32)/len(members)
        print('loaded static family', family, flush=True)
    cfg = json.loads((ROOT/'research_round2/ensemble/static_control_v1.json').read_text())
    base = np.stack([static_apply(P[i], np.array([reg[i]]), np.zeros(20000, int), cfg['static']) for i in range(400)])
    del P, cached
    names = protocol['names']
    stats = {kind: np.empty((len(names), 400, 2, 6), np.float64) for kind in ['uniform', 'train_pm']}
    errors = []
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(protocol['gpu_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
    models = {}
    for name, members in groups.items():
        models[name] = []
        for member in members:
            ck = torch.load(member['frozen'], map_location='cpu', weights_only=False)
            model = Net(ck['dscale'], **ck['cfg']).cuda().eval()
            model.load_state_dict(ck['sd'])
            model.requires_grad_(False)
            assert sorted(ck['manifest']['fit_indices']) == splits()['v1'].tolist()
            models[name].append(model)
    print('frozen checkpoints verified; starting eight-model inference', round(time.time()-started, 1), flush=True)
    with torch.inference_mode():
        for offset in range(0, len(hold), 8):
            ids = hold[offset:offset+8]
            x = torch.from_numpy(np.asarray(X[ids], np.float32)).cuda()
            preds = {'static': base[offset:offset+len(ids)]}
            for name, pair in models.items():
                p = np.zeros((len(ids), 20000, 2), np.float32)
                for model in pair:
                    state = None
                    if getattr(model, 'tick', 0):
                        model.tick_r = torch.tensor(reg[offset:offset+len(ids)], device='cuda').long()
                    for t in range(0, 20000, 1000):
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            out, state = model(x[:, t:t+1000], state)
                        p[:, t:t+1000] += out[..., :2].float().cpu().numpy()*.5
                assert np.isfinite(p).all()
                preds[name+'_pair'] = p
                preds[name+'_blend'] = (preds['static']+protocol['alphas'][name]*(p-preds['static'])).astype(np.float32)
            for j, seq in enumerate(ids):
                yy = np.asarray(Y[seq, 99:])
                for kind, weight in [('uniform', np.ones(19901)), ('train_pm', np.asarray(PM[seq, 99:], np.float64))]:
                    for k, name in enumerate(names):
                        stats[kind][k, offset+j] = moments(yy, preds[name][j, 99:], weight)
                    legacy = 'uniform_static' if kind == 'uniform' else 'pseudo_static'
                    errors.append(float(np.max(abs(stats[kind][0, offset+j]-old[legacy][offset+j]))))
            if offset % 64 == 0:
                print('evaluated sequences', offset+len(ids), '/400; seconds', round(time.time()-started, 1), flush=True)
    assert max(errors) < 1e-6, max(errors)
    np.savez_compressed(HERE/'moments.npz', **stats, names=names, holdout=hold, regime=reg)
    result = dict(protocol_sha256=protocol_digest, n_sequences=400, n_rows=400*19901,
                  static_moment_max_abs_error=max(errors), alphas=protocol['alphas'],
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                  caveats=protocol['caveats'], results={})
    # All comparisons share identical sequence resamples; no test-driven choice.
    draws = np.random.RandomState(82103).randint(400, size=(3000, 400))
    for kind, ss in stats.items():
        scores = {name: dict(targets=correlations(ss[k].sum(0)).tolist(), mean=float(correlations(ss[k].sum(0)).mean())) for k, name in enumerate(names)}
        boot = {name: np.concatenate([correlations(ss[k, draw].sum(1)).mean(-1) for draw in np.array_split(draws, 30)]) for k, name in enumerate(names)}
        diffs = {}
        for a, b in protocol['comparisons']:
            d = boot[a]-boot[b]
            diffs[a+'__minus__'+b] = dict(delta=scores[a]['mean']-scores[b]['mean'],
                paired_sequence_ci95=np.quantile(d, [.025, .975]).tolist(),
                paired_sequence_ci97_5=np.quantile(d, [.0125, .9875]).tolist())
        by_regime = {str(g): dict(count=int(np.sum(reg == g)), scores={name: float(correlations(ss[k, reg == g].sum(0)).mean()) for k, name in enumerate(names)}) for g in range(4)}
        result['results'][kind] = dict(scores=scores, comparisons=diffs, by_causal_regime=by_regime)
    after = {path: sha(path) for path in protocol['frozen_sha256']}
    assert after == protocol['frozen_sha256'], 'A frozen dependency changed during confirmation'
    assert sha(HERE/'protocol.json') == protocol_digest
    result['hashes_unchanged'] = True
    result['seconds'] = time.time()-started
    save_json(HERE/'hashes_after.json', after)
    save_json(HERE/'results.json', result)
    for kind, report in result['results'].items():
        print(kind, {k: v['mean'] for k, v in report['scores'].items()}, flush=True)
        for key in ['combined_blend__minus__head_only_blend', 'b2p_blend__minus__full_ft_blend']:
            print(kind, key, report['comparisons'][key], flush=True)
    print('FINISHED', result['seconds'], 'peak GPU', result['peak_cuda_allocated_bytes'], flush=True)


if __name__ == '__main__':
    main()
