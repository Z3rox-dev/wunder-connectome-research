"""Fixed-epoch representation screen on V1; no V2 access."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
os.environ['CX_FASTSCAN'] = '1'
import argparse
import datetime
import gc
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FROZEN = HERE / 'recovered_common.py'
assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == '59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1'
sys.path.insert(0, '/workspace/cx')
spec = importlib.util.spec_from_file_location('common', FROZEN)
common = importlib.util.module_from_spec(spec)
sys.modules['common'] = common
spec.loader.exec_module(common)
from experiment import Net, load, detach, data_loss, evaluate, score_moments, sha, setup
from unmix_adapt import promote, export_state, effective_spline

OUT = HERE / 'unmix_screen'
SOURCE = Path('/workspace/cx/runs/LE8TM_s700_last.pt')
SEED = 81103


def model_from(ck, mode=None):
    model = Net(ck['dscale'], **ck['cfg']).cuda()
    model.load_state_dict(ck['sd'])
    return promote(model, mode) if mode else model


def preflight():
    setup()
    OUT.mkdir(exist_ok=True)
    ck = torch.load(SOURCE, map_location='cpu', weights_only=False)
    ids = np.load(HERE / 'split_ids.npz')['fit']
    X, Y = load('valid')
    M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
    x = torch.from_numpy(np.array(X[ids[:1], :1000], np.float32)).cuda()
    y = torch.from_numpy(np.array(Y[ids[:1], :1000], np.float32)).cuda().clamp(-2, 2)
    rw = torch.from_numpy(np.array(M[ids[:1], :1000], np.float32)).cuda() + .1
    rw[:, :99] = 0
    base = model_from(ck).eval()
    out, _ = base(x)
    data_loss(out, y, rw).backward()
    base_out = out.detach().cpu()
    base_grad = {n: p.grad.detach().cpu().clone() for n, p in base.named_parameters() if p.grad is not None}
    old_names = set(dict(base.named_parameters()))
    del out, base
    gc.collect(); torch.cuda.empty_cache()
    sys.path.insert(0, '/workspace/cx/cmg')
    from pack import pack16x
    source_pack = pack16x(SOURCE)
    results = {}
    for mode in ['w', 'w_spline']:
        model = model_from(ck, mode).eval()
        out, _ = model(x)
        data_loss(out, y, rw).backward()
        assert torch.equal(out.detach().cpu(), base_out)
        errors = {n: float((p.grad.detach().cpu() - base_grad[n]).abs().max()) for n, p in model.named_parameters() if n in base_grad}
        assert max(errors.values()) == 0
        added = {n: p for n, p in model.named_parameters() if n not in old_names}
        grads = {n: float(p.grad.norm()) for n, p in added.items()}
        assert all(np.isfinite(v) and v > 0 for v in grads.values())
        sd = export_state(model, mode)
        assert set(sd) == set(ck['sd'])
        assert all(torch.equal(v.cpu(), ck['sd'][k]) for k, v in sd.items())
        tmp = OUT / f'preflight_{mode}_zero.pt'
        torch.save({'cfg': ck['cfg'], 'dscale': ck['dscale'], 'sd': sd}, tmp)
        packed = pack16x(tmp)
        assert packed[1] == source_pack[1]
        assert all(np.array_equal(a, b) for a, b in zip(packed[0], source_pack[0]))
        # Deterministic perturbation tests export equivalence away from zero.
        with torch.no_grad():
            for n, p in added.items():
                p.add_(torch.sin(torch.arange(p.numel(), device=p.device).reshape_as(p)) * .0001)
        exported = export_state(model, mode)
        standard = model_from(ck).eval()
        standard.load_state_dict(exported)
        with torch.no_grad():
            adapted, _ = model(x)
            restored, _ = standard(x)
        assert torch.equal(adapted, restored)
        spline_checks = []
        if mode == 'w_spline':
            for i, _, K, a, b in model.feat.um.blocks:
                sl, cum = effective_spline(model.feat.um, i, K, a, b)
                assert torch.all(sl > 0) and torch.all(torch.diff(cum, dim=1) > 0)
                sl0 = getattr(model.feat.um, f'sl{i}').detach().cpu().double()
                cum0 = getattr(model.feat.um, f'cum{i}').detach().cpu().double()
                delta = torch.zeros(K, dtype=torch.float64, requires_grad=True)
                # Check the continuous spline parameterization in double precision.
                def func(d):
                    s = sl0 * d.exp()[None, :]
                    c = cum0 + torch.cat([s[:, :1] * 0, (s - sl0).cumsum(1)], 1) * ((b - a) / K)
                    return c[:, :-1] + .37 * s * ((b - a) / K)
                checked = torch.autograd.gradcheck(func, (delta,), eps=1e-6, atol=1e-6, rtol=1e-4)
                assert checked
                spline_checks.append({'block': i, 'K': K, 'positive': True, 'gradcheck': checked})
        results[mode] = {'new_parameters': sum(p.numel() for p in added.values()), 'gradient_norms': grads,
                         'zero_init_prediction_bitwise_equal': True, 'old_gradient_max_error': max(errors.values()),
                         'zero_init_state_dict_bitwise_equal': True, 'zero_init_pack_bytes_equal': True,
                         'perturbed_export_prediction_bitwise_equal': True, 'splines': spline_checks}
        # Disposable preflight weight copies have no scientific value.
        tmp.unlink()
        del model, standard, out, adapted, restored, added, sd, exported
        gc.collect(); torch.cuda.empty_cache()
    report = {'source_sha256': sha(SOURCE), 'common_sha256': sha(FROZEN), 'results': results,
              'pack_source_sha256': sha('/workspace/cx/cmg/pack.py'),
              'only_preflight_no_optimizer_updates': True}
    (OUT / 'preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


def prepare():
    assert (OUT / 'preflight.json').exists()
    base = json.loads((HERE / 'protocol.json').read_text())
    path = OUT / 'protocol.json'
    if path.exists():
        raise RuntimeError('Keep immutable screen protocol')
    result = {**base, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'stage': 'new representation screen; source700, same624/312 split, no V2',
              'modes': ['w', 'w_spline'], 'lambdas': [.01], 'epochs': 3,
              'checkpoint_candidates': [3], 'selection': 'epoch3 fixed; select best candidate only if greater than existing L2-SP control + .0002; tie chooses w',
              'control_path': str(HERE / 'lambda_0.01_s81103/epoch3.pt'),
              'control_sha256': sha(HERE / 'lambda_0.01_s81103/epoch3.pt'),
              'control_score': .6995382980829675, 'advance_threshold': .6997382980829675,
              'new_representation': 'W0..W3 trainable484weights; w_spline adds one K-vector of log-slope deltas per block, shared over11 columns',
              'spline': 'sl=sl0*exp(delta); cum=cum0+[0,cumsum(sl-sl0)]*(b-a)/K; delta starts0; positive slopes, original continuity rounding retained',
              'anchor': 'Original old body parameters anchor .01/2 sumdistance², excluding head, unchanged. New W also .01/2 sumdistance²; spline delta .01/2 sumdelta² in log-slope units.',
              'optimizer_new_params': 'same AdamW2e-4 wd.01 for all new parameters; same global gradclip1 includes new parameters',
              'fixed_buffers': 'all other buffers, including sl/cum source baseline, mu/sd/dsd, decoder and scale; effective sl/cum materialized only for output checkpoint',
              'export': 'only original state keys/cfg; no inference operation or architecture change; ordinary loader reads W/sl/cum as buffers',
              'hard_features': 'argmax and sign remain hard; gradients through s,ds,dominance only; no STE',
              'source_hashes': {str(p): sha(p) for p in [Path(__file__), HERE/'unmix_adapt.py', HERE/'experiment.py', FROZEN]},
              'preflight_sha256': sha(OUT/'preflight.json')}
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('fit_indices', 'tune_indices')}, indent=2))


def train(mode):
    setup(); torch.manual_seed(SEED); np.random.seed(SEED)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert mode in protocol['modes']
    for path, expected in protocol['source_hashes'].items():
        assert sha(path) == expected
    assert sha(SOURCE) == protocol['source_sha256']
    assert sha(protocol['control_path']) == protocol['control_sha256']
    work = OUT / mode
    work.mkdir(exist_ok=False)
    ck = torch.load(SOURCE, map_location='cpu', weights_only=False)
    model = model_from(ck, mode)
    reference = {n: p.detach().clone() for n, p in model.named_parameters() if not n.startswith('head.')}
    body = [(n, p) for n, p in model.named_parameters() if n in reference]
    fit, tune = np.asarray(protocol['fit_indices']), np.asarray(protocol['tune_indices'])
    X, Y = load('valid'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
    nsteps = 3 * ((len(fit) + 7) // 8) * 20
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-4, total_steps=nsteps, pct_start=.05, final_div_factor=50)
    manifest = {**protocol, 'mode': mode, 'protocol_sha256': sha(OUT/'protocol.json'),
                'new_parameter_count': sum(p.numel() for n, p in model.named_parameters() if n.startswith('feat.um.'))}
    (work / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    history = []; start = time.time(); order_rng = np.random.default_rng(SEED + 1)
    for epoch in range(1, 4):
        model.train(); order = order_rng.permutation(fit); loss_sum = 0.; count = 0
        for batch, a in enumerate(range(0, len(order), 8)):
            ids = order[a:a+8]
            x = torch.from_numpy(np.asarray(X[ids], np.float32)).cuda()
            y = torch.from_numpy(np.asarray(Y[ids], np.float32)).cuda().clamp(-2, 2)
            rw = torch.from_numpy(np.asarray(M[ids], np.float32)).cuda() + .1
            rw[:, :99] = 0; state = None
            for t in range(0, 20000, 1000):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out, state = model(x[:, t:t+1000], state)
                state = detach(state)
                penalty = sum((p-reference[n]).square().sum() for n, p in body)
                loss = data_loss(out, y[:, t:t+1000], rw[:, t:t+1000]) + .005 * penalty
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step(); scheduler.step(); loss_sum += float(loss.detach()); count += 1
            if batch % 16 == 0:
                print(json.dumps({'mode': mode, 'epoch': epoch, 'batch': batch, 'loss': loss_sum/count, 'seconds': time.time()-start}), flush=True)
        stats = evaluate(model, tune, X, Y, M)
        scores = score_moments(stats)
        sd = export_state(model, mode)
        assert set(sd) == set(ck['sd']) and all(torch.isfinite(v).all() for v in sd.values())
        mutable = {f'feat.um.W{i}' for i in range(4)}
        if mode == 'w_spline':
            mutable |= {f'feat.um.{name}{i}' for name in ('sl','cum') for i in range(4)}
        for name, buffer in model.named_buffers():
            assert torch.equal(buffer.cpu(), ck['sd'][name]), name
        for i in range(4):
            assert torch.all(sd[f'feat.um.sl{i}'] > 0)
            assert torch.all(torch.diff(sd[f'feat.um.cum{i}'], dim=1) > 0)
        item = {'epoch': epoch, 'score': scores.tolist(), 'mean': float(scores.mean()), 'seconds': time.time()-start,
                'new_parameter_distance_squared': {n: float((p-reference[n]).square().sum()) for n, p in body if n.startswith('feat.um.')}}
        history.append(item)
        torch.save({'cfg': ck['cfg'], 'dscale': ck['dscale'], 'sd': sd, 'manifest': manifest, 'history': history}, work/f'epoch{epoch}.pt')
        np.save(work/f'epoch{epoch}_v1_moments.npy', stats)
        (work/'history.json').write_text(json.dumps(history, indent=2)+'\n')
        print(json.dumps({'completed': item, 'mode': mode}), flush=True)
    final = {'mode': mode, 'epoch': 3, 'score': history[-1]['mean'], 'delta_vs_L2SP': history[-1]['mean']-protocol['control_score'],
             'passes_threshold': history[-1]['mean'] > protocol['advance_threshold'],
             'checkpoint_sha256': sha(work/'epoch3.pt'), 'peak_bytes': torch.cuda.max_memory_allocated()}
    (work/'result.json').write_text(json.dumps(final, indent=2)+'\n')
    print(json.dumps(final), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['preflight', 'prepare', 'train'])
    parser.add_argument('--mode', choices=['w', 'w_spline'])
    args = parser.parse_args()
    if args.phase == 'preflight': preflight()
    elif args.phase == 'prepare': prepare()
    else: train(args.mode)
