"""Prepared DAE CUDA smoke: run only after root authorizes the GPU slot.

Example, with the pool selected AFTER the R-Drop diagnosis:
  python smoke_review.py --pool private --report smoke_review_private.json

Uses only real Train inputs and disposable copies of LE8T_s300. It never saves
model weights or modifies the trainer. The forty-update eager comparison restores
the RNG state observed before each graph update; separate fixed-weight tests verify
that captured noise changes across replay and is reproducible after RNG reset.
No CUDA work or data loading happens on import.
"""
import argparse
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import textwrap
import time
import warnings
from types import SimpleNamespace

ROOT = Path('/workspace/cx_lit_dae_nov09')
HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pool', required=True, choices=('shared', 'private'),
                    help='Explicit choice after the R-Drop pool diagnosis.')
    ap.add_argument('--report', default='smoke_review.json')
    ap.add_argument('--retain-last-o', action='store_true',
                    help='Diagnostic reference only: undo the prepared last_o release in memory.')
    opts = ap.parse_args()
    report_path = HERE / opts.report
    assert report_path.parent.resolve() == HERE, 'Keep smoke artifacts inside dae/'
    assert not report_path.exists(), 'Refuse to overwrite a prior smoke result'
    for key in ('TORCH_NT', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    assert os.environ.get('CX_V32', '0') == '0'
    os.chdir(ROOT)
    sys.path[:0] = [str(HERE), str(ROOT)]
    import numpy as np
    import torch
    import common
    from path_runtime import install_paths
    install_paths(ROOT)
    from method import GRAPH_BODY, NOISE, make_decoder, reconstruction_loss
    from source_transform import transform
    clear_line = "                model.last_o = None  # decoder/autograd retain what backward needs; release Python's cross-step reference\n"
    assert GRAPH_BODY.count(clear_line) == 1
    if opts.retain_last_o:
        GRAPH_BODY = GRAPH_BODY.replace(clear_line, '', 1)

    torch.set_num_threads(1)
    from source_lock_guard import verify_lock
    verify_lock()
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    common.FASTSCAN[0] = True
    dev = 'cuda'
    tree = torch.utils._pytree
    stats_path = HERE / 'train64_stats.json'
    assert sha(stats_path) == '31b0b7bca3734836b92cdda2f1685d1f64bc68b904f95bd59df0eecd727bded2'
    source_path = ROOT / 'train.py'
    source = source_path.read_text()
    ck_path = ROOT / 'runs/LE8T_s300.pt'
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    result = dict(status='RUNNING', pool=opts.pool, torch=torch.__version__,
                  retain_last_o_diagnostic=opts.retain_last_o,
                  gpu=torch.cuda.get_device_name(), batch=16, chunk=1000,
                  optimizer_updates_per_arm=40, alpha_values=[0., 1.],
                  scope='Train data; disposable updates; no checkpoint saved',
                  rng_comparison='eager restores the state observed before each graph update',
                  source_hashes={str(p): sha(p) for p in [
                      Path(__file__), HERE / 'method.py', HERE / 'source_transform.py',
                      HERE / 'train_dae.py', HERE / 'PROTOCOL.txt', stats_path,
                      source_path, ROOT / 'common.py', ck_path]})

    def emit(key, value):
        result[key] = value
        report_path.write_text(json.dumps(result, indent=2) + '\n')
        print(key, json.dumps(value), flush=True)

    def require(condition, explanation):
        if not condition:
            emit('status', 'FAIL: ' + explanation)
            raise AssertionError(explanation)

    def ce(logits, truth, edges):
        return sum(torch.nn.functional.cross_entropy(
            logits[:, k], torch.bucketize(truth[:, k].contiguous(), edges),
            reduction='none') for k in range(2))

    def flat(params, gradients=False):
        values = [(p.grad if p.grad is not None else torch.zeros_like(p))
                  if gradients else p for p in params]
        return torch.cat([v.detach().float().reshape(-1) for v in values])

    def state_copy(state, cpu=False):
        return tree.tree_map(lambda v: v.detach().cpu().clone() if cpu
                             else v.detach().clone(), state)

    def state_diff(left, right):
        a, sa = tree.tree_flatten(left)
        b, sb = tree.tree_flatten(right)
        require(sa == sb, 'State tree structures differ')
        return max([float((x.float() - y.float()).abs().max())
                    for x, y in zip(a, b) if isinstance(x, torch.Tensor)] + [0.])

    def grad_diff(left, right):
        return dict(max_abs=float((left - right).abs().max()),
                    rel_l2=float((left - right).norm() / left.norm().clamp_min(1e-30)))

    def tensor_sha(tensor):
        return hashlib.sha256(tensor.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()

    def fresh():
        torch.manual_seed(300)
        model = common.Net(ck['dscale'], **ck['cfg']).to(dev)
        model.load_state_dict(ck['sd'], strict=True)
        model.train()
        model.innoise = NOISE
        model.odrop = 0.
        cpu_rng = torch.get_rng_state().clone()
        gpu_rng = torch.cuda.get_rng_state().clone()
        decoder, mean, scale = make_decoder(model, stats_path, dev)
        require(torch.equal(cpu_rng, torch.get_rng_state()), 'Decoder changed CPU RNG')
        require(torch.equal(gpu_rng, torch.cuda.get_rng_state()), 'Decoder changed CUDA RNG')
        return model, decoder, mean, scale

    X = np.load(ROOT / 'data/train_x.npy', mmap_mode='r')
    Y = np.load(ROOT / 'data/train_y.npy', mmap_mode='r')
    M = np.load(ROOT / 'data/train_pm.npy', mmap_mode='r')
    units = np.load(ROOT / 'data/train_unit.npy')
    regime = np.argmin(abs(units[:, None] - np.array([.125, .241, .469, .657])), axis=1)
    fit = common.splits()['fit']
    ids = np.concatenate([fit[regime[fit] == r][:8] for r in range(4)])
    # Each of the two batches contains four sequences of every regime.
    ids = np.stack([ids.reshape(4, 8)[:, :4].reshape(-1),
                    ids.reshape(4, 8)[:, 4:].reshape(-1)])
    edges = torch.tensor(common.EDGES, device=dev)

    def batch(which, length=20000):
        ii = ids[which]
        x = torch.tensor(np.array(X[ii, :length], dtype=np.float32), device=dev)
        y = torch.tensor(np.array(Y[ii, :length], dtype=np.float32), device=dev).clamp(-common.CLIP, common.CLIP)
        pm = torch.tensor(np.array(M[ii, :length], dtype=np.float32), device=dev)
        rw = (pm + .1) * (torch.arange(length, device=dev) >= common.WARM)[None]
        return x, y, y.abs() * rw[..., None], pm, rw

    emit('data', dict(seqids=ids.tolist(), split='canonical train fit, excludes hold400',
                      mask='train_pm + .1; zero first 99 rows'))
    args = SimpleNamespace(amp=1, wcw=1., mse=.1, dist=1., maskfloor=.1, chunk=1000,
                           kd=0., kdmf=-1., rba=1., nb=15, tick=0, crps=0.)

    # Extract actual canonical and adapted bodies; CPU review uses the same method.
    body_node = next(n for n in ast.walk(ast.parse(source))
                     if isinstance(n, ast.FunctionDef) and n.name == '_body')
    canonical_body = textwrap.dedent(ast.get_source_segment(source, body_node))
    adapted_source = transform(source, GRAPH_BODY)
    lo = adapted_source.index('    class GraphStep:')
    hi = adapted_source.index('    GS = GraphStep()', lo)
    class_source = textwrap.dedent(adapted_source[lo:hi])
    shared_marker = "torch.cuda.graph(g, pool=pool, capture_error_mode='thread_local')"
    private_marker = "torch.cuda.graph(g, capture_error_mode='thread_local')"
    require(class_source.count(shared_marker) + class_source.count(private_marker) == 1,
            'Unknown canonical CUDA graph pool expression; review required')
    prepared_dae_pool = 'shared' if shared_marker in class_source else 'private'
    core_pool = 'shared' if shared_marker in source else 'private'
    selected_marker = shared_marker if opts.pool == 'shared' else private_marker
    if opts.pool == 'shared' and 'pool = torch.cuda.graph_pool_handle()' not in class_source:
        require(class_source.count('s.g = {}') == 1, 'Unknown capture pool initialization')
        class_source = class_source.replace('s.g = {}', 's.g = {}; pool = torch.cuda.graph_pool_handle()', 1)
    class_source = class_source.replace(shared_marker if prepared_dae_pool == 'shared' else private_marker,
                                        selected_marker, 1)

    def scope(model, decoder, mean, scale, alpha, compiled=False):
        return dict(torch=torch, model=model, dae_decoder=decoder,
                    dae_mean=mean, dae_scale=scale,
                    dae_params=list(model.parameters()) + list(decoder.parameters()),
                    DAE_ALPHA=alpha, reconstruction_loss=reconstruction_loss,
                    a=args, dev=dev, edges=edges, detach=common.detach,
                    _wcl=torch.compile(common.wcorr_loss) if compiled else common.wcorr_loss,
                    _cel=torch.compile(ce) if compiled else ce,
                    _tmap=tree.tree_map, WARM=common.WARM, CLIP=common.CLIP,
                    _swalr=lambda: None)

    x, y, w, pm, rw = batch(0, 512)
    model, decoder, mean, scale = fresh()
    env = scope(model, decoder, mean, scale, 0.)
    exec(canonical_body, env)
    canonical_step = env['_body']
    exec(textwrap.dedent(GRAPH_BODY), env)
    dae_step = env['_body']

    # Reconstruction formula and masked gradients on CUDA.
    clean = x[:2, :4].clone().requires_grad_()
    target = ((clean - mean) / scale).detach()
    r = torch.tensor([[0., .2, .4, 1.], [0., 1., .3, .1]], device=dev)
    reconstructed = (target + torch.arange(8, device=dev).reshape(2, 4, 1)).detach().requires_grad_()
    loss = reconstruction_loss(reconstructed, clean, r, mean, scale)
    expected = (torch.arange(8, device=dev).square() * r.reshape(-1)).sum() / r.sum()
    loss.backward()
    formula = dict(reference_abs_diff=abs(float(loss - expected)),
                   exact_reconstruction_loss=float(reconstruction_loss(target, clean, r, mean, scale)),
                   zero_weight_grad_nonzero=int(torch.count_nonzero(reconstructed.grad[r == 0])),
                   clean_target_gradient_is_none=clean.grad is None)
    emit('reconstruction_formula', formula)
    require(formula['reference_abs_diff'] < 1e-5 and formula['exact_reconstruction_loss'] == 0
            and formula['zero_weight_grad_nonzero'] == 0 and formula['clean_target_gradient_is_none'],
            'Reconstruction formula/target/mask contract failed')

    # Identical noise realization: alpha0 must reproduce the canonical supervised step.
    observed_output = {}
    output_hook = model.register_forward_hook(
        lambda module, inputs, output: observed_output.update(output=output[0].detach().clone()))
    for amp in (False, True):
        args.amp = int(amp)
        for continuing in (False, True):
            state = None
            if continuing:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    _, state = model(x[:4, :128].contiguous(), None)
                state = state_copy(state)
            s = SimpleNamespace(sx=x[:4, 128:384].contiguous(),
                sy=y[:4, 128:384].contiguous(), syt=y[:4, 128:384].contiguous(),
                sw=w[:4, 128:384].contiguous(), srw=rw[:4, 128:384].contiguous().reshape(-1),
                kd=False, state=state)
            clean_before = s.sx.clone()
            all_params = env['dae_params']
            observed = []
            for step, alpha in ((canonical_step, 0.), (dae_step, 0.), (dae_step, 1.)):
                for param in all_params:
                    param.grad = None
                torch.cuda.manual_seed(12071)
                env['DAE_ALPHA'] = alpha
                value, new_state = step(s, not continuing)
                observed.append(dict(loss=float(value), gradients=flat(list(model.parameters()), True).clone(),
                    decoder_grad=flat(list(decoder.parameters()), True).clone(),
                    state=state_copy(new_state), output=observed_output['output'].clone()))
            base, ctl, aux = observed
            comparison = dict(amp=amp, continuing=continuing,
                loss_abs_diff=abs(base['loss'] - ctl['loss']),
                alpha0_gradient=grad_diff(base['gradients'], ctl['gradients']),
                alpha0_decoder_grad_norm=float(ctl['decoder_grad'].norm()),
                alpha1_decoder_grad_norm=float(aux['decoder_grad'].norm()),
                alpha1_model_gradient_change=float((aux['gradients'] - ctl['gradients']).norm()),
                output_max_abs=float((base['output'] - ctl['output']).abs().max()),
                state_max_abs=state_diff(base['state'], ctl['state']),
                input_unchanged=torch.equal(clean_before, s.sx))
            emit(f'alpha0_amp{int(amp)}_continuing{int(continuing)}', comparison)
            require(comparison['loss_abs_diff'] == 0 and comparison['output_max_abs'] == 0
                    and comparison['state_max_abs'] == 0 and comparison['input_unchanged'],
                    'Alpha0 changed loss, realization, state or clean input')
            require(comparison['alpha0_gradient']['rel_l2'] < (2e-3 if amp else 2e-5)
                    and comparison['alpha0_decoder_grad_norm'] == 0
                    and comparison['alpha1_decoder_grad_norm'] > 0
                    and comparison['alpha1_model_gradient_change'] > 0,
                    'Alpha0 gradient parity or alpha1 gradient reach failed')
            del observed, base, ctl, aux, s, state, clean_before
    require(opts.retain_last_o or model.last_o is None, 'last_o was not released after decoder consumption')
    output_hook.remove()
    del output_hook, observed_output
    args.amp = 1

    # Net checkpoint and eval do not depend on the training-only auxiliary decoder.
    model.eval()
    keys = tuple(model.state_dict())
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        model.innoise = NOISE
        p1, st1 = model(x[:4, :256].contiguous(), None)
        model.innoise = 0.
        p2, st2 = model(x[:4, :256].contiguous(), None)
    identity = dict(output_max_abs=float((p1 - p2).abs().max()), state_max_abs=state_diff(st1, st2),
                    checkpoint_keys_equal=keys == tuple(ck['sd']),
                    decoder_registered=bool(set(map(id, decoder.parameters())) & set(map(id, model.parameters()))))
    model.load_state_dict(ck['sd'], strict=True)
    emit('eval_checkpoint_identity', identity)
    require(identity['output_max_abs'] == 0 and identity['state_max_abs'] == 0
            and identity['checkpoint_keys_equal'] and not identity['decoder_registered'],
            'Inference or checkpoint changed')

    # Fixed weights, inputs and None state isolate captured input-noise behavior.
    model.train()
    model.innoise = NOISE
    for param in env['dae_params']:
        param.grad = None
    sx = x[:4, :256].contiguous()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(3):
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                model(sx, None)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            prediction, _ = model(sx, None)
            capture_output = prediction.clone()
    rng_start = torch.cuda.get_rng_state().clone()
    replays = []
    for _ in range(4):
        graph.replay()
        replays.append(capture_output.detach().cpu().clone())
    torch.cuda.set_rng_state(rng_start)
    graph.replay()
    repeated = capture_output.detach().cpu().clone()
    rng_check = dict(replay_rmse=[float((a.float() - b.float()).square().mean().sqrt())
                                 for a, b in zip(replays[:-1], replays[1:])],
                     reset_max_abs=float((repeated.float() - replays[0].float()).abs().max()),
                     fixed_inputs_weights_and_state=True)
    emit('capture_noise_rng', rng_check)
    require(min(rng_check['replay_rmse']) > 0 and rng_check['reset_max_abs'] == 0,
            'Captured noise is frozen or not reproducible after RNG reset')
    del graph, prediction, capture_output, replays, repeated, sx, stream
    del model, decoder, mean, scale, env, canonical_step, dae_step, step, all_params
    del x, y, w, pm, rw, clean, target, reconstructed, loss, expected, p1, p2, st1, st2, new_state
    gc.collect()
    torch.cuda.empty_cache()

    # Observe actual updates outside capture. No mutation of graph RNG is introduced.
    marker = 's._load(c, F); l, ns = s._body(first);'
    require(class_source.count(marker) == 1, 'Missing warmup observation marker')
    class_source = class_source.replace(marker,
        's._load(c, F); record_before(s, first); l, ns = s._body(first);', 1)
    marker = 'g, l, gr = s.g[c == 0]; g.replay()'
    require(class_source.count(marker) == 1, 'Missing replay observation marker')
    class_source = class_source.replace(marker,
        'g, l, gr = s.g[c == 0]; record_before(s, c == 0); g.replay()', 1)
    marker = 'opt.step(); sched.step(); _swalr(); tl += l'
    require(class_source.count(marker) == 2, 'Missing optimizer observation markers')
    class_source = class_source.replace(marker, marker + '; record_after(l)')
    emit('graph_source', dict(core_pool=core_pool, prepared_dae_pool=prepared_dae_pool, tested_pool=opts.pool,
        transformed_class_sha256=hashlib.sha256(class_source.encode()).hexdigest(),
        notes='Actual DAE GraphStep including decoder params and two warmup optimizer updates.'))

    def optimizer(params):
        opt = torch.optim.AdamW(params, lr=.001, weight_decay=.01, fused=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, .001, total_steps=111420,
            pct_start=.05, anneal_strategy='cos', final_div_factor=50)
        return opt, sched

    for alpha in (0., 1.):
        model, decoder, mean, scale = fresh()
        env = scope(model, decoder, mean, scale, alpha, compiled=True)
        params = env['dae_params']
        opt, sched = optimizer(params)
        records = []
        pending = {}

        def record_before(s, first):
            pending.clear()
            pending.update(rng=torch.cuda.get_rng_state().clone(), first=first)

        def record_after(value):
            records.append(dict(pending, loss=float(value), weights=flat(params).cpu().clone(),
                                gradients=flat(params, True).cpu().clone(),
                                rng_after=torch.cuda.get_rng_state().clone()))

        env.update(opt=opt, sched=sched, record_before=record_before, record_after=record_after)
        exec(compile(class_source, str(source_path) + ':dae_smoke', 'exec'), env)
        gs = env['GraphStep']()
        torch.cuda.manual_seed(12345)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter('always', UserWarning)
            for b in range(2):
                x, y, w, pm, rw = batch(b)
                gs.batch(x, y, w, pm, None, None, None)
                del x, y, w, pm, rw
        torch.cuda.synchronize()
        require(len(records) == 40, 'Graph path did not execute exactly 40 updates')
        require([i for i, r in enumerate(records) if r['first']] == [0, 20],
                'Sequence reset or update order differs')
        decoder_ids = set(map(id, decoder.parameters()))
        require(decoder_ids.issubset(set(map(id, gs.params))), 'Decoder absent from captured parameter list')
        decoder_indices = [i for i, p in enumerate(gs.params) if id(p) in decoder_ids]
        require(all(gs.g[first][2][i] is not None for first in (True, False) for i in decoder_indices),
                'Decoder gradient buffers missing from first/continuing graph')
        require(decoder_ids.issubset({id(p) for group in opt.param_groups for p in group['params']}),
                'Decoder absent from optimizer')
        graph_final_state = state_copy(gs.state, cpu=True)
        model.eval()
        probe = torch.tensor(np.array(X[ids[0, :4], :256], dtype=np.float32), device=dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            graph_eval = model(probe, None)[0].detach().cpu().clone()
        graph_stats = dict(seconds=time.perf_counter() - started,
            peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
            peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
            decoder_optimizer_and_capture=True,
            first_loss=records[0]['loss'], last_loss=records[-1]['loss'],
            accumulate_grad_stream_warning_count=sum('AccumulateGrad' in str(w.message) for w in captured_warnings),
            other_warnings=sorted(set(str(w.message) for w in captured_warnings if 'AccumulateGrad' not in str(w.message))),
            update_trace=[dict(update=i + 1, loss=r['loss'], weights_sha256=tensor_sha(r['weights']),
                gradients_sha256=tensor_sha(r['gradients']), rng_after_sha256=tensor_sha(r['rng_after']))
                for i, r in enumerate(records)],
            final_state_sha256=[tensor_sha(t) for t in tree.tree_leaves(graph_final_state)],
            final_eval_sha256=tensor_sha(graph_eval))
        emit(f'graph_alpha{int(alpha)}', graph_stats)
        del gs, env, params, opt, sched, model, decoder, mean, scale, probe
        gc.collect()
        torch.cuda.empty_cache()

        # Same operations, optimizer and data; each step receives graph's observed RNG state.
        model, decoder, mean, scale = fresh()
        env = scope(model, decoder, mean, scale, alpha, compiled=True)
        params = env['dae_params']
        opt, sched = optimizer(params)
        exec(textwrap.dedent(GRAPH_BODY), env)
        step = env['_body']
        s = SimpleNamespace(sx=torch.empty(16, 1000, 112, device=dev),
            sy=torch.empty(16, 1000, 2, device=dev), syt=torch.empty(16, 1000, 2, device=dev),
            sw=torch.empty(16, 1000, 2, device=dev), srw=torch.empty(16000, device=dev), kd=False)
        comparisons = []
        started = time.perf_counter()
        for b in range(2):
            x, y, w, pm, rw = batch(b)
            s.state = None
            for c in range(20):
                index = b * 20 + c
                sl = slice(c * 1000, (c + 1) * 1000)
                s.sx.copy_(x[:, sl]); s.sy.copy_(y[:, sl]); s.syt.copy_(y[:, sl])
                s.sw.copy_(w[:, sl]); s.srw.copy_(rw[:, sl].reshape(-1))
                for param in params:
                    param.grad = None
                torch.cuda.set_rng_state(records[index]['rng'])
                value, new_state = step(s, c == 0)
                opt.step(); sched.step()
                s.state = state_copy(new_state)
                gradient = flat(params, True).cpu()
                weights = flat(params).cpu()
                comparisons.append(dict(update=index + 1,
                    loss_abs_diff=abs(float(value) - records[index]['loss']),
                    weight_max_abs=float((weights - records[index]['weights']).abs().max()),
                    gradient=grad_diff(records[index]['gradients'], gradient),
                    rng_after_equal=torch.equal(torch.cuda.get_rng_state(), records[index]['rng_after'])))
            del x, y, w, pm, rw
        torch.cuda.synchronize()
        eager_seconds = time.perf_counter() - started
        model.eval()
        probe = torch.tensor(np.array(X[ids[0, :4], :256], dtype=np.float32), device=dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            eager_eval = model(probe, None)[0].detach().cpu()
        summary = dict(alpha=alpha, updates=40, eager_seconds=eager_seconds,
            max_loss_abs_diff=max(r['loss_abs_diff'] for r in comparisons),
            max_weight_abs_diff=max(r['weight_max_abs'] for r in comparisons),
            max_gradient_abs_diff=max(r['gradient']['max_abs'] for r in comparisons),
            max_gradient_rel_l2=max(r['gradient']['rel_l2'] for r in comparisons),
            rng_after_all_equal=all(r['rng_after_equal'] for r in comparisons),
            final_state_max_abs=state_diff(graph_final_state, state_copy(s.state, cpu=True)),
            final_eval_max_abs=float((graph_eval.float() - eager_eval.float()).abs().max()),
            per_update=comparisons,
            limitation='Instrumentation synchronizes observations; timings are diagnostic, not throughput estimates.')
        summary['bitwise_equal'] = all(summary[key] == 0 for key in (
            'max_loss_abs_diff', 'max_weight_abs_diff', 'max_gradient_abs_diff',
            'final_state_max_abs', 'final_eval_max_abs')) and summary['rng_after_all_equal']
        emit(f'eager_graph_40_alpha{int(alpha)}', summary)
        # No broad tolerance hides a shape/pool/RNG discrepancy. Investigate any divergence.
        require(summary['bitwise_equal'], 'Forty-update eager/graph parity requires diagnosis')
        del model, decoder, mean, scale, env, params, opt, sched, step, s, records
        del probe, eager_eval, graph_eval, graph_final_state, weights, gradient, new_state
        gc.collect()
        torch.cuda.empty_cache()
    emit('status', 'PASS')


if __name__ == '__main__':
    main()
