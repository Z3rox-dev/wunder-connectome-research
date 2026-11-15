"""CPU-only contract/gradient review. Does not invoke training or touch checkpoints."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace

os.environ.setdefault('TORCH_NT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/workspace/cx_lit_dae_nov09')
HERE = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import numpy as np
import torch
from path_runtime import install_paths
install_paths(ROOT)
from common import Net, detach, EDGES, CLIP, wcorr_loss, splits
from method import NOISE, GRAPH_BODY, make_decoder, reconstruction_loss
from source_transform import transform


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    source = (ROOT / 'train.py').read_text()
    patched = transform(source, GRAPH_BODY)
    assert 's.params = dae_params' in patched
    assert '+ dae_params + (list(AUXH.parameters())' in patched
    assert 'clip_grad_norm_(dae_params, 1.0)' in patched
    assert "torch.cuda.graph(g, capture_error_mode='thread_local')" in patched
    assert 'pool=pool' not in patched and 'torch.cuda.graph_pool_handle()' not in patched
    assert 'save_dae_aux(a.name, dae_decoder, e, DAE_ALPHA, DAE_STATS)' in patched
    stats = json.loads((HERE / 'train64_stats.json').read_text())
    expected_ids = np.sort(np.random.RandomState(20261109).choice(splits()['fit'], 64, replace=False))
    assert np.array_equal(expected_ids, stats['seq_ids'])
    assert not set(stats['seq_ids']) & set(splits()['hold'])
    # Verify the executable example parses and all fail-closed recipe checks pass.
    command = next(s for s in (HERE / 'PROTOCOL.txt').read_text().splitlines()
                   if s.startswith('CX_DAE_ALPHA='))
    import shlex
    argv = shlex.split(command)
    argv = argv[argv.index('handoff/literature_nov09/dae/train_dae.py'):]
    saved_argv = sys.argv
    sys.argv = argv
    exec(compile(patched.split('if a.graph: a.fast = 1')[0], '<parser-only>', 'exec'),
         dict(DAE_NOISE=NOISE))
    sys.argv = saved_argv

    # Exact loss and masking contract, independent of the network.
    torch.manual_seed(12)
    clean = torch.randn(2, 4, 112, requires_grad=True)
    mean = torch.randn(112)
    scale = torch.rand(112) + .2
    target = ((clean - mean) / scale).detach()
    weights = torch.tensor([[0., .2, .4, 1.], [0., 1., .3, .1]])
    exact = reconstruction_loss(target, clean, weights, mean, scale)
    assert exact.item() == 0
    pred = (target + torch.arange(8).reshape(2, 4, 1)).detach().requires_grad_()
    loss = reconstruction_loss(pred, clean, weights, mean, scale)
    expected = (torch.arange(8).square() * weights.reshape(-1)).sum() / weights.sum()
    assert torch.allclose(loss, expected, atol=1e-6)
    loss.backward()
    assert clean.grad is None
    assert torch.count_nonzero(pred.grad[weights == 0]) == 0
    zero = reconstruction_loss(pred, clean, torch.zeros_like(weights), mean, scale)
    assert zero.item() == 0

    ckpt_path = ROOT / 'runs/LE8T_s300.pt'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = Net(ckpt['dscale'], **ckpt['cfg'])
    model.load_state_dict(ckpt['sd'], strict=True)
    model.innoise = NOISE
    model.eval()
    x = torch.from_numpy(np.array(np.load(ROOT / 'data/train_x.npy', mmap_mode='r')[:2, :128], dtype=np.float32))
    y = torch.from_numpy(np.array(np.load(ROOT / 'data/train_y.npy', mmap_mode='r')[:2, :128], dtype=np.float32)).clamp(-CLIP, CLIP)
    original_x = x.clone()
    with torch.no_grad(): before = model(x)[0].clone()
    keys = tuple(model.state_dict())
    rng_before = torch.get_rng_state().clone()
    decoder, dm, ds = make_decoder(model, HERE / 'train64_stats.json', 'cpu')
    assert torch.equal(rng_before, torch.get_rng_state())
    assert keys == tuple(model.state_dict())
    assert not set(map(id, model.parameters())) & set(map(id, decoder.parameters()))
    assert sum(p.numel() for p in decoder.parameters()) == 21616
    with torch.no_grad(): after = model(x)[0].clone()
    assert torch.equal(before, after)
    assert torch.equal(x, original_x)
    # Strict load remains valid after auxiliary construction and prediction.
    model.load_state_dict(ckpt['sd'], strict=True)

    # Exercise the actual canonical and transformed _body methods in FP32 on CPU.
    # CUDA graph behavior remains a separate required GPU smoke test.
    body_node = next(n for n in ast.walk(ast.parse(source))
                     if isinstance(n, ast.FunctionDef) and n.name == '_body')
    original_body = textwrap.dedent(ast.get_source_segment(source, body_node))
    from contextlib import nullcontext
    autocast = "torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp))"
    assert autocast in original_body and autocast in GRAPH_BODY
    args = SimpleNamespace(amp=1, wcw=1., mse=.1, tick=0, nb=15, crps=0., dist=1., kd=0.)
    row_weights = torch.ones(2, 128)
    row_weights[:, :99] = 0
    s = SimpleNamespace(sx=x, sy=y, syt=y, sw=y.abs() * row_weights[..., None],
                        srw=row_weights.reshape(-1), kd=False)
    edges = torch.tensor(EDGES)
    def ce(logits, truth, boundaries):
        return sum(torch.nn.functional.cross_entropy(logits[:, k],
                   torch.bucketize(truth[:, k].contiguous(), boundaries), reduction='none') for k in range(2))
    all_params = list(model.parameters()) + list(decoder.parameters())
    env = dict(torch=torch, model=model, a=args, detach=detach, _wcl=wcorr_loss,
               _cel=ce, edges=edges, nullcontext=nullcontext, dae_decoder=decoder,
               dae_mean=dm, dae_scale=ds, dae_params=all_params,
               reconstruction_loss=reconstruction_loss)
    exec(original_body.replace(autocast, 'nullcontext()'), env)
    original_step = env['_body']
    exec(textwrap.dedent(GRAPH_BODY).replace(autocast, 'nullcontext()'), env)
    adapted_step = env['_body']
    model.train()
    observed_output = {}
    output_hook = model.register_forward_hook(
        lambda module, inputs, output: observed_output.update(output=output[0].detach().clone()))
    def run(step, alpha):
        for p in all_params: p.grad = None
        torch.manual_seed(923)
        env['DAE_ALPHA'] = alpha
        loss, state = step(s, True)
        grad = torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
                          for p in model.parameters()])
        dg = torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
                        for p in decoder.parameters()])
        return float(loss), grad.clone(), dg.clone(), observed_output['output'].clone()
    base_loss, base_grad, _, base_latent = run(original_step, 0.)
    ctl_loss, ctl_grad, ctl_dg, ctl_latent = run(adapted_step, 0.)
    aux_loss, aux_grad, aux_dg, aux_latent = run(adapted_step, 1.)
    assert model.last_o is None
    output_hook.remove()
    max_delta = float((base_grad - ctl_grad).abs().max())
    assert base_loss == ctl_loss
    assert torch.equal(base_latent, ctl_latent) and torch.equal(ctl_latent, aux_latent)
    assert max_delta <= 2e-7
    assert torch.count_nonzero(ctl_dg) == 0
    assert float(aux_dg.norm()) > 0 and float((aux_grad - ctl_grad).norm()) > 0
    assert torch.equal(x, original_x)

    report = dict(status='pass_cpu_only', device='cpu', graph_tested=False,
        remote_code_executed=True, long_training_started=False,
        checks=['source markers and syntax', 'private capture pools in adapted source',
                'documented argv and guards', 'statistics IDs exclude hold400',
                'weighted reconstruction formula', 'zero reconstruction', 'zero-weight gradient',
                'target detached', 'decoder initialization preserves RNG',
                'checkpoint keys unchanged and strict load', 'eval bit parity',
                'canonical supervised GraphStep vs alpha0 gradients',
                'alpha1 reaches decoder and backbone', 'clean x unmodified',
                'last_o released after auxiliary decoder consumption'],
        decoder_parameters=21616, source_sha256=sha(ROOT / 'train.py'),
        common_sha256=sha(ROOT / 'common.py'), checkpoint_sha256=sha(ckpt_path),
        stats_sha256=sha(HERE / 'train64_stats.json'),
        method_sha256=sha(HERE / 'method.py'), transform_sha256=sha(HERE / 'source_transform.py'),
        baseline_loss=base_loss, alpha0_loss=ctl_loss, alpha1_loss=aux_loss,
        alpha0_gradient_max_abs_delta=max_delta,
        alpha1_decoder_gradient_norm=float(aux_dg.norm()),
        alpha1_model_gradient_delta_norm=float((aux_grad - ctl_grad).norm()),
        limitation='CPU FP32 checks do not verify CUDA graph capture/RNG/AMP or runtime overhead.')
    path = HERE / 'review_cpu_remote.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
