"""Isolated guarded training entry point; no training happens on import."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/workspace/cx_lit_dae_nov09')
HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_dae_aux(name, decoder, evaluation, alpha, stats_path):
    import torch
    folder = HERE / 'checkpoints'
    folder.mkdir(exist_ok=True)
    destination = folder / f'{name}_aux_last.pt'
    partial = destination.with_suffix('.pt.partial')
    torch.save(dict(sd=decoder.state_dict(), evaluation=evaluation, alpha=alpha,
                    stats=json.loads(Path(stats_path).read_text()), stats_sha256=sha(stats_path)), partial)
    partial.replace(destination)


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT / 'handoff/nov09_pipeline'))
    os.chdir(ROOT)
    from source_lock_guard import verify_lock, LOCK_PATH
    verify_lock(require_gpu_qa=True)
    from method import NOISE, GRAPH_BODY, make_decoder, reconstruction_loss
    from source_transform import transform
    from path_runtime import install_paths, provenance
    install_paths(ROOT)
    from precision import install_precision

    alpha = float(os.environ.get('CX_DAE_ALPHA', '1'))
    assert alpha in (0., 1.)
    assert os.environ.get('CX_V32', '0') == '0'
    stats_path = HERE / 'train64_stats.json'
    assert sha(stats_path) == '31b0b7bca3734836b92cdda2f1685d1f64bc68b904f95bd59df0eecd727bded2'
    install_precision('control', True)
    source_path = ROOT / 'train.py'
    source = transform(source_path.read_text(), GRAPH_BODY)
    name = sys.argv[sys.argv.index('--name') + 1]
    for suffix in ('.pt', '_last.pt', '.research.json', '.precision.json'):
        assert not (ROOT / 'runs' / f'{name}{suffix}').exists(), f'Refuse overwrite: {name}'
    assert not (HERE / 'checkpoints' / f'{name}_aux_last.pt').exists(), f'Refuse auxiliary overwrite: {name}'
    meta = dict(method='current-input denoising reconstruction from recurrent last_o',
        alpha=alpha, input_noise=NOISE, decoder='Linear192->112 training-only',
        argv=sys.argv[1:],
        source_lock_sha256=sha(LOCK_PATH), remote_logistics=provenance(),
        target='(raw_x-mean_train64)/std_train64; no clipping',
        row_weight='same as CE: (.1+predicted_mask), zero warmup',
        graph_pool='private per first/continuing capture',
        graph_pool_rationale='hardening; R-Drop shared/private parity over 40 updates; crash cause unproven',
        last_o_lifetime='cleared after decoder consumes it, before backward; CUDA parity verified',
        train_amp=1, eval_amp=True, eval_bs=int(os.environ.get('CX_EVAL_BS', '16')),
        source_sha256=sha(source_path), common_sha256=sha(ROOT / 'common.py'),
        transformed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        method_sha256=sha(HERE / 'method.py'), wrapper_sha256=sha(__file__),
        transform_sha256=sha(HERE / 'source_transform.py'), stats_sha256=sha(stats_path),
        precision_sha256=sha(ROOT / 'handoff/nov09_pipeline/precision.py'))
    (ROOT / 'runs' / f'{name}.research.json').write_text(json.dumps(meta, indent=2) + '\n')
    (ROOT / 'runs' / f'{name}.precision.json').write_text(json.dumps(dict(
        mode='control', train_amp=1, eval_amp=True, unmix_fp32=False), indent=2) + '\n')
    print('RESEARCH', json.dumps(meta), flush=True)
    exec(compile(source, str(source_path) + ':dae', 'exec'), dict(
        __name__='__main__', __file__=str(source_path), DAE_ALPHA=alpha,
        DAE_NOISE=NOISE, DAE_STATS=stats_path, make_decoder=make_decoder,
        reconstruction_loss=reconstruction_loss, save_dae_aux=save_dae_aux))


if __name__ == '__main__':
    main()
