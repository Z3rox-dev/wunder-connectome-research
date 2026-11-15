"""Serial eight-model DAE campaign. Default/--prepare never starts training.

Root launches the reviewed queue with --run. --resume skips only complete,
unchanged jobs; partial or failed jobs require explicit review, never overwrite.
Signals and watchdogs terminate only the child process group created here.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from source_lock_guard import LOCK_PATH, sha, verify_lock
from path_runtime import provenance

ROOT = Path('/workspace/cx_lit_dae_nov09')
HERE = Path(__file__).resolve().parent
PY = '/workspace/cx_lit_dae_nov09_env/bin/python'
STOP = threading.Event()
SEEDS = (300, 400, 500, 600)
ORDER = tuple((alpha, seed) for seed in SEEDS for alpha in (0, 1))
BASE = ['--addvalid', 'v1', '--vrep', '0', '--cell', 'mingru-H192', '--layers', '2',
        '--hid', '192', '--bs', '16', '--chunk', '1000', '--epochs', '8', '--kd', '0',
        '--unmix', '1', '--sside', '48', '--hier', '128', '--lr', '0.001', '--dist', '1',
        '--fast', '1', '--graph', '1', '--maskw', 'data/train_pm.npy', '--evals', '4',
        '--innoise', '0.03527936123679956', '--amp', '1']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, data):
    partial = Path(str(path) + '.partial')
    partial.write_text(json.dumps(data, indent=2) + '\n')
    partial.replace(path)


def output_paths(name):
    return [ROOT / 'runs' / f'{name}{suffix}'
            for suffix in ('.pt', '_last.pt', '.research.json', '.precision.json')] + [
            HERE / 'checkpoints' / f'{name}_aux_last.pt']


def stop_child(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=20)


def validate_completed(name, alpha, lock_hash):
    # CPU-only strict loading also confirms that auxiliary weights cannot leak
    # into the inference Net. The dedicated auxiliary file is audited separately.
    os.environ['TORCH_NT'] = '1'
    import sys
    sys.path.insert(0, str(ROOT))
    import torch
    from path_runtime import install_paths
    install_paths(ROOT)
    import common
    paths = output_paths(name)
    assert all(path.is_file() for path in paths), f'Missing DAE artifact: {name}'
    meta = json.loads(paths[2].read_text())
    assert meta['alpha'] == alpha and meta['source_lock_sha256'] == lock_hash
    assert meta['graph_pool'] == 'private per first/continuing capture'
    precision = json.loads(paths[3].read_text())
    assert precision == dict(mode='control', train_amp=1, eval_amp=True, unmix_fp32=False)
    for path in paths[:2]:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert not any('decoder' in key or key.startswith('dae_') for key in ck['sd'])
        net = common.Net(ck['dscale'], **ck['cfg'])
        net.load_state_dict(ck['sd'], strict=True)
        assert ck['hist'], f'Checkpoint lacks evaluation history: {path}'
        del net, ck
    aux = torch.load(paths[4], map_location='cpu', weights_only=False)
    assert aux['alpha'] == alpha and aux['stats_sha256'] == sha(HERE / 'train64_stats.json')
    assert set(aux['sd']) == {'weight', 'bias'}
    assert tuple(aux['sd']['weight'].shape) == (112, 192)
    return {str(path): sha(path) for path in paths}


def run_one(alpha, seed, lock_hash, resume):
    verify_lock()
    assert sha(LOCK_PATH) == lock_hash, 'Source lock itself changed'
    assert not STOP.is_set(), 'Runner interrupted'
    name = f'LITDAE{alpha}_s{seed}'
    status_path = HERE / 'results' / f'{name}.status.json'
    log_path = HERE / 'logs' / f'{name}.log'
    if status_path.exists():
        prior = json.loads(status_path.read_text())
        assert resume and prior.get('state') == 'complete' and prior.get('exit_code') == 0, \
            f'Existing partial or failed status requires review: {status_path}'
        assert prior['source_lock_sha256'] == lock_hash
        assert validate_completed(name, alpha, lock_hash) == prior['output_hashes']
        print(stamp(), 'SKIP_COMPLETE', name, flush=True)
        return name
    assert not log_path.exists() and not any(path.exists() for path in output_paths(name)), \
        f'Refuse overwrite: {name}'
    env = os.environ.copy()
    env.update(CX_DAE_ALPHA=str(alpha), CX_EVAL_BS='16', CX_V32='0',
               TORCH_NT='2', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2',
               CX_FASTSCAN='1', CX_NOPIN='1')
    cmd = [PY, str(HERE / 'train_dae.py'), '--name', name, '--seed', str(seed)] + BASE
    state = dict(name=name, alpha=alpha, seed=seed, start=stamp(), state='starting',
                 command=cmd, source_lock_sha256=lock_hash, log=str(log_path), exit_code=None,
                 remote_logistics=provenance())
    atomic(status_path, state)
    proc = None
    started = time.monotonic()
    try:
        with log_path.open('x') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            state.update(state='running', pid=proc.pid)
            atomic(status_path, state)
            print(stamp(), 'START', name, 'pid', proc.pid, flush=True)
            while proc.poll() is None:
                if STOP.wait(5):
                    state['failure'] = 'runner interrupted'
                    stop_child(proc)
                    break
                elapsed = time.monotonic() - started
                if elapsed > 14400 or time.time() - log_path.stat().st_mtime > 1200:
                    state['failure'] = 'four-hour runtime limit' if elapsed > 14400 else 'twenty-minute log stall'
                    stop_child(proc)
                    break
                verify_lock()
                assert sha(LOCK_PATH) == lock_hash, 'Source lock changed during job'
            rc = proc.wait()
        log_text = log_path.read_text(errors='replace')
        assert rc == 0 and 'DONE best v1' in log_text and 'failure' not in state, f'Job did not complete cleanly: {name}'
        verify_lock()
        hashes = validate_completed(name, alpha, lock_hash)
        state.update(state='complete', exit_code=rc, end=stamp(),
                     seconds=time.monotonic() - started, output_hashes=hashes)
        atomic(status_path, state)
        print(stamp(), 'COMPLETE', name, round(state['seconds']), flush=True)
        return name
    except BaseException as exc:
        STOP.set()
        if proc is not None:
            stop_child(proc)
        state.update(state='failed', failure=repr(exc), end=stamp(),
                     seconds=time.monotonic() - started,
                     exit_code=proc.returncode if proc is not None else None)
        atomic(status_path, state)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare', action='store_true', help='Verify CPU-only readiness; no launch.')
    ap.add_argument('--run', action='store_true', help='Launch the eight jobs serially after root schedules the slot.')
    ap.add_argument('--resume', action='store_true', help='Skip only complete and hash-matched jobs.')
    args = ap.parse_args()
    assert not (args.prepare and args.run)
    assert not args.resume or args.run
    verify_lock(require_gpu_qa=args.run)
    expected = sha(LOCK_PATH)
    assert json.loads(LOCK_PATH.read_text())['recipe']['base_argv'] == BASE
    if not args.run:
        print(json.dumps(dict(event='prepared_cpu_only', workers=1,
            models=[f'LITDAE{a}_s{s}' for a, s in ORDER], source_lock_sha256=expected,
            training_started=False, gpu_started=False)), flush=True)
        return
    for directory in ('logs', 'results', 'checkpoints'):
        (HERE / directory).mkdir(exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: STOP.set())
    with (HERE / 'results' / 'runner.lock').open('a') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = HERE / 'results' / 'launch_manifest.json'
        if launch.exists():
            prior = json.loads(launch.read_text())
            assert args.resume and prior['source_lock_sha256'] == expected and prior['base'] == BASE
        else:
            assert not args.resume, 'No previous launch to resume'
            atomic(launch, dict(start=stamp(), workers=1, source_lock_sha256=expected,
                                order=[list(item) for item in ORDER], base=BASE))
        try:
            complete = [run_one(a, s, expected, args.resume) for a, s in ORDER]
            atomic(HERE / 'results' / 'DONE.json', dict(end=stamp(), models=complete,
                                                       source_lock_sha256=expected))
            print(stamp(), 'ALL_DAE_COMPLETE', flush=True)
        except BaseException as exc:
            STOP.set()
            atomic(HERE / 'results' / 'FAIL.json', dict(end=stamp(), error=repr(exc)))
            raise


if __name__ == '__main__':
    main()
