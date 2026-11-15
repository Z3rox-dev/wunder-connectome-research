"""Build a small isolated DAE source payload; no SSH, GPU, data copy or training."""
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path('/workspace/cx')
HERE = Path(__file__).resolve().parent
DAE = ROOT / 'handoff/literature_nov09/dae'
PAYLOAD = HERE / 'dae_payload'
REMOTE_ROOT = '/workspace/cx_lit_dae_nov09'
REMOTE_PYTHON = '/workspace/cx_lit_dae_nov09_env/bin/python'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def main():
    assert not PAYLOAD.exists(), 'Refuse to overwrite a previous payload'
    PAYLOAD.mkdir()
    lock_bytes = (DAE / 'source_lock.json').read_bytes()
    lock = json.loads(lock_bytes)
    files = {Path(path): Path(path).read_bytes() for path in lock['source_hashes']}
    for path, content in files.items():
        assert sha(content) == lock['source_hashes'][str(path)], path
    files[DAE / 'source_lock.json'] = lock_bytes
    files[ROOT / 'runs/LE8T_s300.pt'] = (ROOT / 'runs/LE8T_s300.pt').read_bytes()
    originals = dict(files)
    changes = []
    for name in ('train_dae.py', 'run_queue.py', 'smoke_review.py', 'review_cpu.py'):
        path = DAE / name
        source = files[path].decode()
        source = once(source, "ROOT = Path('/workspace/cx')", f"ROOT = Path('{REMOTE_ROOT}')")
        if name == 'train_dae.py':
            source = once(source, '    verify_lock()\n', '    verify_lock(require_gpu_qa=True)\n')
            source = once(source, '    from precision import install_precision',
                          '    from path_runtime import install_paths, provenance\n    install_paths(ROOT)\n    from precision import install_precision')
            source = once(source, "        source_lock_sha256=sha(LOCK_PATH),", "        source_lock_sha256=sha(LOCK_PATH), remote_logistics=provenance(),")
        elif name == 'run_queue.py':
            source = once(source, "PY = '/venv/main/bin/python'", f"PY = '{REMOTE_PYTHON}'")
            source = once(source, 'from source_lock_guard import LOCK_PATH, sha, verify_lock',
                          'from source_lock_guard import LOCK_PATH, sha, verify_lock\nfrom path_runtime import provenance')
            source = once(source, '    import common\n', '    from path_runtime import install_paths\n    install_paths(ROOT)\n    import common\n')
            source = once(source, "                 command=cmd, source_lock_sha256=lock_hash, log=str(log_path), exit_code=None)",
                          "                 command=cmd, source_lock_sha256=lock_hash, log=str(log_path), exit_code=None,\n                 remote_logistics=provenance())")
            source = once(source, '    assert not args.resume or args.run\n    verify_lock()',
                          '    assert not args.resume or args.run\n    verify_lock(require_gpu_qa=args.run)')
        elif name == 'smoke_review.py':
            source = once(source, '    import common\n', '    import common\n    from path_runtime import install_paths\n    install_paths(ROOT)\n')
            source = once(source, '    assert torch.cuda.is_available()',
                          '    from source_lock_guard import verify_lock\n    verify_lock()\n    assert torch.cuda.is_available()')
        elif name == 'review_cpu.py':
            source = once(source, 'from common import Net, detach, EDGES, CLIP, wcorr_loss, splits',
                          'from path_runtime import install_paths\ninstall_paths(ROOT)\nfrom common import Net, detach, EDGES, CLIP, wcorr_loss, splits')
            source = once(source, "path = HERE / 'review_cpu.json'", "path = HERE / 'review_cpu_remote.json'")
            source = once(source, '        remote_code_executed=False,', '        remote_code_executed=True,')
        compile(source, name, 'exec')
        files[path] = source.encode()
    files[DAE / 'source_lock_guard.py'] = (HERE / 'dae_remote_guard.py').read_bytes()
    config = files[DAE / 'cx_literature_dae.conf'].decode()
    config = config.replace('/venv/main/bin/python', REMOTE_PYTHON).replace('/workspace/cx', REMOTE_ROOT)
    # Interpreter contains /workspace/cx as prefix, so repair an unintended double prefix.
    config = config.replace(REMOTE_ROOT + '_lit_dae_nov09_env', '/workspace/cx_lit_dae_nov09_env')
    config = once(config, 'MKL_NUM_THREADS="1"',
                  'MKL_NUM_THREADS="1",PYTHONNOUSERSITE="1",LD_LIBRARY_PATH="/workspace/cx_lit_dae_nov09_env/lib",'
                  f'TORCHINDUCTOR_CACHE_DIR="{REMOTE_ROOT}/cache/torchinductor",TRITON_CACHE_DIR="{REMOTE_ROOT}/cache/triton",TMPDIR="{REMOTE_ROOT}/tmp"')
    files[DAE / 'cx_literature_dae.conf'] = config.encode()
    additions = {
        DAE / 'path_runtime.py': HERE / 'dae_path_runtime.py',
        DAE / 'compare_remote_smoke.py': HERE / 'compare_dae_remote_smoke.py',
        ROOT / 'finalize_remote.py': HERE / 'finalize_dae_remote.py',
    }
    for destination, source in additions.items():
        files[destination] = source.read_bytes()
    for name in ('dataset_equivalence.json', 'local_dataset_hashes.json', 'remote_dataset_hashes.json'):
        files[ROOT / 'provenance' / name] = (HERE / name).read_bytes()
    records = {}
    for path, data in files.items():
        relative = path.relative_to(ROOT)
        destination = PAYLOAD / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        original = originals.get(path)
        records[str(relative)] = dict(remote_sha256=sha(data), bytes=len(data),
                                     canonical_sha256=None if original is None else sha(original),
                                     byte_identical=original == data)
        if original is not None and original != data:
            changes.extend(difflib.unified_diff(original.decode().splitlines(True), data.decode().splitlines(True),
                                                fromfile=str(path), tofile=REMOTE_ROOT + '/' + str(relative)))
        elif original is None and path.suffix == '.py':
            changes.extend(difflib.unified_diff([], data.decode().splitlines(True),
                                                fromfile='/dev/null', tofile=REMOTE_ROOT + '/' + str(relative)))
    for original in lock['math_sources_verified_against_gpu_report']:
        assert files[Path(original)] == originals[Path(original)]
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    canonical_source_lock_sha256=sha(lock_bytes), remote_root=REMOTE_ROOT,
                    remote_interpreter=REMOTE_PYTHON, files=records,
                    changes='Only relocation, provenance, read-only input policy and dual-lock orchestration; no mathematical-source edits.')
    (PAYLOAD / 'payload_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (HERE / 'dae_relocation.diff').write_text(''.join(changes))
    archive = HERE / 'dae_payload.tar'
    with tarfile.open(archive, 'x') as tar:
        for path in sorted(PAYLOAD.rglob('*')):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(PAYLOAD)), recursive=False)
    print(json.dumps(dict(status='PREPARED_LOCAL_PAYLOAD_ONLY', files=len(records), bytes=archive.stat().st_size,
                          tar=str(archive), tar_sha256=sha(archive.read_bytes()), diff=str(HERE / 'dae_relocation.diff'))))


if __name__ == '__main__':
    main()
