"""Finalize read-only data links and logistic lock; never runs training/CUDA."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/workspace/cx_lit_dae_nov09')
HERE = ROOT / 'handoff/literature_nov09/dae'
ENV = Path('/workspace/cx_lit_dae_nov09_env')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert Path(sys.executable).resolve() == (ENV / 'bin/python').resolve()
    destination = HERE / 'remote_logistics_manifest.json'
    assert not destination.exists(), 'Refuse to overwrite remote logistical lock'
    payload_path = ROOT / 'payload_manifest.json'
    payload = json.loads(payload_path.read_text())
    scientific_path = HERE / 'source_lock.json'
    scientific = json.loads(scientific_path.read_text())
    assert sha(scientific_path) == payload['canonical_source_lock_sha256']
    env_report_path = ENV / 'provenance/verified_environment.json'
    env_manifest_path = ENV / 'provenance/clone_manifest.json'
    env_report = json.loads(env_report_path.read_text())
    assert env_report['status'] == 'PASS'
    assert env_report['clone_manifest_sha256'] == sha(env_manifest_path)
    evidence = {}
    for key, name in [('equivalence', 'dataset_equivalence.json'),
                      ('local', 'local_dataset_hashes.json'), ('remote', 'remote_dataset_hashes.json')]:
        path = ROOT / 'provenance' / name
        evidence[key] = dict(path=str(path), sha256=sha(path))
    equivalent = json.loads(Path(evidence['equivalence']['path']).read_text())
    remote = json.loads(Path(evidence['remote']['path']).read_text())
    assert equivalent['status'] == 'PASS' and len(equivalent['files']) == 9
    data_records = []
    (ROOT / 'data').mkdir(exist_ok=True)
    for name, record in remote['files'].items():
        assert equivalent['files'][name]['sha256'] == record['sha256']
        target = Path(record['path'])
        assert target == Path('/workspace/cx/data') / name
        st = target.stat()
        assert (st.st_size, st.st_mtime_ns, st.st_ino) == (record['bytes'], record['mtime_ns'], record['inode']), name
        link = ROOT / 'data' / name
        assert not link.exists() and not link.is_symlink(), link
        link.symlink_to(target)
        data_records.append(dict(path=str(link.resolve()), bytes=st.st_size,
                                 mtime_ns=st.st_mtime_ns, inode=st.st_ino, device=st.st_dev))
    relocated = {}
    for original, canonical_hash in scientific['source_hashes'].items():
        relative = str(Path(original).relative_to('/workspace/cx'))
        actual_path = ROOT / relative
        actual_hash = sha(actual_path)
        assert actual_hash == payload['files'][relative]['remote_sha256']
        relocated[original] = dict(remote_path=str(actual_path), canonical_sha256=canonical_hash,
                                   remote_sha256=actual_hash, byte_identical=actual_hash == canonical_hash)
    extras = {str(ROOT / name): record['remote_sha256'] for name, record in payload['files'].items()
              if str(Path('/workspace/cx') / name) not in scientific['source_hashes']}
    extras[str(payload_path)] = sha(payload_path)
    for path, expected in extras.items():
        assert sha(path) == expected, path
    for original in scientific['math_sources_verified_against_gpu_report']:
        assert relocated[original]['byte_identical'], original
    for subdir in ('cache/torchinductor', 'cache/triton', 'tmp', 'handoff/literature_nov09/dae/logs',
                   'handoff/literature_nov09/dae/results', 'handoff/literature_nov09/dae/checkpoints'):
        (ROOT / subdir).mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=1, campaign=scientific['campaign'],
        created_utc=datetime.now(timezone.utc).isoformat(), remote_root=str(ROOT),
        canonical_source_lock_sha256=sha(scientific_path),
        explanation='Canonical scientific lock preserved byte-for-byte; actual remote paths/inodes and changed orchestration wrappers are verified separately.',
        relocated_sources=relocated, extra_source_hashes=extras,
        data_stat_records=data_records, data_sha256={name: r['sha256'] for name, r in remote['files'].items()},
        dataset_evidence=evidence,
        environment=dict(interpreter=str(ENV / 'bin/python'), report_path=str(env_report_path),
                         report_sha256=sha(env_report_path), clone_manifest_path=str(env_manifest_path),
                         clone_manifest_sha256=sha(env_manifest_path), required_environment=env_report['required_environment']),
        training_started=False, gpu_smoke_required=True, evaluation_location='original local box only')
    with destination.open('x') as f:
        f.write(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(status='LOGISTICS_PREPARED_CPU_ONLY', manifest=str(destination),
                          sha256=sha(destination), data_links=len(data_records), training_started=False)))


if __name__ == '__main__':
    main()
