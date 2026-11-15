"""Verify canonical scientific lock plus separately attested remote logistics."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCK_PATH = HERE / 'source_lock.json'
REMOTE_LOCK_PATH = HERE / 'remote_logistics_manifest.json'
CANONICAL_LOCK_SHA = '79cf6af23228ecbe8e43413be8707529ac16cc3bd3d1f740aa4a67af7ba38490'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat_record(path):
    path = Path(path)
    st = path.stat()
    return dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                inode=st.st_ino, device=st.st_dev)


def verify_lock(require_gpu_qa=False):
    assert sha(LOCK_PATH) == CANONICAL_LOCK_SHA, 'Canonical scientific lock changed'
    lock = json.loads(LOCK_PATH.read_text())
    manifest = json.loads(REMOTE_LOCK_PATH.read_text())
    assert manifest['schema'] == 1 and manifest['campaign'] == lock['campaign']
    assert manifest['remote_root'] == str(ROOT)
    assert manifest['canonical_source_lock_sha256'] == CANONICAL_LOCK_SHA
    assert set(manifest['relocated_sources']) == set(lock['source_hashes'])
    for original, record in manifest['relocated_sources'].items():
        assert record['canonical_sha256'] == lock['source_hashes'][original]
        assert sha(record['remote_path']) == record['remote_sha256'], record['remote_path']
        if record['byte_identical']:
            assert record['remote_sha256'] == record['canonical_sha256']
    for path, expected in manifest['extra_source_hashes'].items():
        assert sha(path) == expected, path
    for original in lock['math_sources_verified_against_gpu_report']:
        record = manifest['relocated_sources'][original]
        assert record['byte_identical'], f'Mathematical source was changed: {original}'
    for record in manifest['data_stat_records']:
        assert stat_record(record['path']) == record, f'Remote data changed: {record["path"]}'
    for item in manifest['dataset_evidence'].values():
        assert sha(item['path']) == item['sha256']
    eq = json.loads(Path(manifest['dataset_evidence']['equivalence']['path']).read_text())
    assert eq['status'] == 'PASS' and len(eq['files']) == 9
    assert all(v['identical'] for v in eq['files'].values())
    for name, expected in eq['files'].items():
        assert manifest['data_sha256'][name] == expected['sha256']
        link = ROOT / 'data' / name
        assert link.is_symlink() and link.resolve() == Path('/workspace/cx/data') / name
    environment = manifest['environment']
    assert sha(environment['report_path']) == environment['report_sha256']
    assert sha(environment['clone_manifest_path']) == environment['clone_manifest_sha256']
    assert str(Path(sys.executable).resolve()) == str(Path(environment['interpreter']).resolve())
    assert json.loads(Path(environment['report_path']).read_text())['status'] == 'PASS'
    for key, value in environment['required_environment'].items():
        assert os.environ.get(key) == value, f'Remote environment differs: {key}'
    qa = json.loads((HERE / 'smoke_review_private_cleared_trace.json').read_text())
    assert qa['status'] == 'PASS' and qa['pool'] == 'private'
    assert qa['retain_last_o_diagnostic'] is False
    for original in lock['math_sources_verified_against_gpu_report']:
        assert qa['source_hashes'][original] == lock['source_hashes'][original]
    for alpha in (0, 1):
        assert qa[f'eager_graph_40_alpha{alpha}']['bitwise_equal']
        assert qa[f'graph_alpha{alpha}']['accumulate_grad_stream_warning_count'] == 0
    assert json.loads((HERE / 'lifetime_comparison.json').read_text())['status'] == 'PASS'
    if require_gpu_qa:
        comparison_path = HERE / 'remote_local_smoke_comparison.json'
        comparison = json.loads(comparison_path.read_text())
        assert comparison['status'] == 'PASS_BITWISE_LOCAL_REMOTE'
        assert comparison['logistics_manifest_sha256'] == sha(REMOTE_LOCK_PATH)
        assert comparison['local_smoke_sha256'] == sha(HERE / 'smoke_review_private_cleared_trace.json')
        assert comparison['remote_smoke_sha256'] == sha(HERE / 'smoke_review_remote_private.json')
        assert all(comparison['matching_checks'].values())
    return lock


if __name__ == '__main__':
    checked = verify_lock()
    print(json.dumps(dict(status='REMOTE_SOURCE_LOCK_PASS', files=len(checked['source_hashes']),
                          mathematical_sources_byte_identical=True, gpu_used=False)))
