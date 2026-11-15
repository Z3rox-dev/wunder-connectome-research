"""CPU-only, fail-closed verification for the prepared DAE campaign."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK_PATH = HERE / 'source_lock.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat_record(path):
    path = Path(path)
    st = path.stat()
    return dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                inode=st.st_ino, device=st.st_dev)


def verify_lock():
    lock = json.loads(LOCK_PATH.read_text())
    assert lock['schema'] == 1 and lock['campaign'] == 'DAE_alpha0_alpha1_four_seeds'
    for path, expected in lock['source_hashes'].items():
        assert sha(path) == expected, f'DAE source lock mismatch: {path}'
    for record in lock['data_stat_records']:
        assert stat_record(record['path']) == record, f'DAE input file changed: {record["path"]}'
    qa = json.loads((HERE / 'smoke_review_private_cleared_trace.json').read_text())
    assert qa['status'] == 'PASS' and qa['pool'] == 'private'
    assert qa['retain_last_o_diagnostic'] is False
    for path in lock['math_sources_verified_against_gpu_report']:
        assert qa['source_hashes'][path] == lock['source_hashes'][path], f'Untested DAE math source: {path}'
    for alpha in (0, 1):
        assert qa[f'eager_graph_40_alpha{alpha}']['bitwise_equal'] is True
        assert qa[f'graph_alpha{alpha}']['accumulate_grad_stream_warning_count'] == 0
    assert json.loads((HERE / 'lifetime_comparison.json').read_text())['status'] == 'PASS'
    return lock


if __name__ == '__main__':
    checked = verify_lock()
    print(json.dumps(dict(status='SOURCE_LOCK_PASS', files=len(checked['source_hashes']), gpu_used=False)))
