"""Strict cross-host comparison of the already-fixed local DAE smoke trace."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    local_path = HERE / 'smoke_review_private_cleared_trace.json'
    remote_path = HERE / 'smoke_review_remote_private.json'
    local, remote = [json.loads(p.read_text()) for p in (local_path, remote_path)]
    out = HERE / 'remote_local_smoke_comparison.json'
    assert not out.exists(), 'Do not overwrite a previous cross-host comparison'
    checks = {key: local[key] == remote[key] for key in
              ('status', 'pool', 'torch', 'gpu', 'retain_last_o_diagnostic', 'batch',
               'chunk', 'optimizer_updates_per_arm', 'alpha_values', 'data',
               'reconstruction_formula', 'capture_noise_rng', 'graph_source')}
    for key in local:
        if key.startswith(('canonical_alpha0_', 'eval_', 'alpha0_', 'alpha1_')):
            checks[key] = local[key] == remote.get(key)
    for alpha in (0, 1):
        key = f'graph_alpha{alpha}'
        for field in ('update_trace', 'first_loss', 'last_loss', 'final_state_sha256',
                      'final_eval_sha256', 'decoder_optimizer_and_capture',
                      'accumulate_grad_stream_warning_count'):
            checks[f'{key}.{field}'] = local[key][field] == remote[key][field]
        key = f'eager_graph_40_alpha{alpha}'
        checks[f'{key}.bitwise_equal'] = local[key]['bitwise_equal'] is True and remote[key]['bitwise_equal'] is True
    checks['status_PASS'] = local['status'] == remote['status'] == 'PASS'
    result = dict(status='PASS_BITWISE_LOCAL_REMOTE' if all(checks.values()) else 'FAIL',
                  matching_checks=checks, local_smoke_sha256=sha(local_path),
                  remote_smoke_sha256=sha(remote_path),
                  logistics_manifest_sha256=sha(HERE / 'remote_logistics_manifest.json'),
                  policy='Exact comparison fixed before the remote result; no tolerance fitted to outcomes.',
                  ignored_fields='runtime, allocator peaks, source paths and relocated wrapper hashes')
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    assert result['status'] == 'PASS_BITWISE_LOCAL_REMOTE', 'Remote execution differs from local golden trace; review before training'


if __name__ == '__main__':
    main()
