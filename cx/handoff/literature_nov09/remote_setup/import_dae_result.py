"""Import one COMPLETE remote DAE job atomically; publish its status last.

Original checkpoint/research/status bytes retain remote paths and provenance.
No training, evaluator, journal or remote mutation is performed here.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

ROOT = Path('/workspace/cx')
DAE = ROOT / 'handoff/literature_nov09/dae'
HERE = Path(__file__).resolve().parent
REMOTE = Path('/workspace/cx_lit_dae_nov09')
HOST = 'root@ssh6.vast.ai'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ConnectTimeout=15', '-p', '35988', HOST]
LOCK_SHA = '79cf6af23228ecbe8e43413be8707529ac16cc3bd3d1f740aa4a67af7ba38490'
LOGISTICS_SHA = 'b6ef341244d3817c89bae52324670a4456b593b8676f224125ec9fd3c572822f'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = Path(str(path) + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', required=True)
    args = ap.parse_args()
    name = args.name
    assert re.fullmatch(r'LITDAE[01]_s(?:300|400|500|600)', name), name
    assert sha(DAE / 'source_lock.json') == LOCK_SHA
    relative_dae = Path('handoff/literature_nov09/dae')
    status_rel = relative_dae / 'results' / f'{name}.status.json'
    source_script = '''import hashlib,json,sys
from pathlib import Path
r=Path('/workspace/cx_lit_dae_nov09'); d=r/'handoff/literature_nov09/dae'; n=sys.argv[1]
s=d/'results'/f'{n}.status.json'; status=json.loads(s.read_text())
assert status['state']=='complete' and status['exit_code']==0
expected={r/'runs'/f'{n}{suffix}' for suffix in ('.pt','_last.pt','.research.json','.precision.json')}
expected.add(d/'checkpoints'/f'{n}_aux_last.pt')
assert set(map(Path,status['output_hashes']))==expected
files={str(Path(p).relative_to(r)):h for p,h in status['output_hashes'].items()}
log=Path(status['log']);assert log==d/'logs'/f'{n}.log'
for p in (s,log,d/'remote_logistics_manifest.json',d/'remote_local_smoke_comparison.json'):
 files[str(p.relative_to(r))]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps({'status':status,'files':files}))'''
    command = shlex.join(['python3', '-c', source_script, name])
    response = subprocess.run(SSH + [command], text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, check=True, timeout=90)
    captured = json.loads(response.stdout)
    status = captured['status']
    assert status['name'] == name and status['source_lock_sha256'] == LOCK_SHA
    assert status['remote_logistics']['origin'] == 'remote_existing_vast_instance'
    assert status['remote_logistics']['logistics_manifest_sha256'] == LOGISTICS_SHA
    file_hashes = captured['files']
    remote_manifest_rel = relative_dae / 'remote_logistics_manifest.json'
    assert file_hashes[str(remote_manifest_rel)] == LOGISTICS_SHA
    store = HERE / 'imports'
    stage = store / 'staging' / name
    stage.mkdir(parents=True, exist_ok=True)
    ssh_transport = shlex.join(SSH[:-1])
    subprocess.run(['rsync', '-a', '--checksum', '--partial', '--files-from=-',
                    '-e', ssh_transport, HOST + ':' + str(REMOTE) + '/', str(stage) + '/'],
                   input='\n'.join(sorted(file_hashes)) + '\n', text=True, check=True, timeout=180)
    for relative, digest in file_hashes.items():
        assert sha(stage / relative) == digest, f'Transfer hash mismatch: {relative}'
    assert json.loads((stage / status_rel).read_text()) == status
    research = json.loads((stage / 'runs' / f'{name}.research.json').read_text())
    assert research['source_lock_sha256'] == LOCK_SHA
    assert research['remote_logistics']['logistics_manifest_sha256'] == LOGISTICS_SHA
    comparison = json.loads((stage / relative_dae / 'remote_local_smoke_comparison.json').read_text())
    assert comparison['status'] == 'PASS_BITWISE_LOCAL_REMOTE'
    assert comparison['logistics_manifest_sha256'] == LOGISTICS_SHA

    # Checkpoint/auxiliary strict CPU validation before publishing anything.
    for key in ('TORCH_NT', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    import sys
    sys.path.insert(0, str(ROOT))
    import torch
    import common
    torch.set_num_threads(1)
    for suffix in ('.pt', '_last.pt'):
        ck = torch.load(stage / 'runs' / f'{name}{suffix}', map_location='cpu', weights_only=False)
        assert not any('decoder' in key or key.startswith('dae_') for key in ck['sd'])
        model = common.Net(ck['dscale'], **ck['cfg'])
        model.load_state_dict(ck['sd'], strict=True)
        del model, ck
    aux = torch.load(stage / relative_dae / 'checkpoints' / f'{name}_aux_last.pt',
                     map_location='cpu', weights_only=False)
    assert aux['alpha'] == int(name[len('LITDAE')])
    assert aux['stats_sha256'] == sha(DAE / 'train64_stats.json')
    assert tuple(aux['sd']['weight'].shape) == (112, 192)
    assert not torch.cuda.is_initialized()

    destinations = {}
    for relative in file_hashes:
        if relative == str(status_rel):
            continue
        if relative.endswith(('remote_logistics_manifest.json', 'remote_local_smoke_comparison.json')):
            target = store / 'provenance' / Path(relative).name
        else:
            target = ROOT / relative
        destinations[relative] = target
    # Validate all pre-existing destinations before the first promotion.
    local_status = ROOT / status_rel
    for relative, target in {**destinations, str(status_rel): local_status}.items():
        assert not target.exists() or sha(target) == file_hashes[relative], f'Refuse overwrite: {target}'
    for relative, target in destinations.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.replace(stage / relative, target)
        assert sha(target) == file_hashes[relative]
    record = dict(name=name, imported_utc=datetime.now(timezone.utc).isoformat(),
                  remote_root=str(REMOTE), host_alias='ssh6.vast.ai:35988',
                  original_remote_status_sha256=file_hashes[str(status_rel)],
                  original_metadata_preserved=True, canonical_source_lock_sha256=LOCK_SHA,
                  remote_logistics_sha256=LOGISTICS_SHA,
                  files={str(target): file_hashes[relative] for relative, target in destinations.items()},
                  status_publication='LAST, after all artifacts and this record are verified', gpu_used=False)
    receipt = store / f'{name}.import.json'
    if not receipt.exists():
        atomic_json(receipt, record)
    else:
        old = json.loads(receipt.read_text())
        assert old['files'] == record['files'] and old['original_remote_status_sha256'] == record['original_remote_status_sha256']
    local_status.parent.mkdir(parents=True, exist_ok=True)
    if not local_status.exists():
        os.replace(stage / status_rel, local_status)
    assert sha(local_status) == file_hashes[str(status_rel)]
    print(json.dumps(dict(status='IMPORTED_COMPLETE_STATUS_LAST', name=name,
                          receipt=str(receipt), checkpoint_sha256=sha(ROOT / 'runs' / f'{name}.pt'), gpu_used=False)))


if __name__ == '__main__':
    main()
