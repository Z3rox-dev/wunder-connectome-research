"""Reviewed continuation after the original two-worker queue stopped.

Uses one GPU worker. Completed seed/arm pairs are retained; the pre-evaluation
failed attempt is archived before an identical-seed retry. No seed selection.
"""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace/cx')
sys.path.insert(0, str(HERE))
import run_queue as queue


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    os.environ['CX_PRIVATE_POOLS'] = '1'
    with (HERE/'results/continuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = queue.hashes()
        manifest = HERE/'results/continuation_manifest.json'
        assert not manifest.exists(), 'Existing continuation must be reviewed before another retry.'
        # A successful safety/parity audit is required, not inferred from time.
        clearance = HERE/'diagnostics/continuation_clearance.json'
        check = json.loads(clearance.read_text())
        assert check['approved'] and check['wrapper_sha256'] == sha(HERE/'train_rdrop.py')
        assert check['training_source_hashes'] == expected
        for audit in check['numerical_and_stress_checks']:
            assert sha(audit['path']) == audit['sha256'], 'Reviewed diagnostic changed.'
        record = dict(start=queue.stamp(),workers=1,source_hashes=expected,
            clearance=str(clearance),clearance_sha256=sha(clearance),
            order=[f'LITRD{a}_s{s}' for s in (300,400,500,600) for a in (0,1)],
            preserved=[],archived=[],completed=[])
        manifest.write_text(json.dumps(record,indent=2)+'\n')
        for seed in (300,400,500,600):
            for alpha in (0,1):
                name = f'LITRD{alpha}_s{seed}'
                status = HERE/'results'/f'{name}.status.json'
                if status.exists():
                    old = json.loads(status.read_text())
                    if old['state'] == 'complete':
                        assert old['exit_code'] == 0
                        assert all((ROOT/'runs'/f'{name}{s}').exists() for s in ('.pt','_last.pt'))
                        record['preserved'].append(dict(name=name,status_sha256=sha(status),
                            checkpoint_sha256=sha(ROOT/'runs'/f'{name}.pt')))
                        record['completed'].append(name)
                        manifest.write_text(json.dumps(record,indent=2)+'\n')
                        print(queue.stamp(),'PRESERVE_COMPLETED',name,flush=True)
                        continue
                    assert name == 'LITRD0_s300' and old['state'] == 'failed', 'Unreviewed prior attempt.'
                    assert not any((ROOT/'runs'/f'{name}{s}').exists() for s in ('.pt','_last.pt'))
                    archive = HERE/'diagnostics/failed_attempt1'
                    archive.mkdir(exist_ok=True)
                    paths = [status,HERE/'logs'/f'{name}.log',
                        ROOT/'runs'/f'{name}.research.json',ROOT/'runs'/f'{name}.precision.json']
                    for p in paths:
                        assert p.exists() and not (archive/p.name).exists()
                        digest = sha(p)
                        shutil.move(str(p),str(archive/p.name))
                        record['archived'].append(dict(path=str(archive/p.name),sha256=digest))
                    manifest.write_text(json.dumps(record,indent=2)+'\n')
                queue.run(alpha,seed,expected)
                record['completed'].append(name)
                manifest.write_text(json.dumps(record,indent=2)+'\n')
        record['end'] = queue.stamp()
        manifest.write_text(json.dumps(record,indent=2)+'\n')
        (HERE/'results/DONE.json').write_text(json.dumps(dict(end=record['end'],models=record['completed']),indent=2)+'\n')
        print(queue.stamp(),'ALL_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
