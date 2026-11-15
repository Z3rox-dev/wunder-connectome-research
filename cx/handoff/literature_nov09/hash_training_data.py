"""Stream immutable dataset fingerprints without loading arrays or using CUDA."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

NAMES = ('train_x.npy', 'train_y.npy', 'train_pm.npy', 'train_unit.npy',
         'valid_x.npy', 'valid_y.npy', 'valid_m.npy', 'valid_unit.npy',
         'lt_cluster_valid.npy')

p = argparse.ArgumentParser()
p.add_argument('--data', default='/workspace/cx/data')
p.add_argument('--out', required=True)
a = p.parse_args()
out = Path(a.out)
assert not out.exists(), f'Refuse overwrite: {out}'
out.parent.mkdir(parents=True, exist_ok=True)
report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'files': {}}
for name in NAMES:
    path = Path(a.data) / name
    before = path.stat()
    started = time.monotonic()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns, before.st_ino) == (
        after.st_size, after.st_mtime_ns, after.st_ino), f'Changed while reading: {path}'
    record = {'path': str(path), 'bytes': before.st_size, 'sha256': digest.hexdigest(),
              'mtime_ns': before.st_mtime_ns, 'inode': before.st_ino,
              'seconds': time.monotonic() - started}
    report['files'][name] = record
    print(json.dumps({'file': name, **record}), flush=True)
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'completed': str(out), 'files': len(report['files'])}), flush=True)
