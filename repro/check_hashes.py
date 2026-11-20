"""Compare SHA256 of the regenerated data arrays with the fingerprints recorded during the competition
(cx/handoff/.../dataset_equivalence.json). Usage: check_hashes.py DATA_DIR REFERENCE_JSON [names...]"""
import hashlib
import json
import sys
from pathlib import Path

data, ref = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())['files']
names = sys.argv[3:] or list(ref)
ok = True
for n in names:
    p = data / n
    if not p.exists():
        print(f'{n:24s} MISSING'); ok = False; continue
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    same = h.hexdigest() == ref[n]['sha256']
    ok &= same
    print(f'{n:24s} {"IDENTICAL" if same else "DIFFERENT"}  {h.hexdigest()[:16]}', flush=True)
print('ALL_IDENTICAL' if ok else 'SOME_DIFFER')
