"""Isolated precision-audit launcher; production train.py is never modified.

Fixes GraphStep's hardcoded bf16 autocast to respect --amp.
CX_PRECISION_MODE=frontend preserves bf16 training but computes Unmix in fp32.
CX_PRECISION_MODE=full requires --amp 0 and evaluates in fp32 (the default).
CX_PRECISION_MODE=control preserves the original bf16 path for fresh controls.
CX_EVAL_AMP can explicitly override evaluation precision. Sidecar metadata next
to each checkpoint name records the mode; common.py and train.py stay unchanged.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path('/workspace/cx')
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import common
sys.path.insert(0, str(Path(__file__).resolve().parent))
from precision import install_precision

mode = os.environ.get('CX_PRECISION_MODE', 'full')
assert mode in ('full', 'frontend', 'control')
amp = int(sys.argv[sys.argv.index('--amp')+1]) if '--amp' in sys.argv else 1
if mode == 'full':
    assert amp == 0, 'Full fp32 requires explicit --amp 0.'
else:
    assert amp == 1, 'Frontend/control requires --amp 1 (or default).'
eval_amp = os.environ.get('CX_EVAL_AMP', str(amp)) != '0'
install_precision(mode, eval_amp)

path = ROOT / 'train.py'
source = path.read_text()
old = "with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):"
assert source.count(old) == 1, 'GraphStep changed; review the replacement before running.'
source = source.replace(old, "with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):")
metadata = dict(mode=mode, train_amp=amp, eval_amp=eval_amp, eval_bs=int(os.environ.get('CX_EVAL_BS','64')), unmix_fp32=(mode in ('frontend', 'full')),
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), graph_respects_amp=True)
name = sys.argv[sys.argv.index('--name')+1]
(ROOT / 'runs' / (name + '.precision.json')).write_text(json.dumps(metadata,indent=2)+'\n')
print('PRECISION_AUDIT ' + json.dumps(metadata), flush=True)
exec(compile(source, str(path) + ':precision_fixed', 'exec'), dict(__name__='__main__', __file__=str(path)))
