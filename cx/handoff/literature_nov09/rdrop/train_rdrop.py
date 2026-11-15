"""Isolated, guarded adaptation of the canonical CUDA-graph trainer."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/workspace/cx')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT/'handoff/nov09_pipeline'))
os.chdir(ROOT)
from method import two_view_loss, GRAPH_BODY
from precision import install_precision

RD_ALPHA = float(os.environ.get('CX_RD_ALPHA', '1'))
assert RD_ALPHA in (0., 1.)
PRIVATE_POOLS = os.environ.get('CX_PRIVATE_POOLS', '0') == '1'
install_precision('control', True)
path = ROOT/'train.py'
source = path.read_text()
needle = 'a = ap.parse_args()'
assert source.count(needle) == 1
source = source.replace(needle, needle + '''
assert a.graph == 1 and a.nb == 15 and a.dist == 1 and a.amp == 1
assert a.kd == 0 and not a.rblab and not a.tick and not a.crps
assert a.odrop == .1 and a.drop == 0 and a.fdrop == 0
assert a.unmix == 1 and a.cell == 'mingru-H192'
''')
needle = 'odrop=a.odrop, innoise=a.innoise'
assert source.count(needle) == 1
source = source.replace(needle, 'innoise=a.innoise')
start = source.index('        def _body(s, first):')
end = source.index('        def batch(s, x, y, w, M2, tch, rbl, kdr, yce=None):', start)
source = source[:start] + GRAPH_BODY + source[end:]
if PRIVATE_POOLS:
    marker = 's.g = {}; pool = torch.cuda.graph_pool_handle()'
    assert source.count(marker) == 1
    source = source.replace(marker, 's.g = {}')
    marker = 'with torch.cuda.graph(g, pool=pool, capture_error_mode=' 
    assert source.count(marker) == 1
    source = source.replace(marker, 'with torch.cuda.graph(g, capture_error_mode=')
    marker = '            ns = detach(ns)\n            loss.backward()'
    assert source.count(marker) == 1
    source = source.replace(marker, '            ns = detach(ns)\n            model.last_o = None\n            loss.backward()')
name = sys.argv[sys.argv.index('--name')+1]
meta = dict(method='R-Drop output-locked p=.1', alpha=RD_ALPHA,
    private_cuda_pools=PRIVATE_POOLS, clear_last_o_after_forward=PRIVATE_POOLS,
    wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    train_amp=1, eval_amp=True, eval_bs=int(os.environ.get('CX_EVAL_BS', '16')),
    source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    transformed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    common_sha256=hashlib.sha256((ROOT/'common.py').read_bytes()).hexdigest(),
    method_sha256=hashlib.sha256((HERE/'method.py').read_bytes()).hexdigest())
(ROOT/'runs'/f'{name}.research.json').write_text(json.dumps(meta, indent=2)+'\n')
(ROOT/'runs'/f'{name}.precision.json').write_text(json.dumps(dict(mode='control',train_amp=1,eval_amp=True,unmix_fp32=False),indent=2)+'\n')
print('RESEARCH', json.dumps(meta), flush=True)
exec(compile(source, str(path)+':rdrop', 'exec'), dict(__name__='__main__', __file__=str(path),
    two_view_loss=two_view_loss, RD_ALPHA=RD_ALPHA))
