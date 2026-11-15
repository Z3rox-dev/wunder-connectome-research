"""Small read-only numerical probe of legacy LE8T cache, no global inference."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path('/workspace/cx')
sys.path.insert(0, str(ROOT))
import common

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
u = np.load(ROOT / 'data/valid_unit.npy')
r = np.abs(u[:, None] - np.array([.125, .241, .469, .657])).argmin(1)
ids = np.array([np.flatnonzero(r == j)[0] for j in range(4)])
x = np.load(ROOT / 'data/valid_x.npy', mmap_mode='r')
y = np.array(np.load(ROOT / 'data/valid_y.npy', mmap_mode='r')[ids])
m = np.array(np.load(ROOT / 'data/valid_m.npy', mmap_mode='r')[ids], dtype=bool)
m[:, :99] = False
with np.load('/dev/shm/q_LE8T_s300.npz') as z:
    legacy = z['v'][ids].astype(np.float32)
ckpath = ROOT / 'runs/LE8T_s300.pt'
ck = torch.load(ckpath, map_location='cpu', weights_only=False)
model = common.Net(ck['dscale'], **ck['cfg']).cuda()
model.load_state_dict(ck['sd'])

def diff(a, b):
    d = a.astype(np.float64) - b
    s = d[m]
    return dict(rmse=float(np.sqrt(np.mean(d*d))), max_abs=float(np.max(abs(d))),
                scored_rmse=float(np.sqrt(np.mean(s*s))), scored_max_abs=float(np.max(abs(s))),
                fp16_equal=float(np.mean(a.astype(np.float16) == b.astype(np.float16))))

report = dict(ids=ids.tolist(), model='LE8T_s300.pt',
              checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),
              history_final=ck.get('hist', [None])[-1],
              legacy_score=float(common.score(y, legacy, m)[0]), cases={}, pairwise={})
outputs = {}
for fast, chunk in [(True, 1000), (False, 1000), (True, 5000), (False, 5000)]:
    name = f'fast{int(fast)}_chunk{chunk}_bs4'
    common.FASTSCAN[0] = fast
    start = time.monotonic()
    p = common.predict(model, x, ids, bs=4, chunk=chunk)
    outputs[name] = p
    report['cases'][name] = dict(seconds=time.monotonic()-start, vs_legacy=diff(p, legacy),
                                score=float(common.score(y, p, m)[0]))
    print(name, json.dumps(report['cases'][name]), flush=True)
for a, b in [('fast0_chunk1000_bs4', 'fast1_chunk1000_bs4'),
             ('fast0_chunk5000_bs4', 'fast1_chunk5000_bs4'),
             ('fast1_chunk5000_bs4', 'fast1_chunk1000_bs4')]:
    report['pairwise'][a+'__'+b] = diff(outputs[a], outputs[b])
report['peak_allocated_mb'] = torch.cuda.max_memory_allocated()/2**20
out = ROOT / 'handoff/nov09_eval/cache_numerics.json'
out.write_text(json.dumps(report, indent=2)+'\n')
np.savez(ROOT / 'handoff/nov09_eval/cache_numerics_preds.npz', ids=ids, legacy=legacy, **outputs)
print('REPORT', out, flush=True)
