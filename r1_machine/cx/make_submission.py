"""Package 1-layer GRU checkpoint(s) into a submission dir + zip (numpy-only stacked-ensemble inference)."""
import sys, os, zipfile, numpy as np
from npgru import weights_from_ckpt
out = sys.argv[1]; ckpts = sys.argv[2:]
os.makedirs(out, exist_ok=True)
arrs = {'n_models': np.asarray(len(ckpts))}
for i, c in enumerate(ckpts):
    w = weights_from_ckpt(c); assert int(w['layers']) == 1 and 'Wp' not in w
    for k, v in w.items(): arrs[f'm{i}_{k}'] = np.asarray(v, np.float32) if not np.isscalar(v) else np.asarray(v)
np.savez(os.path.join(out, 'weights.npz'), **arrs)
src = open('/workspace/cx/npens.py').read().split('import numpy as np', 1)[1]
sol = '''"""Alfa Connectome submission: stacked ensemble of small streaming GRUs in pure numpy (1 thread, deterministic)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
np.seterr(all="ignore")''' + src + '''

class PredictionModel:
    def __init__(self):
        z = np.load(str(Path(__file__).resolve().parent / "weights.npz"))
        ws = []
        for i in range(int(z["n_models"])):
            p = "m%d_" % i
            ws.append({k[len(p):]: z[k] for k in z.files if k.startswith(p)})
        self.net = NpEns(ws)
        self.seq = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix
            self.net.reset()
        x = data_point.state
        if x.dtype != np.float32:
            x = x.astype(np.float32)
        y = self.net.step(x)
        if not data_point.need_prediction:
            return None
        a = float(y[0]); b = float(y[1])
        if not (-2.0 <= a <= 2.0 and -2.0 <= b <= 2.0):          # also catches NaN / inf
            y = np.clip(np.nan_to_num(y, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)
            if not np.isfinite(self.net.h).all():                  # never expected; keeps later rows valid
                self.net.reset()
        return y.astype(np.float32, copy=False)
'''
open(os.path.join(out, 'solution.py'), 'w').write(sol)
with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ('solution.py', 'weights.npz'): z.write(os.path.join(out, f), f)
print('zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
