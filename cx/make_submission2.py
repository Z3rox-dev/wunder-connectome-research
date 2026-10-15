"""Package ONE multi-layer GRU checkpoint (categorical head) into a submission dir + zip, numpy-only (npgru2.NpGRUL)."""
import sys, os, zipfile, numpy as np
from npgru import weights_from_ckpt
from nplstm import lstm_weights_from_ckpt
from nplru import lru_weights_from_ckpt
out = sys.argv[1]; ck = sys.argv[2]
os.makedirs(out, exist_ok=True)
import torch
CELL = torch.load(ck, weights_only=False, map_location='cpu')['cfg']['cell']; LSTM = CELL == 'lstm'; LRU = CELL.startswith('lru')
w = lstm_weights_from_ckpt(ck) if LSTM else (lru_weights_from_ckpt(ck) if LRU else weights_from_ckpt(ck)); assert 'Wp' not in w and int(w.get('dist', 0)) > 0
np.savez(os.path.join(out, 'weights.npz'), **{k: (np.asarray(v, np.float32) if not np.isscalar(v) else np.asarray(v)) for k, v in w.items()})
src = open('/workspace/cx/' + ('nplstm.py' if LSTM else ('nplru.py' if LRU else 'npgru2.py'))).read().split('import numpy as np', 1)[1]
src = src.replace(src[src.find('def lru_weights_from_ckpt'):src.find('class NpLRUFast')], '') if 'class NpLRUFast' in src else src.split('def lru_weights_from_ckpt')[0].split('def lstm_weights_from_ckpt')[0]
sol = '''"""Alfa Connectome submission: multi-layer streaming GRU in pure numpy (1 thread, deterministic)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
np.seterr(all="ignore")''' + src + '''

class PredictionModel:
    def __init__(self):
        z = np.load(str(Path(__file__).resolve().parent / "weights.npz"))
        self.net = NET({k: z[k] for k in z.files})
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
            if not np.isfinite(self.net.h).all():
                self.net.reset()
        return np.asarray(y, dtype=np.float32)
'''
sol = sol.replace('NET(', 'NpLSTM(' if LSTM else ('NpLRU(' if LRU else 'NpGRUL('))
open(os.path.join(out, 'solution.py'), 'w').write(sol)
with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ('solution.py', 'weights.npz'): z.write(os.path.join(out, f), f)
print('zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
