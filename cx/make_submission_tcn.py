"""Package a TCN checkpoint (kernel 3, any activation, with mix) as an ONNX single-row step + numpy ring buffers."""
import sys, os, zipfile, numpy as np, torch, torch.nn as nn
from common import *
out = sys.argv[1]; ckpt = sys.argv[2]; os.makedirs(out, exist_ok=True)
ck = torch.load(ckpt, weights_only=False, map_location='cpu'); net = Net(ck['dscale'], **ck['cfg']); net.load_state_dict(ck['sd']); net.eval()
tcn = net.rnn; C = tcn.hidden_size; Lv = len(tcn.convs); assert tcn.k == 3 and tcn.mix is not None and net.dist and net.feat.use_diff and not net.feat.flags

class Step(nn.Module):
    def __init__(s):
        super().__init__(); s.net = net
    def forward(s, x, prev, taps):            # x (1,112), prev (1,112), taps (Lv, 2C): rows = [h(t-2d), h(t-d)] of each level's input
        n = s.net; t = n.rnn; F = torch.nn.functional
        d = ((x - prev) * n.feat.dscale).clamp(-5, 5)
        h = t.inp(torch.cat([x, d], 1)); hs = []
        for i, cv in enumerate(t.convs):
            hs.append(h); W = cv.weight                                   # (C, C, 3): taps t-2d, t-d, t
            u = F.linear(taps[i:i + 1], torch.cat([W[:, :, 0], W[:, :, 1]], 1)) + F.linear(h, W[:, :, 2], cv.bias)
            h = h + F.linear(t.act(u), t.mix[i].weight[:, :, 0], t.mix[i].bias)
        lg = n.head(h).view(2, n.dist); pr = lg.softmax(-1)
        y = (pr * n.m1).sum(-1) / ((pr * n.m0).sum(-1) + 1e-4)
        return y, torch.cat(hs, 0)
torch.onnx.export(Step(), (torch.zeros(1, 112), torch.zeros(1, 112), torch.zeros(Lv, 2 * C)), os.path.join(out, 'model.onnx'),
                  input_names=['x', 'prev', 'taps'], output_names=['y', 'H'], opset_version=17, dynamo=False)
sol = '''"""Alfa Connectome submission: causal dilated TCN, one ONNX Runtime call per row (1 thread), ring buffers in numpy."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
import onnxruntime as ort

LV, C = %d, %d
N = 2 ** LV


class PredictionModel:
    def __init__(self):
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(Path(__file__).resolve().parent / "model.onnx"), sess_options=o, providers=["CPUExecutionProvider"])
        self.run = self.sess.run
        d = 2 ** np.arange(LV); pos = np.arange(N)[:, None]
        self.tap_idx = np.stack([(pos - 2 * d) %% N, (pos - d) %% N], 2).reshape(N, 2 * LV)      # ring slots to read per position
        self.lay_idx = np.repeat(np.arange(LV), 2)
        self.R = np.zeros((LV, N, C), np.float32)
        self.prev = np.zeros((1, 112), np.float32)
        self.feed = {"x": None, "prev": self.prev, "taps": None}
        self.seq = None; self.t = 0

    def _start(self, x):
        # history before the first row = that row repeated: fill every level's ring with its steady-state input
        taps = np.zeros((LV, 2 * C), np.float32); self.prev[:] = x
        for i in range(LV):
            H = self.run(None, {"x": x, "prev": self.prev, "taps": taps})[1]
            taps[i, :C] = H[i]; taps[i, C:] = H[i]; self.R[i, :] = H[i]
        self.t = 0

    def predict(self, data_point):
        x = np.asarray(data_point.state, dtype=np.float32).reshape(1, 112)
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix
            self._start(x)
        pos = self.t & (N - 1); self.t += 1
        feed = self.feed; feed["x"] = x
        feed["taps"] = self.R[self.lay_idx, self.tap_idx[pos]].reshape(LV, 2 * C)
        y, H = self.run(None, feed)
        self.R[:, pos] = H
        self.prev[:] = x
        if not data_point.need_prediction:
            return None
        a = float(y[0]); b = float(y[1])
        if not (-2.0 <= a <= 2.0 and -2.0 <= b <= 2.0):
            y = np.clip(np.nan_to_num(y, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)
        return y.astype(np.float32, copy=False)
''' % (Lv, C)
open(os.path.join(out, 'solution.py'), 'w').write(sol)
with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ('solution.py', 'model.onnx'): z.write(os.path.join(out, f), f)
print('zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
