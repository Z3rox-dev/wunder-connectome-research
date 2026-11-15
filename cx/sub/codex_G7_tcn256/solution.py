"""Alfa Connectome submission: causal dilated TCN, one ONNX Runtime call per row (1 thread), ring buffers in numpy."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
import onnxruntime as ort

LV, C = 11, 256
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
        self.tap_idx = np.stack([(pos - 2 * d) % N, (pos - d) % N], 2).reshape(N, 2 * LV)      # ring slots to read per position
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
