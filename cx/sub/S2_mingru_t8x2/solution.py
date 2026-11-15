"""Alfa Connectome submission: streaming stack of 2 minGRU networks (averaged) exported to ONNX, one onnxruntime call per row."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(str(Path(__file__).resolve().parent / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.hn = [i.name for i in self.s.get_inputs()][2:]; self.on = [o.name for o in self.s.get_outputs()]
        self.shapes = [tuple(i.shape) for i in self.s.get_inputs()][2:]
        self.seq = None

    def predict(self, data_point):
        x = np.asarray(data_point.state, dtype=np.float32).reshape(1, -1)
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self.prev = x.copy(); self.h = [np.zeros(s, np.float32) for s in self.shapes]
        feed = {"x": x, "prev": self.prev}
        for n, h in zip(self.hn, self.h): feed[n] = h
        out = self.s.run(self.on, feed)
        self.h = out[1:]; self.prev = x
        if not data_point.need_prediction:
            return None
        y = out[0][0]
        if not (np.isfinite(y).all() and np.abs(y).max() <= 2.0):
            y = np.clip(np.nan_to_num(y, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)
        return y.astype(np.float32)
