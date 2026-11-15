"""EMA-bank reservoir: fixed random projection 112 -> 1024, one causal EMA per projected dimension (half-lives 1..3000 rows, geometric),
weighted ridge readout to [t0, t1].  Pure numpy, stateful per sequence."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "res.npz")
        self.P = np.ascontiguousarray(z["proj"].astype(np.float32))
        self.a = z["alphas"].astype(np.float32); self.b = (1.0 - self.a).astype(np.float32)
        B = z["B"].astype(np.float32); self.W = np.ascontiguousarray(B[:-1]); self.c = B[-1].copy()
        self.seq = None; self.s = None; self.tmp = np.empty_like(self.a)

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self.s = None
        x = np.nan_to_num(np.asarray(data_point.state, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        z = x @ self.P
        if self.s is None:
            self.s = z
        else:
            self.s *= self.b; np.multiply(self.a, z, out=self.tmp); self.s += self.tmp
        if not data_point.need_prediction:
            return None
        y = self.s @ self.W + self.c
        return np.clip(np.nan_to_num(y, nan=0.0), -2.0, 2.0).astype(np.float32)
