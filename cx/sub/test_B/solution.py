"""Streaming GRU inference in pure numpy (single thread, deterministic)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
"""Pure-numpy streaming GRU (float32, single BLAS thread). Biases are folded in via a trailing constant 1 in the buffers."""
import numpy as np
NF = 112


class NpGRU:
    def __init__(self, w):
        H = self.H = int(w['hid']); self.Lr = int(w['layers'])
        self.dscale = np.ascontiguousarray(w['dscale'], np.float32)
        self.P = None
        I = 2 * NF
        if 'Wp' in w:                                # linear input projection (bias column appended)
            self.P = np.ascontiguousarray(np.concatenate([w['Wp'], w['bp'][:, None]], 1), np.float32); I = self.P.shape[0]
        self.raw = np.zeros(2 * NF + 1, np.float32); self.raw[-1] = 1.0
        self.lay = []; self.fb = []; self.hb = []
        for l in range(self.Lr):
            Wi, Wh, bi, bh = (np.asarray(w[f'{k}{l}'], np.float32) for k in ('Wi', 'Wh', 'bi', 'bh'))
            b = bi.copy(); b[:2 * H] += bh[:2 * H]
            A = np.concatenate([Wi, b[:, None]], 1); A[:2 * H] *= -1.0            # rz rows negated: sigmoid = 1/(1+exp(g))
            B = np.concatenate([Wh, np.r_[np.zeros(2 * H, np.float32), bh[2 * H:]][:, None]], 1); B[:2 * H] *= -1.0
            self.lay.append((np.ascontiguousarray(A), np.ascontiguousarray(B)))
            f = np.zeros(A.shape[1], np.float32); f[-1] = 1.0; h = np.zeros(H + 1, np.float32); h[-1] = 1.0
            self.fb.append(f); self.hb.append(h)
        if self.P is None: self.fb[0] = self.raw
        self.Wo = np.ascontiguousarray(np.concatenate([w['Wo'], w['bo'][:, None]], 1), np.float32)
        self.gi = np.zeros(3 * H, np.float32); self.gh = np.zeros(3 * H, np.float32)
        self.first = True
        self.prev = np.zeros(NF, np.float32)

    def reset(self):
        for h in self.hb: h[:-1] = 0.0
        self.first = True

    def step(self, x):
        H = self.H; raw = self.raw; d = raw[NF:2 * NF]
        if self.first: d[:] = 0.0; self.first = False
        else:
            np.subtract(x, self.prev, out=d); d *= self.dscale; np.clip(d, -5.0, 5.0, out=d)
        raw[:NF] = x; self.prev[:] = x
        if self.P is not None: np.dot(self.P, raw, out=self.fb[0][:-1])
        gi = self.gi; gh = self.gh; rz = gi[:2 * H]; n = gi[2 * H:]
        for l in range(self.Lr):
            A, B = self.lay[l]; hb = self.hb[l]; h = hb[:H]
            np.dot(A, self.fb[l], out=gi); np.dot(B, hb, out=gh)
            rz += gh[:2 * H]; np.exp(rz, out=rz); rz += 1.0; np.reciprocal(rz, out=rz)
            gh[2 * H:] *= rz[:H]; n += gh[2 * H:]; np.tanh(n, out=n)
            h -= n; h *= rz[H:]; h += n
            if l + 1 < self.Lr: self.fb[l + 1][:H] = h
        return self.Wo.dot(self.hb[-1])




class PredictionModel:
    def __init__(self):
        z = np.load(str(Path(__file__).resolve().parent / "weights.npz"))
        self.models = []
        for i in range(int(z["n_models"])):
            p = "m%d_" % i
            self.models.append(NpGRU({k[len(p):]: z[k] for k in z.files if k.startswith(p)}))
        self.seq = None
        self.scale = np.float32(1.0 / len(self.models))

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix
            for m in self.models: m.reset()
        x = np.asarray(data_point.state, dtype=np.float32)
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=5.2, neginf=-5.2)
        y = self.models[0].step(x)
        for m in self.models[1:]: y = y + m.step(x)
        if not data_point.need_prediction:
            return None
        y = np.clip(y * self.scale, -2.0, 2.0).astype(np.float32)
        if not np.isfinite(y).all():
            y = np.nan_to_num(y).astype(np.float32)
        return y
