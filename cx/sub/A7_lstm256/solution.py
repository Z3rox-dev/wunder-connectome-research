"""Alfa Connectome submission: multi-layer streaming GRU in pure numpy (1 thread, deterministic)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
np.seterr(all="ignore")
NF = 112


class NpLSTM:
    """Streaming multi-layer LSTM on [x, clipped diff] with the categorical head, pure numpy (PyTorch gate order i, f, g, o).
    Biases ride on a trailing constant 1; diff scaling folded into layer-0 weights."""

    def __init__(self, w):
        H = self.H = int(w['hid']); Lr = self.Lr = int(w['layers'])
        ds = np.asarray(w['dscale'], np.float64)
        self.clip_hi = (5.0 / ds).astype(np.float32); self.clip_lo = -self.clip_hi
        self.A = []
        for l in range(Lr):
            Wi, Wh, bi, bh = (np.asarray(w[n + str(l)], np.float64) for n in ('Wi', 'Wh', 'bi', 'bh'))
            Wi = Wi.copy()
            if l == 0: Wi[:, NF:] *= ds[None]
            self.A.append(np.ascontiguousarray(np.concatenate([Wi, Wh, (bi + bh)[:, None]], 1), np.float32))   # acts on [input, h, 1]
        self.raw = np.zeros(2 * NF, np.float32); self.x = self.raw[:NF]; self.d = self.raw[NF:]
        self.z = [np.zeros((2 * NF if l == 0 else H) + H + 1, np.float32) for l in range(Lr)]
        for z in self.z: z[-1] = 1.0
        self.c = [np.zeros(H, np.float32) for _ in range(Lr)]
        self.g = np.zeros(4 * H, np.float32)
        C = self.dist = int(w['dist'])
        self.Wo = np.ascontiguousarray(np.concatenate([np.asarray(w['Wo'], np.float32)[:2 * C], np.asarray(w['bo'], np.float32)[:2 * C, None]], 1))
        Mx = np.zeros((4, 2 * C), np.float32)
        for t in range(2):
            Mx[t, t * C:(t + 1) * C] = np.asarray(w['m1'], np.float32)[t]; Mx[2 + t, t * C:(t + 1) * C] = np.asarray(w['m0'], np.float32)[t] + np.float32(1e-4)
        self.Mx = Mx; self.lg = np.zeros(2 * C, np.float32); self.nd = np.zeros(4, np.float32)
        self.hout = np.zeros(H + 1, np.float32); self.hout[-1] = 1.0
        self.first = True

    @property
    def h(self):
        return self.hout[:-1]

    def reset(self):
        for l in range(self.Lr): self.c[l][:] = 0.0; self.z[l][:-1] = 0.0
        self.hout[:-1] = 0.0; self.first = True

    def step(self, x):
        H = self.H; d = self.d
        if self.first:
            d[:] = 0.0; self.first = False
        else:
            np.subtract(x, self.x, out=d); np.clip(d, self.clip_lo, self.clip_hi, out=d)
        self.x[:] = x
        inp = self.raw; g = self.g
        for l in range(self.Lr):
            z = self.z[l]; ni = len(inp); z[:ni] = inp
            np.dot(self.A[l], z, out=g)
            ifo = g[:2 * H]; gg = g[2 * H:3 * H]; o = g[3 * H:]
            np.negative(ifo, out=ifo); np.exp(ifo, out=ifo); ifo += 1.0; np.reciprocal(ifo, out=ifo)
            np.negative(o, out=o); np.exp(o, out=o); o += 1.0; np.reciprocal(o, out=o)
            np.tanh(gg, out=gg)
            c = self.c[l]; c *= g[H:2 * H]; c += g[:H] * gg
            h = z[ni:ni + H]; np.tanh(c, out=h); h *= o                       # new hidden state written into this layer's buffer
            inp = h
        self.hout[:-1] = inp
        lg = self.lg; nd = self.nd
        np.dot(self.Wo, self.hout, out=lg); np.clip(lg, -50.0, 50.0, out=lg); np.exp(lg, out=lg)
        np.dot(self.Mx, lg, out=nd)
        return nd[:2] / nd[2:]




class PredictionModel:
    def __init__(self):
        z = np.load(str(Path(__file__).resolve().parent / "weights.npz"))
        self.net = NpLSTM({k: z[k] for k in z.files})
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
