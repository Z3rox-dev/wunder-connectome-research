"""Alfa Connectome submission: multi-layer streaming GRU in pure numpy (1 thread, deterministic)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
np.seterr(all="ignore")
NF = 112


class NpGRUL:
    """Single multi-layer GRU (any number of layers) on [x, clipped diff] with the categorical head, pure numpy, streaming.
    Same conventions as NpEns: biases ride on a trailing constant 1, diff scaling folded into layer-0 weights, r/z rows negated."""

    def __init__(self, w):
        H = self.H = int(w['hid']); Lr = self.Lr = int(w['layers'])
        ds = np.asarray(w['dscale'], np.float64)
        self.clip_hi = (5.0 / ds).astype(np.float32); self.clip_lo = -self.clip_hi
        self.A, self.B, self.inp = [], [], []
        for l in range(Lr):
            Wi, Wh, bi, bh = (np.asarray(w[n + str(l)], np.float64) for n in ('Wi', 'Wh', 'bi', 'bh'))
            Wi = Wi.copy()
            if l == 0: Wi[:, NF:] *= ds[None]
            b = bi.copy(); b[:2 * H] += bh[:2 * H]
            A = np.concatenate([Wi, b[:, None]], 1); A[:2 * H] *= -1.0
            Bm = np.concatenate([Wh, np.r_[np.zeros(2 * H), bh[2 * H:]][:, None]], 1); Bm[:2 * H] *= -1.0
            self.A.append(np.ascontiguousarray(A, np.float32)); self.B.append(np.ascontiguousarray(Bm, np.float32))
        self.raw = np.zeros(2 * NF + 1, np.float32); self.raw[-1] = 1.0; self.x = self.raw[:NF]; self.d = self.raw[NF:2 * NF]
        self.hb = [np.zeros(H + 1, np.float32) for _ in range(Lr)]
        for h in self.hb: h[-1] = 1.0
        self.gi = np.zeros(3 * H, np.float32); self.gh = np.zeros(3 * H, np.float32)
        C = self.dist = int(w['dist'])
        self.Wo = np.ascontiguousarray(np.concatenate([np.asarray(w['Wo'], np.float32)[:2 * C], np.asarray(w['bo'], np.float32)[:2 * C, None]], 1))
        Mx = np.zeros((4, 2 * C), np.float32)
        for t in range(2):
            Mx[t, t * C:(t + 1) * C] = np.asarray(w['m1'], np.float32)[t]; Mx[2 + t, t * C:(t + 1) * C] = np.asarray(w['m0'], np.float32)[t] + np.float32(1e-4)
        self.Mx = Mx; self.lg = np.zeros(2 * C, np.float32); self.nd = np.zeros(4, np.float32)
        self.first = True

    @property
    def h(self):
        return self.hb[-1][:-1]

    def reset(self):
        for h in self.hb: h[:-1] = 0.0
        self.first = True

    def step(self, x):
        d = self.d; H = self.H
        if self.first:
            d[:] = 0.0; self.first = False
        else:
            np.subtract(x, self.x, out=d); np.clip(d, self.clip_lo, self.clip_hi, out=d)
        self.x[:] = x
        gi = self.gi; gh = self.gh; rz = gi[:2 * H]; n = gi[2 * H:]
        inp = self.raw
        for l in range(self.Lr):
            hb = self.hb[l]; h = hb[:H]
            np.dot(self.A[l], inp, out=gi); np.dot(self.B[l], hb, out=gh)
            rz += gh[:2 * H]; np.exp(rz, out=rz); rz += 1.0; np.reciprocal(rz, out=rz)
            gh[2 * H:] *= rz[:H]; n += gh[2 * H:]; np.tanh(n, out=n)
            h -= n; h *= rz[H:]; h += n
            inp = hb
        lg = self.lg; nd = self.nd
        np.dot(self.Wo, self.hb[-1], out=lg); np.clip(lg, -50.0, 50.0, out=lg); np.exp(lg, out=lg)
        np.dot(self.Mx, lg, out=nd)
        return nd[:2] / nd[2:]


class PredictionModel:
    def __init__(self):
        z = np.load(str(Path(__file__).resolve().parent / "weights.npz"))
        self.net = NpGRUL({k: z[k] for k in z.files})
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
