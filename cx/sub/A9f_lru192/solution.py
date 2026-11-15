"""Alfa Connectome submission: multi-layer streaming GRU in pure numpy (1 thread, deterministic)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
np.seterr(all="ignore")
NF = 112


def _erf(x):
    # Abramowitz-Stegun 7.1.26 (max abs error 1.5e-7), vectorised; enough for an exact-GELU match within float32 noise
    s = np.sign(x); a = np.abs(x); t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


class NpLRU:
    """Streaming deep LRU (input proj -> [LayerNorm -> diagonal complex recurrence -> GELU -> GLU MLP] x L, residual) + categorical head.
    The complex state is kept as separate real/imag float32 vectors."""

    def __init__(self, w):
        d = self.d = int(w['hid']); Lr = self.Lr = int(w['layers'])
        ds = np.asarray(w['dscale'], np.float64)
        self.clip_hi = (5.0 / ds).astype(np.float32); self.clip_lo = -self.clip_hi
        Wi = np.asarray(w['Win'], np.float64).copy(); Wi[:, NF:] *= ds[None]
        self.Win = np.ascontiguousarray(np.concatenate([Wi, np.asarray(w['bin'], np.float64)[:, None]], 1), np.float32)
        self.L = []
        for l in range(Lr):
            nu, th = np.asarray(w[f'nu{l}'], np.float64), np.asarray(w[f'th{l}'], np.float64)
            mod = np.exp(-np.exp(nu)); ang = np.exp(th); lre, lim = mod * np.cos(ang), mod * np.sin(ang); gam = np.sqrt(1 - mod ** 2)
            Bs = np.concatenate([np.asarray(w[f'Bre{l}'], np.float64) * gam[:, None], np.asarray(w[f'Bim{l}'], np.float64) * gam[:, None]], 0)
            Cs = np.concatenate([np.asarray(w[f'Cre{l}'], np.float64), -np.asarray(w[f'Cim{l}'], np.float64)], 1)
            M = np.concatenate([np.asarray(w[f'Wm{l}'], np.float64), np.asarray(w[f'bm{l}'], np.float64)[:, None]], 1)
            self.L.append(dict(lre=lre.astype(np.float32), lim=lim.astype(np.float32), B=np.ascontiguousarray(Bs, np.float32), C=np.ascontiguousarray(Cs, np.float32),
                               D=np.asarray(w[f'D{l}'], np.float32), lnw=np.asarray(w[f'lnw{l}'], np.float32), lnb=np.asarray(w[f'lnb{l}'], np.float32),
                               M=np.ascontiguousarray(M, np.float32), N=len(nu)))
        self.raw = np.zeros(2 * NF + 1, np.float32); self.raw[-1] = 1.0; self.x = self.raw[:NF]; self.dd = self.raw[NF:2 * NF]
        self.h = [np.zeros(2 * p['N'], np.float32) for p in self.L]
        self.ub = np.zeros(d + 1, np.float32); self.ub[-1] = 1.0
        C = self.dist = int(w['dist'])
        self.Wo = np.ascontiguousarray(np.concatenate([np.asarray(w['Wo'], np.float32)[:2 * C], np.asarray(w['bo'], np.float32)[:2 * C, None]], 1))
        Mx = np.zeros((4, 2 * C), np.float32)
        for t in range(2):
            Mx[t, t * C:(t + 1) * C] = np.asarray(w['m1'], np.float32)[t]; Mx[2 + t, t * C:(t + 1) * C] = np.asarray(w['m0'], np.float32)[t] + np.float32(1e-4)
        self.Mx = Mx; self.lg = np.zeros(2 * C, np.float32); self.nd = np.zeros(4, np.float32); self.xb = np.zeros(d + 1, np.float32); self.xb[-1] = 1.0
        self.first = True

    def reset(self):
        for h in self.h: h[:] = 0.0
        self.first = True

    def step(self, x):
        dd = self.dd
        if self.first:
            dd[:] = 0.0; self.first = False
        else:
            np.subtract(x, self.x, out=dd); np.clip(dd, self.clip_lo, self.clip_hi, out=dd)
        self.x[:] = x
        z = self.Win.dot(self.raw); ub = self.ub
        for p, h in zip(self.L, self.h):
            N = p['N']; m = z.mean(); v = ((z - m) ** 2).mean()
            u = (z - m) / np.sqrt(v + 1e-5) * p['lnw'] + p['lnb']
            bu = p['B'].dot(u)
            hr, hi = h[:N], h[N:]; nr = p['lre'] * hr - p['lim'] * hi + bu[:N]; ni = p['lre'] * hi + p['lim'] * hr + bu[N:]
            hr[:] = nr; hi[:] = ni
            y = p['C'].dot(h) + p['D'] * u
            g = 0.5 * y * (1.0 + _erf(y * 0.7071067811865476))
            ub[:-1] = g; a = p['M'].dot(ub); half = len(a) // 2
            z = z + a[:half] * (1.0 / (1.0 + np.exp(-a[half:])))
        self.xb[:-1] = z
        lg = self.lg; nd = self.nd
        np.dot(self.Wo, self.xb, out=lg); np.clip(lg, -50.0, 50.0, out=lg); np.exp(lg, out=lg)
        np.dot(self.Mx, lg, out=nd)
        return nd[:2] / nd[2:]


class NpLRUFast(NpLRU):
    """Same network with fewer numpy calls per row: LayerNorm affine folded into B / the output matrix, D*u folded into one matvec on
    [h, n, 1], GELU via the tanh approximation (|diff| from exact GELU < 1e-3 on the activations)."""

    def __init__(self, w):
        super().__init__(w)
        self.F = []
        for p in self.L:
            N = p['N']; d = self.d; lnw, lnb = p['lnw'].astype(np.float64), p['lnb'].astype(np.float64)
            B = p['B'].astype(np.float64); Bf = np.concatenate([B * lnw[None], (B @ lnb)[:, None]], 1)            # acts on [n, 1]
            Dd = p['D'].astype(np.float64)
            Cf = np.concatenate([p['C'].astype(np.float64), np.diag(Dd * lnw), (Dd * lnb)[:, None]], 1)       # acts on [h(2N), n, 1]
            v = np.zeros(2 * N + d + 1, np.float32); v[-1] = 1.0
            self.F.append(dict(Bf=np.ascontiguousarray(Bf, np.float32), Cf=np.ascontiguousarray(Cf, np.float32), L1=np.r_[p['lre'], p['lre']].astype(np.float32),
                               L2=np.r_[-p['lim'], p['lim']].astype(np.float32), v=v, N=N, M=p['M']))
        self.nb = np.zeros(self.d + 1, np.float32); self.nb[-1] = 1.0

    def reset(self):
        for f in self.F: f['v'][:-1] = 0.0
        self.first = True

    def step(self, x):
        dd = self.dd
        if self.first:
            dd[:] = 0.0; self.first = False
        else:
            np.subtract(x, self.x, out=dd); np.clip(dd, self.clip_lo, self.clip_hi, out=dd)
        self.x[:] = x
        z = self.Win.dot(self.raw); nb = self.nb; ub = self.ub; d = self.d
        for f in self.F:
            N = f['N']; v = f['v']; zc = z - z.mean(); nb[:-1] = zc * (1.0 / np.sqrt(zc.dot(zc) / d + 1e-5))
            bu = f['Bf'].dot(nb); h = v[:2 * N]
            hn = f['L1'] * h + f['L2'] * np.concatenate([h[N:], h[:N]]) + bu; v[:2 * N] = hn; v[2 * N:-1] = nb[:-1]
            y = f['Cf'].dot(v)
            ub[:-1] = 0.5 * y * (1.0 + np.tanh(0.7978845608 * (y + 0.044715 * y * y * y)))
            a = f['M'].dot(ub); half = d
            z = z + a[:half] / (1.0 + np.exp(-a[half:]))
        self.xb[:-1] = z
        lg = self.lg; nd = self.nd
        np.dot(self.Wo, self.xb, out=lg); np.clip(lg, -50.0, 50.0, out=lg); np.exp(lg, out=lg)
        np.dot(self.Mx, lg, out=nd)
        return nd[:2] / nd[2:]


class PredictionModel:
    def __init__(self):
        z = np.load(str(Path(__file__).resolve().parent / "weights.npz"))
        self.net = NpLRUFast({k: z[k] for k in z.files})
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
