import numpy as np
NF = 112


class NpEns:
    """K single-layer GRUs (same hidden size) on [x, clipped diff], evaluated as one stacked computation.
    Biases ride on a trailing constant-1 entry; diff scaling is folded into the weights."""

    def __init__(self, ws):
        K = self.K = len(ws); H = self.H = int(ws[0]['hid'])
        ds = np.asarray(ws[0]['dscale'], np.float64)
        self.clip_hi = (5.0 / ds).astype(np.float32); self.clip_lo = -self.clip_hi
        A = np.zeros((K, 3 * H, 2 * NF + 1), np.float32); B = np.zeros((K, 3 * H, H + 1), np.float32)
        self.dist = int(ws[0].get('dist', 0)); nout = 2 * self.dist if self.dist else 2
        Wo = np.zeros((K, nout, K, H + 1), np.float32) if self.dist else np.zeros((2, K, H + 1), np.float32)
        for k, w in enumerate(ws):
            Wi, Wh, bi, bh = (np.asarray(w[n + '0'], np.float64) for n in ('Wi', 'Wh', 'bi', 'bh'))
            Wi = Wi.copy(); Wi[:, NF:] *= np.asarray(w['dscale'], np.float64)[None]
            b = bi.copy(); b[:2 * H] += bh[:2 * H]
            A[k, :, :-1] = Wi; A[k, :, -1] = b
            B[k, :, :-1] = Wh; B[k, 2 * H:, -1] = bh[2 * H:]
            if self.dist:
                Wo[k, :, k, :-1] = np.asarray(w['Wo'])[:nout]; Wo[k, :, k, -1] = np.asarray(w['bo'])[:nout]
            else:
                Wo[:, k, :-1] = np.asarray(w['Wo'])[:2] / K; Wo[:, k, -1] = np.asarray(w['bo'])[:2] / K
        A[:, :2 * H] *= -1.0; B[:, :2 * H] *= -1.0           # negated r,z rows: sigmoid(g) = 1 / (1 + exp(-g))
        self.A = np.ascontiguousarray(A.reshape(K * 3 * H, -1)); self.B = np.ascontiguousarray(B)
        self.Wo = np.ascontiguousarray(Wo.reshape(K * nout if self.dist else 2, -1))
        if self.dist:       # categorical head: p = sum(pr*m1) / (sum(pr*m0) + 1e-4), averaged over models
            C = self.dist; Mx = np.zeros((4 * K, K * 2 * C), np.float32)     # rows: [numerators (2K) | denominators (2K)]
            for k, w in enumerate(ws):
                for t in range(2):
                    Mx[2 * k + t, (2 * k + t) * C:(2 * k + t + 1) * C] = np.asarray(w['m1'], np.float32)[t]
                    Mx[2 * K + 2 * k + t, (2 * k + t) * C:(2 * k + t + 1) * C] = np.asarray(w['m0'], np.float32)[t] + np.float32(1e-4)
            self.Mx = Mx; self.lg = np.zeros(K * nout, np.float32); self.nd = np.zeros(4 * K, np.float32)
        self.raw = np.zeros(2 * NF + 1, np.float32); self.raw[-1] = 1.0
        self.x = self.raw[:NF]; self.d = self.raw[NF:2 * NF]
        self.hb = np.zeros((K, H + 1), np.float32); self.hb[:, -1] = 1.0
        self.h = self.hb[:, :H]; self.hflat = self.hb.reshape(-1)
        self.gi = np.zeros((K, 3 * H), np.float32); self.gif = self.gi.reshape(-1)
        self.gh = np.zeros((K, 3 * H), np.float32); gh2 = self.gh
        self.Bk = [(np.ascontiguousarray(self.B[k]), self.hb[k], self.gh[k]) for k in range(K)]
        self.rz = self.gi[:, :2 * H]; self.n = self.gi[:, 2 * H:]; self.r = self.gi[:, :H]; self.z = self.gi[:, H:2 * H]
        self.gh_rz = gh2[:, :2 * H]; self.gh_n = gh2[:, 2 * H:]
        self.first = True

    def reset(self):
        self.h[:] = 0.0; self.first = True

    def step(self, x):
        d = self.d
        if self.first:
            d[:] = 0.0; self.first = False
        else:
            np.subtract(x, self.x, out=d); np.clip(d, self.clip_lo, self.clip_hi, out=d)
        self.x[:] = x
        rz = self.rz; n = self.n; h = self.h
        np.dot(self.A, self.raw, out=self.gif)
        for Bk, hk, gk in self.Bk: np.dot(Bk, hk, out=gk)
        rz += self.gh_rz; np.exp(rz, out=rz); rz += 1.0; np.reciprocal(rz, out=rz)
        self.gh_n *= self.r; n += self.gh_n; np.tanh(n, out=n)
        h -= n; h *= self.z; h += n
        if not self.dist:
            return self.Wo.dot(self.hflat)
        lg = self.lg; nd = self.nd
        np.dot(self.Wo, self.hflat, out=lg); np.clip(lg, -50.0, 50.0, out=lg); np.exp(lg, out=lg)
        np.dot(self.Mx, lg, out=nd); p = nd[:2 * self.K] / nd[2 * self.K:]
        return p if self.K == 1 else p.reshape(self.K, 2).mean(0)
