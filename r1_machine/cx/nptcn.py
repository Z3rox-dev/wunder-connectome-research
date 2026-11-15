import numpy as np
NF = 112


class NpTCN:
    """Streaming causal dilated TCN (kernel 3, ReLU, residual, optional 1x1 mix) on [x, clipped diff], categorical head.
    Per row: one batched matvec for all past taps, then a short sequential pass over the levels."""

    def __init__(self, w):
        C = self.C = int(w['hid']); Lv = self.Lv = int(w['layers']); N = self.N = 2 ** Lv
        ds = np.asarray(w['dscale'], np.float64)
        self.clip_hi = (5.0 / ds).astype(np.float32); self.clip_lo = -self.clip_hi
        Wi = np.asarray(w['Win'], np.float64).copy(); Wi[:, NF:] *= ds[None]
        self.Win = np.ascontiguousarray(np.concatenate([Wi, np.asarray(w['bin'], np.float64)[:, None]], 1), np.float32)
        self.Wpast = np.zeros((Lv, C, 2 * C), np.float32); self.bconv = np.zeros((Lv, C), np.float32); self.Wcur = []; self.Wmix = []
        self.mix = 'Wm0' in w
        for i in range(Lv):
            K = np.asarray(w[f'Wc{i}'], np.float32)                      # (C, C, 3): taps t-2d, t-d, t
            self.Wpast[i, :, :C] = K[:, :, 0]; self.Wpast[i, :, C:] = K[:, :, 1]; self.bconv[i] = w[f'bc{i}']
            self.Wcur.append(np.ascontiguousarray(K[:, :, 2]))
            if self.mix: self.Wmix.append(np.ascontiguousarray(np.concatenate([np.asarray(w[f'Wm{i}'], np.float32), np.asarray(w[f'bm{i}'], np.float32)[:, None]], 1)))
        d = 2 ** np.arange(Lv); pos = np.arange(N)[:, None]
        self.tap_idx = np.stack([(pos - 2 * d) % N, (pos - d) % N], 2).reshape(N, 2 * Lv)        # (N, 2Lv) slots to read
        self.lay_idx = np.repeat(np.arange(Lv), 2)
        self.R = np.zeros((Lv, N, C), np.float32)
        self.raw = np.zeros(2 * NF + 1, np.float32); self.raw[-1] = 1.0; self.x = self.raw[:NF]; self.d = self.raw[NF:2 * NF]
        self.u = np.zeros(C + 1, np.float32); self.u[-1] = 1.0; self.uu = self.u[:C]; self.v = np.zeros(C, np.float32)
        self.Hb = np.zeros((Lv + 1, C + 1), np.float32); self.Hb[:, -1] = 1.0; self.H = self.Hb[:, :C]
        self.past = np.zeros((Lv, C, 1), np.float32); self.past2 = self.past[:, :, 0]
        Cd = self.dist = int(w['dist'])
        self.Wo = np.ascontiguousarray(np.concatenate([np.asarray(w['Wo'], np.float32), np.asarray(w['bo'], np.float32)[:, None]], 1))
        Mx = np.zeros((4, 2 * Cd), np.float32)
        for t in range(2):
            Mx[t, t * Cd:(t + 1) * Cd] = np.asarray(w['m1'], np.float32)[t]; Mx[2 + t, t * Cd:(t + 1) * Cd] = np.asarray(w['m0'], np.float32)[t] + np.float32(1e-4)
        self.Mx = Mx; self.lg = np.zeros(2 * Cd, np.float32); self.nd = np.zeros(4, np.float32)
        self.t = -1

    def reset(self):
        self.t = -1

    def step(self, x):
        d = self.d; H = self.H; C = self.C; uu = self.uu; u = self.u; past = self.past2
        if self.t < 0:                          # sequence start: history = first row repeated (steady state of a constant input)
            d[:] = 0.0; self.x[:] = x
            np.dot(self.Win, self.raw, out=H[0])
            for i in range(self.Lv):
                self.R[i, :] = H[i]
                np.maximum((self.Wpast[i, :, :C] + self.Wpast[i, :, C:] + self.Wcur[i]).dot(H[i]) + self.bconv[i], 0.0, out=uu)
                np.add(H[i], self.Wmix[i].dot(u) if self.mix else uu, out=H[i + 1])
            self.t = 0
        else:
            np.subtract(x, self.x, out=d); np.clip(d, self.clip_lo, self.clip_hi, out=d); self.x[:] = x
        pos = self.t & (self.N - 1); self.t += 1
        np.matmul(self.Wpast, self.R[self.lay_idx, self.tap_idx[pos]].reshape(self.Lv, 2 * C, 1), out=self.past); past += self.bconv
        np.dot(self.Win, self.raw, out=H[0])
        if self.mix:
            for i in range(self.Lv):
                np.dot(self.Wcur[i], H[i], out=uu); uu += past[i]; np.maximum(uu, 0.0, out=uu)
                np.dot(self.Wmix[i], u, out=self.v); np.add(H[i], self.v, out=H[i + 1])
        else:
            for i in range(self.Lv):
                np.dot(self.Wcur[i], H[i], out=uu); uu += past[i]; np.maximum(uu, 0.0, out=uu); np.add(H[i], uu, out=H[i + 1])
        self.R[:, pos] = H[:self.Lv]
        lg = self.lg; nd = self.nd
        np.dot(self.Wo, self.Hb[self.Lv], out=lg); np.clip(lg, -50.0, 50.0, out=lg); np.exp(lg, out=lg)
        np.dot(self.Mx, lg, out=nd)
        return nd[:2] / nd[2:]


def tcn_weights_from_ckpt(path):
    import torch
    ck = torch.load(path, weights_only=False, map_location='cpu'); sd = {k: v.float().numpy() for k, v in ck['sd'].items()}; c = ck['cfg']
    o = c['cell'].split('-'); assert o[0] == 'tcn' and 'relu' in o and 'k2' not in o and c['dist'] and c['use_diff']
    w = dict(hid=c['hid'], layers=c['layers'], dist=c['dist'], dscale=sd['feat.dscale'], Win=sd['rnn.inp.weight'], bin=sd['rnn.inp.bias'],
             Wo=sd['head.weight'], bo=sd['head.bias'], m1=sd['m1'], m0=sd['m0'])
    for i in range(c['layers']):
        w[f'Wc{i}'] = sd[f'rnn.convs.{i}.weight']; w[f'bc{i}'] = sd[f'rnn.convs.{i}.bias']
        if 'nomix' not in o: w[f'Wm{i}'] = sd[f'rnn.mix.{i}.weight'][:, :, 0]; w[f'bm{i}'] = sd[f'rnn.mix.{i}.bias']
    return w
