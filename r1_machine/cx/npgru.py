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


def weights_from_ckpt(path):
    import torch
    ck = torch.load(path, weights_only=False, map_location='cpu'); sd = {k: v.float().numpy() for k, v in ck['sd'].items()}; c = ck['cfg']
    assert c['cell'] == 'gru' and c['use_diff'] and not c.get('ple')
    w = dict(layers=c['layers'], hid=c['hid'], dscale=sd['feat.dscale'], Wo=sd['head.weight'][:2], bo=sd['head.bias'][:2])
    if c.get('dist'): w.update(dist=c['dist'], m1=sd['m1'], m0=sd['m0'], Wo=sd['head.weight'], bo=sd['head.bias'])
    if c['proj']: w['Wp'] = sd['proj.0.weight']; w['bp'] = sd['proj.0.bias']
    for l in range(c['layers']):
        w[f'Wi{l}'] = sd[f'rnn.weight_ih_l{l}']; w[f'Wh{l}'] = sd[f'rnn.weight_hh_l{l}']; w[f'bi{l}'] = sd[f'rnn.bias_ih_l{l}']; w[f'bh{l}'] = sd[f'rnn.bias_hh_l{l}']
    return w
