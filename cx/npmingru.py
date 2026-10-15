import numpy as np
NF = 112


class NpMinGRU:
    """Streaming minGRU stack (input proj -> [LN -> minGRU -> residual -> LN -> GLU MLP -> residual] x L) + categorical head, numpy.
    LayerNorm affines folded into the following linear layers; biases ride on a trailing constant 1."""

    def __init__(self, w):
        d = self.d = int(w['hid']); self.Lr = int(w['layers'])
        ds = np.asarray(w['dscale'], np.float64)
        self.clip_hi = (5.0 / ds).astype(np.float32); self.clip_lo = -self.clip_hi
        Wi = np.asarray(w['Win'], np.float64).copy(); Wi[:, NF:] *= ds[None]
        self.Win = np.ascontiguousarray(np.concatenate([Wi, np.asarray(w['bin'], np.float64)[:, None]], 1), np.float32)
        fold = lambda W, b, g, be: np.ascontiguousarray(np.concatenate([W * g[None], (W @ be + b)[:, None]], 1), np.float32)
        self.P = []
        for l in range(self.Lr):
            f = lambda k: np.asarray(w[f'{k}{l}'], np.float64)
            self.P.append(dict(A=fold(f('Wl'), f('bl'), f('g1'), f('b1')), O=np.asarray(w[f'Wo{l}'], np.float32), ob=np.asarray(w[f'bo{l}'], np.float32),
                               M=fold(f('Wm'), f('bm'), f('g2'), f('b2')), h=np.zeros(int(w[f'H{l}']), np.float32)))
        self.raw = np.zeros(2 * NF + 1, np.float32); self.raw[-1] = 1.0; self.x = self.raw[:NF]; self.dd = self.raw[NF:2 * NF]
        self.nb = np.zeros(d + 1, np.float32); self.nb[-1] = 1.0
        C = int(w['dist'])
        self.Wo = np.ascontiguousarray(np.concatenate([np.asarray(w['Wout'], np.float32)[:2 * C], np.asarray(w['bout'], np.float32)[:2 * C, None]], 1))
        Mx = np.zeros((4, 2 * C), np.float32)
        for t in range(2):
            Mx[t, t * C:(t + 1) * C] = np.asarray(w['m1'], np.float32)[t]; Mx[2 + t, t * C:(t + 1) * C] = np.asarray(w['m0'], np.float32)[t] + np.float32(1e-4)
        self.Mx = Mx; self.lg = np.zeros(2 * C, np.float32); self.nd = np.zeros(4, np.float32); self.first = True

    def reset(self):
        for p in self.P: p['h'][:] = 0.0
        self.first = True

    def _ln(self, z):
        zc = z - z.mean(); self.nb[:-1] = zc * (1.0 / np.sqrt(zc.dot(zc) / self.d + 1e-5)); return self.nb

    def step(self, x):
        dd = self.dd
        if self.first:
            dd[:] = 0.0; self.first = False
        else:
            np.subtract(x, self.x, out=dd); np.clip(dd, self.clip_lo, self.clip_hi, out=dd)
        self.x[:] = x
        z = self.Win.dot(self.raw)
        for p in self.P:
            a = p['A'].dot(self._ln(z)); H = len(p['h']); k = a[:H]; hx = a[H:]
            g = np.where(hx >= 0, hx + 0.5, 1.0 / (1.0 + np.exp(-hx)))
            h = p['h']; h += (g - h) / (1.0 + np.exp(-k))
            z = z + p['O'].dot(h) + p['ob']
            m = p['M'].dot(self._ln(z)); z = z + m[:self.d] / (1.0 + np.exp(-m[self.d:]))
        self.nb[:-1] = z
        lg = self.lg; nd = self.nd
        np.dot(self.Wo, self.nb, out=lg); np.clip(lg, -50.0, 50.0, out=lg); np.exp(lg, out=lg)
        np.dot(self.Mx, lg, out=nd)
        return nd[:2] / nd[2:]


def mingru_weights_from_ckpt(path):
    import torch
    ck = torch.load(path, weights_only=False, map_location='cpu'); sd = {k: v.float().numpy() for k, v in ck['sd'].items()}; c = ck['cfg']
    assert c['cell'].startswith('mingru') and c['use_diff'] and c['dist'] and not c.get('proj') and not c.get('stdz')
    w = dict(layers=c['layers'], hid=c['hid'], dist=c['dist'], dscale=sd['feat.dscale'], Win=sd['rnn.inp.weight'], bin=sd['rnn.inp.bias'],
             Wout=sd['head.weight'], bout=sd['head.bias'], m1=sd['m1'], m0=sd['m0'])
    for l in range(c['layers']):
        p = f'rnn.cells.{l}.'
        w.update({f'Wl{l}': sd[p + 'lin.weight'], f'bl{l}': sd[p + 'lin.bias'], f'Wo{l}': sd[p + 'out.weight'], f'bo{l}': sd[p + 'out.bias'], f'H{l}': sd[p + 'out.weight'].shape[1],
                  f'g1{l}': sd[f'rnn.n1.{l}.weight'], f'b1{l}': sd[f'rnn.n1.{l}.bias'], f'g2{l}': sd[f'rnn.n2.{l}.weight'], f'b2{l}': sd[f'rnn.n2.{l}.bias'],
                  f'Wm{l}': sd[f'rnn.mlps.{l}.0.weight'], f'bm{l}': sd[f'rnn.mlps.{l}.0.bias']})
    return w
