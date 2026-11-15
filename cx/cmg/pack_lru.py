"""Packing for the mgu16l C kernel: minGRU models (pack16x + type 0) and LRU models (type 1), 11-field header (d,H,L,nb,U,E,S,SS,HI,SX,T).
LRU layer (Orvieto et al. 2023) with the LayerNorm affine folded in: bu = [Br;Bi] n + [cbr;cbi], h = lam*h + bu, y = [Cr,-Ci][hr;hi] + Dg*n + Db,
z += GLU(M gelu(y) + bM)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/cmg')
from pack import pack16x, sbuf16x, CMinGRU16U


def pack16l(path):
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']
    if not str(c.get('cell', '')).startswith('lru'):
        (Fp, Hp), dims = pack16x(path); return (Fp, Hp), tuple(dims) + (0,)
    taus = [float(t) for t in c.get('sx', '').split(',')] if c.get('sx') else []; SX = len(taus)
    sd = {k: v.double().numpy() for k, v in ck['sd'].items()}; SS = int(c['sside']); HI = int(c['hier']); assert HI and SS and not c.get('hskip')
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; N = sd['rnn.lrus.0.nu_log'].shape[0]; nb = sd['m1'].shape[1]
    from common import Unmix
    F = [sd['feat.dscale']] + ([np.array([1.0 / t for t in taus])] if SX else [])
    um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    for i, (lo, hi), K, a, b in um.blocks:
        F += [np.array([lo, K, a, b], np.float64), sd[f'feat.um.cum{i}'], sd[f'feat.um.sl{i}'], sd[f'feat.um.W{i}'], sd[f'feat.um.mu{i}'], sd[f'feat.um.sd{i}'], sd[f'feat.um.dsd{i}']]
    F += [sd['sside_sc'], sd['sside_b'], sd['sside_lin.bias'], sd['srest'].astype(np.float64), sd['hier_lin.bias']] + ([sd['sx_proj.bias']] if SX else [])
    Hm = [sd['sside_lin.weight'], sd['hier_lin.weight']] + ([sd['sx_proj.weight']] if SX else [])
    assert sd['rnn.inp.weight'].shape[1] == 2 * HI + 16 + (16 if SX else 0)
    F += [sd['rnn.inp.bias']]; Hm += [sd['rnn.inp.weight']]
    for l in range(L):
        p = f'rnn.lrus.{l}.'; g, bl = sd[f'rnn.norms.{l}.weight'], sd[f'rnn.norms.{l}.bias']
        mod = np.exp(-np.exp(sd[p + 'nu_log'])); ang = np.exp(sd[p + 'theta_log']); gam = np.sqrt(1 - mod ** 2)
        Bcr = sd[p + 'B_re'] * gam[:, None]; Bci = sd[p + 'B_im'] * gam[:, None]; D = sd[p + 'D']
        F += [np.concatenate([Bcr @ bl, Bci @ bl]), mod * np.cos(ang), mod * np.sin(ang), D * g, D * bl, sd[f'rnn.mlps.{l}.0.bias']]
        Hm += [np.concatenate([Bcr * g[None], Bci * g[None]]), np.concatenate([sd[p + 'C_re'], -sd[p + 'C_im']], 1), sd[f'rnn.mlps.{l}.0.weight']]
    F += [sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]; Hm += [sd['head.weight'][:2 * nb]]
    cat = lambda xs, t: np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in xs]).astype(t))
    return (cat(F, np.float32), cat(Hm, np.float16)), (d, N, L, nb, 1, 0, 0, SS, HI, SX, 1)


def sbuf16l(h):
    return sbuf16x(h[:10]) + (int(h[2]) * int(h[1]) if int(h[10]) else 0)


class CMinGRU16L(CMinGRU16U):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wh = [w[1] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(sbuf16l(h), np.float32) for h in dims]
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()
