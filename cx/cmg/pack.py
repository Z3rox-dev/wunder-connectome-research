"""Pack a minGRU checkpoint into the flat float32 layout read by mg.c:
dscale[112] | Win[d,224] bin[d] | per layer: A[2H,d] bA[2H] (LN1 folded) Wo[d,H] bo[d] M[2d,d] bM[2d] (LN2 folded) | Wout[2nb,d] bout[2nb] | m1[2,nb] m0[2,nb]"""
import numpy as np, torch


def pack(path):
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']; sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    assert c['cell'].startswith('mingru') and c['use_diff'] and c['dist'] and not c.get('proj') and not c.get('stdz')
    assert all(not s.startswith(('g', 'a')) or s in ('a0',) for s in c['cell'].split('-')[1:] if s[0] in 'ga'), 'only the g-candidate minGRU is supported'
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; H = sd['rnn.cells.0.out.weight'].shape[1]; nb = sd['m1'].shape[1]
    parts = [sd['feat.dscale'], sd['rnn.inp.weight'], sd['rnn.inp.bias']]
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, b1, g2, b2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n1.{l}.bias'], sd[f'rnn.n2.{l}.weight'], sd[f'rnn.n2.{l}.bias']
        Wl, bl, Wm, bm = sd[p + 'lin.weight'], sd[p + 'lin.bias'], sd[f'rnn.mlps.{l}.0.weight'], sd[f'rnn.mlps.{l}.0.bias']
        parts += [Wl * g1[None], Wl @ b1 + bl, sd[p + 'out.weight'], sd[p + 'out.bias'], Wm * g2[None], Wm @ b2 + bm]
    parts += [sd['head.weight'][:2 * nb], sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]
    return np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in parts]).astype(np.float32)), (d, H, L, nb)


class CMinGRU:
    """ctypes wrapper: several packed models, one C call per row returning the averaged prediction."""
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None
        self.W = [w for w, _ in packs]; dims = [h for _, h in packs]; nm = len(packs); self.nm = nm
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(112 + 1 + h[2] * h[1] + 2 * 112 + 6 * max(h[0], h[1]) + 2 * h[3] + 16, np.float32) for h in dims]
        self.dims = dims; P = C.POINTER(C.c_float)
        self.Wp = (P * nm)(*[w.ctypes.data_as(P) for w in self.W]); self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S])
        self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int)); self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P)
        self.f = self.lib.mg_step; self.reset()
    def reset(self):
        for s, h in zip(self.S, self.dims): s[:] = 0.0; s[112] = 1.0
    def step(self, x):
        x = np.ascontiguousarray(x, np.float32); self.f(self.nm, self.hp, self.Wp, self.Sp, x.ctypes.data_as(self.C.POINTER(self.C.c_float)), self.op)
        return self.out.copy()


def pack16(path):
    """Split layout for mg16.c: float vectors + half matrices."""
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']; sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; H = sd['rnn.cells.0.out.weight'].shape[1]; nb = sd['m1'].shape[1]
    F = [sd['feat.dscale'], sd['rnn.inp.bias']]; Hm = [sd['rnn.inp.weight']]
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, b1, g2, b2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n1.{l}.bias'], sd[f'rnn.n2.{l}.weight'], sd[f'rnn.n2.{l}.bias']
        Wl, bl, Wm, bm = sd[p + 'lin.weight'], sd[p + 'lin.bias'], sd[f'rnn.mlps.{l}.0.weight'], sd[f'rnn.mlps.{l}.0.bias']
        F += [Wl @ b1 + bl, sd[p + 'out.bias'], Wm @ b2 + bm]; Hm += [Wl * g1[None], sd[p + 'out.weight'], Wm * g2[None]]
    F += [sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]; Hm += [sd['head.weight'][:2 * nb]]
    cat = lambda xs, t: np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in xs]).astype(t))
    return (cat(F, np.float32), cat(Hm, np.float16)), (d, H, L, nb)


class CMinGRU16(CMinGRU):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wh = [w[1] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(112 + 1 + h[2] * h[1] + 2 * 112 + 6 * max(h[0], h[1]) + 2 * h[3] + 16, np.float32) for h in dims]
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()
    def step(self, x):
        x = np.ascontiguousarray(x, np.float32); self.lib.mg_step(self.nm, self.hp, self.Wfp, self.Whp, self.Sp, x.ctypes.data_as(self.C.POINTER(self.C.c_float)), self.op)
        return self.out.copy()


def pack16u(path):
    """Layout for mgu16.c: like pack16 plus (optional) unmix parameters right after dscale; header has a 5th field U."""
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']; sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; H = sd['rnn.cells.0.out.weight'].shape[1]; nb = sd['m1'].shape[1]; U = int(bool(c.get('unmix')))
    F = [sd['feat.dscale']]
    if U:
        import sys; sys.path.insert(0, '/workspace/cx'); from common import Unmix
        um = Unmix([f'/workspace/cx/runs/{"pnl2n" if c.get("unmix") == 2 else "pnl"}_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
        for i, (lo, hi), K, a, b in um.blocks:
            assert hi - lo == 11
            F += [np.array([lo, K, a, b], np.float64), sd[f'feat.um.cum{i}'], sd[f'feat.um.sl{i}'], sd[f'feat.um.W{i}'], sd[f'feat.um.mu{i}'], sd[f'feat.um.sd{i}'], sd[f'feat.um.dsd{i}']]
    F += [sd['rnn.inp.bias']]; Hm = [sd['rnn.inp.weight']]
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, b1, g2, b2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n1.{l}.bias'], sd[f'rnn.n2.{l}.weight'], sd[f'rnn.n2.{l}.bias']
        Wl, bl, Wm, bm = sd[p + 'lin.weight'], sd[p + 'lin.bias'], sd[f'rnn.mlps.{l}.0.weight'], sd[f'rnn.mlps.{l}.0.bias']
        F += [Wl @ b1 + bl, sd[p + 'out.bias'], Wm @ b2 + bm]; Hm += [Wl * g1[None], sd[p + 'out.weight'], Wm * g2[None]]
    F += [sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]; Hm += [sd['head.weight'][:2 * nb]]
    cat = lambda xs, t: np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in xs]).astype(t))
    return (cat(F, np.float32), cat(Hm, np.float16)), (d, H, L, nb, U)


class CMinGRU16U(CMinGRU16):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wh = [w[1] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(112 + 1 + 44 + h[2] * h[1] + 2 * 112 + 176 + 6 * max(h[0], h[1]) + 2 * h[3] + 16, np.float32) for h in dims]
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()


def pack8u(path):
    """int8 per-row-scaled matrices for mgu8.c: returns ((F float32, W int8, SC float32), dims). F identical to pack16u."""
    (F, _), dims = pack16u(path)
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']; sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    L = c['layers']; nb = sd['m1'].shape[1]; mats = [sd['rnn.inp.weight']]
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, g2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n2.{l}.weight']
        mats += [sd[p + 'lin.weight'] * g1[None], sd[p + 'out.weight'], sd[f'rnn.mlps.{l}.0.weight'] * g2[None]]
    mats += [sd['head.weight'][:2 * nb]]
    Ws, Ss = [], []
    for M in mats:
        s = np.abs(M).max(1) / 127.0 + 1e-12; Ws.append(np.clip(np.round(M / s[:, None]), -127, 127).astype(np.int8).ravel()); Ss.append(s.astype(np.float32))
    return (F, np.ascontiguousarray(np.concatenate(Ws)), np.ascontiguousarray(np.concatenate(Ss))), dims


class CMinGRU8U(CMinGRU16U):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wq = [w[1] for w, _ in packs]; self.Sc = [w[2] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(112 + 1 + 44 + h[2] * h[1] + 2 * 112 + 176 + 6 * max(h[0], h[1]) + 2 * h[3] + 16, np.float32) for h in dims]
        P = C.POINTER(C.c_float); PB = C.POINTER(C.c_int8)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Wqp = (PB * nm)(*[w.ctypes.data_as(PB) for w in self.Wq]); self.Scp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Sc])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()
    def step(self, x):
        x = np.ascontiguousarray(x, np.float32); self.lib.mg_step(self.nm, self.hp, self.Wfp, self.Wqp, self.Scp, self.Sp, x.ctypes.data_as(self.C.POINTER(self.C.c_float)), self.op)
        return self.out.copy()


def pack16e(path):
    """Layout for mgu16e.c: pack16u plus optional shared encoder (cfg senc=E) and head skip (cfg hskip); header (d,H,L,nb,U,E,S)."""
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']; sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; H = sd['rnn.cells.0.out.weight'].shape[1]; nb = sd['m1'].shape[1]; U = int(bool(c.get('unmix')))
    E = int(c.get('senc', 0) or 0); S = int(c.get('hskip', 0) or 0)
    F = [sd['feat.dscale']]
    if U:
        import sys; sys.path.insert(0, '/workspace/cx'); from common import Unmix
        um = Unmix([f'/workspace/cx/runs/{"pnl2n" if c.get("unmix") == 2 else "pnl"}_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
        for i, (lo, hi), K, a, b in um.blocks:
            F += [np.array([lo, K, a, b], np.float64), sd[f'feat.um.cum{i}'], sd[f'feat.um.sl{i}'], sd[f'feat.um.W{i}'], sd[f'feat.um.mu{i}'], sd[f'feat.um.sd{i}'], sd[f'feat.um.dsd{i}']]
    Hm = []
    if E: F += [sd['senc.0.bias']]; Hm += [sd['senc.0.weight']]; assert sd['senc.0.weight'].shape == (E, 192)
    F += [sd['rnn.inp.bias']]; Hm += [sd['rnn.inp.weight']]
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, b1, g2, b2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n1.{l}.bias'], sd[f'rnn.n2.{l}.weight'], sd[f'rnn.n2.{l}.bias']
        Wl, bl, Wm, bm = sd[p + 'lin.weight'], sd[p + 'lin.bias'], sd[f'rnn.mlps.{l}.0.weight'], sd[f'rnn.mlps.{l}.0.bias']
        F += [Wl @ b1 + bl, sd[p + 'out.bias'], Wm @ b2 + bm]; Hm += [Wl * g1[None], sd[p + 'out.weight'], Wm * g2[None]]
    F += [sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]; Hm += [sd['head.weight'][:2 * nb]]
    cat = lambda xs, t: np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in xs]).astype(t))
    return (cat(F, np.float32), cat(Hm, np.float16)), (d, H, L, nb, U, E, S)


class CMinGRU16E(CMinGRU16U):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wh = [w[1] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(112 + 1 + 44 + h[2] * h[1] + 2 * 112 + 176 + 6 * max(h[0], h[1]) + 2 * h[3] + (2 * h[5] + 16) + (h[0] + 400) + 32, np.float32) for h in dims]
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()


def pack16g(path):
    """Layout for mgu16g.c: pack16e plus optional side-shared encoder (cfg sside=SS); header (d,H,L,nb,U,E,S,SS)."""
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']; sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    SS = int(c.get('sside', 0) or 0)
    if not SS:
        (Fp, Hp), dims = pack16e(path); return (Fp, Hp), tuple(dims) + (0,)
    assert not c.get('senc') and not c.get('hskip')
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; H = sd['rnn.cells.0.out.weight'].shape[1]; nb = sd['m1'].shape[1]
    import sys; sys.path.insert(0, '/workspace/cx'); from common import Unmix
    F = [sd['feat.dscale']]
    um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    for i, (lo, hi), K, a, b in um.blocks:
        F += [np.array([lo, K, a, b], np.float64), sd[f'feat.um.cum{i}'], sd[f'feat.um.sl{i}'], sd[f'feat.um.W{i}'], sd[f'feat.um.mu{i}'], sd[f'feat.um.sd{i}'], sd[f'feat.um.dsd{i}']]
    rest = sd['srest']; assert rest.shape == (48,)
    G = sd['sgrp']; exp = []
    for k, (px, vo) in enumerate(((0, 22), (11, 33), (52, 74), (63, 85))):
        exp.append(list(range(px, px + 11)) + list(range(112 + px, 112 + px + 11)) + list(range(vo, vo + 11)) + list(range(112 + vo, 112 + vo + 11)) + list(range(224 + 44 * k, 224 + 44 * k + 44)))
    assert (G == np.array(exp)).all(), 'group layout mismatch'
    F += [sd['sside_sc'], sd['sside_b'], sd['sside_lin.bias'], rest.astype(np.float64)]; Hm = [sd['sside_lin.weight']]
    F += [sd['rnn.inp.bias']]; Hm += [sd['rnn.inp.weight']]; assert sd['rnn.inp.weight'].shape[1] == 4 * SS + 48
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, b1, g2, b2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n1.{l}.bias'], sd[f'rnn.n2.{l}.weight'], sd[f'rnn.n2.{l}.bias']
        Wl, bl, Wm, bm = sd[p + 'lin.weight'], sd[p + 'lin.bias'], sd[f'rnn.mlps.{l}.0.weight'], sd[f'rnn.mlps.{l}.0.bias']
        F += [Wl @ b1 + bl, sd[p + 'out.bias'], Wm @ b2 + bm]; Hm += [Wl * g1[None], sd[p + 'out.weight'], Wm * g2[None]]
    F += [sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]; Hm += [sd['head.weight'][:2 * nb]]
    cat = lambda xs, t: np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in xs]).astype(t))
    return (cat(F, np.float32), cat(Hm, np.float16)), (d, H, L, nb, 1, 0, 0, SS)


def sbuf16g(h):
    """state/scratch floats needed by mgu16g for header h=(d,H,L,nb,U,E,S,SS)"""
    d, H, L, nb, U, E, S, SS = [int(v) for v in h]
    return 112 + 1 + 44 + L * H + 2 * 112 + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48) + (d + 400) + 32


class CMinGRU16G(CMinGRU16U):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wh = [w[1] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(sbuf16g(h), np.float32) for h in dims]
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()


def pack16h(path):
    """Layout for mgu16h.c: pack16g plus optional hierarchical encoder (cfg hier=HI, needs sside); header (d,H,L,nb,U,E,S,SS,HI)."""
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']; HI = int(c.get('hier', 0) or 0)
    if not HI:
        (Fp, Hp), dims = pack16g(path); return (Fp, Hp), tuple(dims) + (0,)
    sd = {k: v.double().numpy() for k, v in ck['sd'].items()}; SS = int(c['sside'])
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; H = sd['rnn.cells.0.out.weight'].shape[1]; nb = sd['m1'].shape[1]
    import sys; sys.path.insert(0, '/workspace/cx'); from common import Unmix
    F = [sd['feat.dscale']]
    um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    for i, (lo, hi), K, a, b in um.blocks:
        F += [np.array([lo, K, a, b], np.float64), sd[f'feat.um.cum{i}'], sd[f'feat.um.sl{i}'], sd[f'feat.um.W{i}'], sd[f'feat.um.mu{i}'], sd[f'feat.um.sd{i}'], sd[f'feat.um.dsd{i}']]
    assert (sd['htr0'] == np.array(list(range(44, 52)) + list(range(156, 164)))).all() and (sd['htr1'] == np.array(list(range(96, 104)) + list(range(208, 216)))).all()
    assert (sd['hex'] == np.array(list(range(104, 112)) + list(range(216, 224)))).all()
    F += [sd['sside_sc'], sd['sside_b'], sd['sside_lin.bias'], sd['srest'].astype(np.float64), sd['hier_lin.bias']]; Hm = [sd['sside_lin.weight'], sd['hier_lin.weight']]
    assert sd['hier_lin.weight'].shape == (HI, 2 * SS + 16) and sd['rnn.inp.weight'].shape[1] == 2 * HI + 16
    F += [sd['rnn.inp.bias']]; Hm += [sd['rnn.inp.weight']]
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, b1, g2, b2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n1.{l}.bias'], sd[f'rnn.n2.{l}.weight'], sd[f'rnn.n2.{l}.bias']
        Wl, bl, Wm, bm = sd[p + 'lin.weight'], sd[p + 'lin.bias'], sd[f'rnn.mlps.{l}.0.weight'], sd[f'rnn.mlps.{l}.0.bias']
        F += [Wl @ b1 + bl, sd[p + 'out.bias'], Wm @ b2 + bm]; Hm += [Wl * g1[None], sd[p + 'out.weight'], Wm * g2[None]]
    F += [sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]; Hm += [sd['head.weight'][:2 * nb]]
    cat = lambda xs, t: np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in xs]).astype(t))
    S = int(c.get('hskip', 0) or 0); assert sd['head.weight'].shape[1] == (8 * d + 2 * HI + 16 if S == 3 else (4 * d + 2 * HI + 16 if S == 2 else d + S * (2 * HI + 16)))   # head skip: head sees [z, rnn input] or [z, ms, rnn input]
    return (cat(F, np.float32), cat(Hm, np.float16)), (d, H, L, nb, 1, 0, S, SS, HI)


def sbuf16h(h):
    d, H, L, nb, U, E, S, SS, HI = [int(v) for v in h]
    return 112 + 1 + 44 + L * H + 7 * d + 2 * 112 + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 16) + (8 * d + 400) + 64


class CMinGRU16H(CMinGRU16U):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wh = [w[1] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(sbuf16h(h), np.float32) for h in dims]
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()


def share_inputs16(packs):
    """mgu16i: mark models whose input block (dscale + unmix parameters) equals model 0's -> header U = 2 (copy model 0's features)."""
    def nin(Fp):
        n = NF_; F = Fp[NF_:]
        for _ in range(4):
            K = int(F[1]); k = 4 + 11 * (K + 1) + 11 * K + 121 + 33; n += k; F = F[k:]
        return n
    out = [packs[0]]; F0 = packs[0][0][0]; n0 = nin(F0)
    for (Fp, Hp), dims in packs[1:]:
        dims = list(dims)
        if dims[4] == 1 and packs[0][1][4] == 1 and nin(Fp) == n0 and np.array_equal(Fp[:n0], F0[:n0]): dims[4] = 2
        out.append(((Fp, Hp), tuple(dims)))
    return out
NF_ = 112


def pack16x(path):
    """Layout for mgu16x.c: pack16h plus optional slow context (cfg sx 'tau1,tau2'; HI path only); header (d,H,L,nb,U,E,S,SS,HI,SX)."""
    ck = torch.load(path, weights_only=False, map_location='cpu'); c = ck['cfg']
    taus = [float(t) for t in c.get('sx', '').split(',')] if c.get('sx') else []; SX = len(taus)
    if not SX:
        (Fp, Hp), dims = pack16h(path); return (Fp, Hp), tuple(dims) + (0,)
    sd = {k: v.double().numpy() for k, v in ck['sd'].items()}; SS = int(c['sside']); HI = int(c['hier']); S = int(c.get('hskip', 0) or 0); assert HI and SS
    L = c['layers']; d = sd['rnn.inp.weight'].shape[0]; H = sd['rnn.cells.0.out.weight'].shape[1]; nb = sd['m1'].shape[1]
    import sys; sys.path.insert(0, '/workspace/cx'); from common import Unmix
    F = [sd['feat.dscale'], np.array([1.0 / t for t in taus])]
    um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    for i, (lo, hi), K, a, b in um.blocks:
        F += [np.array([lo, K, a, b], np.float64), sd[f'feat.um.cum{i}'], sd[f'feat.um.sl{i}'], sd[f'feat.um.W{i}'], sd[f'feat.um.mu{i}'], sd[f'feat.um.sd{i}'], sd[f'feat.um.dsd{i}']]
    F += [sd['sside_sc'], sd['sside_b'], sd['sside_lin.bias'], sd['srest'].astype(np.float64), sd['hier_lin.bias'], sd['sx_proj.bias']]
    Hm = [sd['sside_lin.weight'], sd['hier_lin.weight'], sd['sx_proj.weight']]
    assert sd['sx_proj.weight'].shape == (16, 2 * SX * 112) and sd['rnn.inp.weight'].shape[1] == 2 * HI + 32
    F += [sd['rnn.inp.bias']]; Hm += [sd['rnn.inp.weight']]
    for l in range(L):
        p = f'rnn.cells.{l}.'; g1, b1, g2, b2 = sd[f'rnn.n1.{l}.weight'], sd[f'rnn.n1.{l}.bias'], sd[f'rnn.n2.{l}.weight'], sd[f'rnn.n2.{l}.bias']
        Wl, bl, Wm, bm = sd[p + 'lin.weight'], sd[p + 'lin.bias'], sd[f'rnn.mlps.{l}.0.weight'], sd[f'rnn.mlps.{l}.0.bias']
        F += [Wl @ b1 + bl, sd[p + 'out.bias'], Wm @ b2 + bm]; Hm += [Wl * g1[None], sd[p + 'out.weight'], Wm * g2[None]]
    F += [sd['head.bias'][:2 * nb], sd['m1'], sd['m0']]; Hm += [sd['head.weight'][:2 * nb]]
    assert sd['head.weight'].shape[1] == (8 * d + 2 * HI + 32 if S == 3 else (4 * d + 2 * HI + 32 if S == 2 else d + S * (2 * HI + 32)))
    cat = lambda xs, t: np.ascontiguousarray(np.concatenate([np.asarray(x).ravel() for x in xs]).astype(t))
    return (cat(F, np.float32), cat(Hm, np.float16)), (d, H, L, nb, 1, 0, S, SS, HI, SX)


def sbuf16x(h):
    d, H, L, nb, U, E, S, SS, HI, SX = [int(v) for v in h]
    return 112 + 1 + 44 + L * H + 2 * SX * 112 + 7 * d + 2 * 112 + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (8 * d + 400) + 2 * SX * 112 + 64


class CMinGRU16X(CMinGRU16U):
    def __init__(self, so, packs):
        import ctypes as C
        self.lib = C.CDLL(so); self.C = C; self.lib.mg_step.restype = None; nm = len(packs); self.nm = nm
        self.Wf = [w[0] for w, _ in packs]; self.Wh = [w[1] for w, _ in packs]; dims = [h for _, h in packs]; self.dims = dims
        self.hdr = np.ascontiguousarray(np.array(dims, np.int32).ravel())
        self.S = [np.zeros(sbuf16x(h), np.float32) for h in dims]
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.Wfp = (P * nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.reset()
