"""Shared data access, metric and model code."""
import numpy as np, torch, torch.nn as nn, os
# NOTE: compile caches must stay on an exec-capable filesystem: /dev/shm is mounted noexec (Triton .so 'failed to map segment'),
# so TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR / TMPDIR are left at their defaults (run at most one compiled job at a time on main: its disk is ~97% full).
torch.set_num_threads(int(os.environ.get('TORCH_NT', '6')))      # cap CPU threads per process: on many-core boxes the default (1 per core)
                                                                 # oversubscribes when 3 jobs share a box (support-2 128 cores: GPU 4%, load 110)

D = '/workspace/cx/data/'
PCONST = float(os.environ.get('CX_PERIOD', '1'))      # period flag used at inference by --period models (1 = most recent period)
L, WARM, NF = 20000, 99, 112
CLIP = 2.0


class V32:
    """Feature memmap with volume (and trade) columns restored to full float32 precision: x16 + residual.  R: cols 22..(22+R.shape[-1]) (i0 volumes [+ i0 trades]); R1 (optional): cols 74..96 (i1 volumes)."""
    def __init__(self, X, R, R1=None): self.X, self.R, self.R1, self.shape, self.dtype = X, R, R1, X.shape, np.float32
    def __len__(self): return self.shape[0]
    def __getitem__(self, k):
        x = np.asarray(self.X[k]).astype(np.float32); x[..., 22:22 + self.R.shape[-1]] += np.asarray(self.R[k]).astype(np.float32)
        if self.R1 is not None: x[..., 74:96] += np.asarray(self.R1[k]).astype(np.float32)
        return x

def load(name):
    X = np.load(D + f'{name}_x.npy', mmap_mode='r')
    Y = np.load(D + f'{name}_y.npy', mmap_mode='r')
    if os.environ.get('CX_V32', '0') == '1': X = V32(X, np.load(D + f'{name}_v32res.npy', mmap_mode='r'), np.load(D + f'{name}_v32res_i1.npy', mmap_mode='r') if os.path.exists(D + f'{name}_v32res_i1.npy') else None)     # full-precision volumes
    return X, Y


def splits():
    """train: fit / holdout (no mask).  valid: V1 (selection, mask model) / V2 (clean test)."""
    r = np.random.RandomState(0)
    p = r.permutation(10607)
    vp = r.permutation(1873)
    return dict(fit=np.sort(p[400:]), hold=np.sort(p[:400]), v1=np.sort(vp[:936]), v2=np.sort(vp[936:]))


def wcorr_np(y, p, w=None):
    """Official metric for one target (float64).  w: optional extra row weights."""
    y = np.clip(y.astype(np.float64), -CLIP, CLIP); p = np.clip(p.astype(np.float64), -CLIP, CLIP)
    ww = np.abs(y) if w is None else np.abs(y) * w
    s = ww.sum(); my = (ww * y).sum() / s; mp = (ww * p).sum() / s
    yc, pc = y - my, p - mp
    return float((ww * yc * pc).sum() / np.sqrt((ww * yc * yc).sum() * (ww * pc * pc).sum() + 1e-30))


def score(Y, P, M=None):
    """Y,P: (N,L,2); M: bool/float (N,L) or None (all rows >= WARM)."""
    Y = Y[:, WARM:]; P = P[:, WARM:]
    if M is None:
        r = [wcorr_np(Y[..., k].ravel(), P[..., k].ravel()) for k in range(2)]
    else:
        M = M[:, WARM:]
        if M.dtype == bool:
            r = [wcorr_np(Y[..., k][M], P[..., k][M]) for k in range(2)]
        else:
            r = [wcorr_np(Y[..., k].ravel(), P[..., k].ravel(), M.ravel()) for k in range(2)]
    return float(np.mean(r)), r


def ema(v, s0, a):
    """Exact EMA s_t = (1-a) s_{t-1} + a v_t along dim 1 (float64 cumsum trick; needs a*T <~ 30). v (B,T,F), s0 (B,F)."""
    T = v.shape[1]; d = 1.0 - a
    k = torch.arange(T, device=v.device, dtype=torch.float64)
    c = torch.cumsum(v.double() * (d ** -k)[None, :, None], 1)
    return ((d ** k)[None, :, None] * (d * s0.double()[:, None] + a * c)).float()


class PLR(nn.Module):
    """Post-nonlinear low-rank decoding of price blocks (pnl_lowrank.py): per-column monotone g then a k x C projection U.
    Per block returns clamp((s-mu)/sd) and clamp(ds/dsd) (2k features)."""
    def __init__(self, files):
        super().__init__(); self.blocks = []
        for i, f in enumerate(files):
            d = torch.load(f); C = d['U'].shape[1]; K = d['K']
            sl = torch.nn.functional.softplus(d['theta']) + 0.02
            cum = torch.cat([torch.zeros(C, 1), torch.cumsum(sl, 1)], 1) * (d['b'] - d['a']) / K
            for n, v in (('sl', sl), ('cum', cum), ('U', d['U']), ('mu', d['mu']), ('sd', d['sd']), ('dsd', d['dsd'])): self.register_buffer(f'{n}{i}', v.float())
            self.blocks.append((i, d['cols'], K, d['a'], d['b']))
        self.out = sum(2 * torch.load(f)['U'].shape[0] for f in files)
    def g(self, i, z, K, a, b):
        sl = getattr(self, f'sl{i}'); cum = getattr(self, f'cum{i}')
        u = ((z - a) / (b - a) * K).clamp(0, K - 1e-4); j = u.floor().long(); fr = u - j
        ar = torch.arange(z.shape[-1], device=z.device).expand_as(j)
        return cum[ar, j] + fr * sl[ar, j] * (b - a) / K
    def forward(self, x, prev):
        xp = torch.cat([prev[:, None], x[:, :-1]], 1); outs = []
        for i, (lo, hi), K, a, b in self.blocks:
            U = getattr(self, f'U{i}'); s = self.g(i, x[..., lo:hi].float(), K, a, b) @ U.T; sp = self.g(i, xp[..., lo:hi].float(), K, a, b) @ U.T
            outs += [((s - getattr(self, f'mu{i}')) / getattr(self, f'sd{i}')).clamp(-5, 5), ((s - sp) / getattr(self, f'dsd{i}')).clamp(-5, 5)]
        return torch.cat(outs, -1)


PNLQ = os.environ.get('CX_PNLQ', 'pnl')      # prefix of the volume-unmixing files; 'pnlq' = exact p-grid refit of 11-10 (pnlq.py)


class Unmix(nn.Module):
    """Applies the fitted post-nonlinear unmixing s = W g(z) to the four volume blocks and builds order-event features:
    s, clipped ds, and a signed one-hot of the dominant changed component (which level changed, up or down)."""
    def __init__(self, files):
        super().__init__()
        self.blocks = []
        for i, f in enumerate(files):
            d = torch.load(f); C = d['W'].shape[0]
            if d.get('pgrid'):      # 11-10 (pnlq.py): exact nonlinearity family of the data = piecewise linear in p = Phi(z) with knots at k/99; float64 buffers, K = 0 marks the variant
                sl = torch.nn.functional.softplus(d['theta'].double()) + 1e-4; cum = torch.cat([torch.zeros(C, 1, dtype=torch.float64), torch.cumsum(sl, 1)], 1)
                for n_, v_ in (('sl', sl), ('cum', cum), ('W', d['W'].double()), ('mu', d['mu'].double()), ('sd', d['sd'].double()), ('dsd', d['dsd'].double())): self.register_buffer(f'{n_}{i}', v_, persistent=False)
                self.blocks.append((i, d['cols'], 0, 0.0, 0.0)); continue
            K = d['K']
            sl = torch.nn.functional.softplus(d['theta'].expand(C, K)) + 0.02
            cum = torch.cat([torch.zeros(C, 1), torch.cumsum(sl, 1)], 1) * (d['b'] - d['a']) / K
            self.register_buffer(f'sl{i}', sl); self.register_buffer(f'cum{i}', cum); self.register_buffer(f'W{i}', d['W'])
            self.register_buffer(f'mu{i}', d.get('mu', torch.zeros(C))); self.register_buffer(f'sd{i}', d.get('sd', torch.ones(C))); self.register_buffer(f'dsd{i}', d.get('dsd', torch.ones(C)))
            self.blocks.append((i, d['cols'], K, d['a'], d['b']))
        self.out = sum(4 * (c[1] - c[0]) for _, c, _, _, _ in self.blocks)

    def g(self, i, z, K, a, b):
        sl = getattr(self, f'sl{i}'); cum = getattr(self, f'cum{i}')
        u = ((z - a) / (b - a) * K).clamp(0, K - 1e-4); j = u.floor().long(); fr = u - j
        ar = torch.arange(z.shape[-1], device=z.device).expand_as(j)
        return cum[ar, j] + fr * sl[ar, j] * (b - a) / K

    def forward(self, x, prev):
        # x (B,T,112) float32, prev (B,112) previous row
        xp = torch.cat([prev[:, None], x[:, :-1]], 1); outs = []
        for i, (lo, hi), K, a, b in self.blocks:
            W = getattr(self, f'W{i}')
            if K == 0:
                with torch.autocast('cuda', enabled=False):
                    sl = getattr(self, f'sl{i}'); cum = getattr(self, f'cum{i}')
                    def gq(z):
                        pc = torch.special.ndtr(z.double()) * 99.0; j = pc.floor().clamp(0, 98).long(); ar = torch.arange(z.shape[-1], device=z.device).expand_as(j)
                        return cum[ar, j] + (pc - j) * sl[ar, j]
                    gz = gq(x[..., lo:hi]); s = gz @ W.T; ds = (gz - gq(xp[..., lo:hi])) @ W.T
                    e = ds.abs(); mx, am = e.max(-1, keepdim=True)
                    oh = torch.zeros_like(ds).scatter_(-1, am, 1.0) * (e >= mx) * (mx > 1e-6) * torch.sign(ds)
                    dom = (e * e).max(-1, keepdim=True)[0] / ((e * e).sum(-1, keepdim=True) + 1e-18)
                    outs += [torch.asinh((s - getattr(self, f'mu{i}')) / getattr(self, f'sd{i}')).clamp(-8, 8).float(), torch.asinh(ds).clamp(-6, 6).float(), oh.float(), (oh * dom).float()]
                continue
            s = self.g(i, x[..., lo:hi].float(), K, a, b) @ W.T; sp = self.g(i, xp[..., lo:hi].float(), K, a, b) @ W.T
            ds = s - sp; e = ds.abs(); mx, am = e.max(-1, keepdim=True)
            oh = torch.zeros_like(ds).scatter_(-1, am, 1.0) * (e >= mx) * (mx > 1e-4) * torch.sign(ds)
            dom = (e * e).max(-1, keepdim=True)[0] / ((e * e).sum(-1, keepdim=True) + 1e-12)
            outs += [((s - getattr(self, f'mu{i}')) / getattr(self, f'sd{i}')).clamp(-5, 5), (ds / getattr(self, f'dsd{i}')).clamp(-5, 5), oh, oh * dom]
        return torch.cat(outs, -1).to(x.dtype)


QTD = [int(os.environ.get('CX_QTD', '0'))]      # 11-10: 1 = EXACT decode of the four volume blocks (runs/qtd.pt, cx/qt/) replaces the fitted post-nonlinear unmixing (Feat.um); needs the regime index of each sequence


class UnmixQ(nn.Module):
    """Exact decode of the volume blocks (11-10).  Data model verified on float32 valid: z_j = Phi^-1(Q_r(u_j)), u = A n, with ONE quantile map Q_r per regime (100 quantiles: u is
    piecewise linear in p = Phi(z), 99 bins, the two extreme bins ~100x wider) shared by all 44 volume columns, A orthogonal 11x11 per side, n = integer raw quantities.
    Same output layout as Unmix, per block: [level 11, increment 11, signed one-hot of the dominant changed source 11, one-hot * dominance 11].  reg_r (B,) = regime index, set by the caller."""
    def __init__(self, f=None, variant=1):
        super().__init__(); self.vfull = variant; volv = variant // 100; pxv = (variant // 10) % 10; variant = variant % 10      # variant = 100 * (volume table version - 1) + 10 * (price/trade table version - 1) + base variant
        f = f or {0: '/workspace/cx/runs/qtd.pt', 1: '/workspace/cx/runs/qtd_v2.pt', 2: '/workspace/cx/runs/qtd_v3.pt', 3: '/workspace/cx/runs/qtd_v3m.pt', 4: '/workspace/cx/runs/qtd_v4.pt', 5: '/workspace/cx/runs/qtd_v4_sym.pt'}[volv]; d = torch.load(f, weights_only=False); sl = torch.exp(d['L'].double()); cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl, 1)], 1)
        self.variant = variant      # 1: [asinh level, increment, one-hot, one-hot*dominance]; 2: level = clamp((n - med) / robust sd, +-5) (linear); 3: as 1 but the 4th slot = the 11 LEVEL features of the old fitted Unmix
        self.register_buffer('scl', torch.maximum(d['iqr'] / 1.35, 2 * d['dsc']).double(), persistent=False)
        if variant == 3: self.old = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
        for n_, v_ in (('sl', sl), ('cum', cum), ('A', d['A'].double()), ('med', d['med'].double()), ('sc', torch.maximum(d['iqr'], 2 * d['dsc']).double()), ('dsc', d['dsc'].double()), ('off', torch.as_tensor(d['off']).double() if 'off' in d else torch.zeros(4, 4, 11, dtype=torch.float64))): self.register_buffer(n_, v_, persistent=False)      # off (v2 tables): per-source shift that makes the decoded LEVELS integer lots
        self.blocks = [(0, (22, 33)), (1, (33, 44)), (2, (74, 85)), (3, (85, 96))]; self.out = 176; self.reg_r = None
        if variant in (7, 8):      # 11-10: volumes as the order book they are: per side [echo, volume of rank 1..10] in LOTS (c0 = constant of the map, sign and rank order of the sources), log2 scale, same layout for bid and ask
            rk = torch.as_tensor(d['rank']).long(); sg = torch.as_tensor(d['sign']).double(); idx = torch.cat([torch.zeros(2, 1, dtype=torch.long), rk], 1); sgn = torch.gather(sg, 1, idx); sgn[:, 0] = torch.tensor([1.0, -1.0], dtype=torch.float64)      # echo: bid +, ask - (one-row change of the best volume)
            for n_, v_ in (('c0', torch.as_tensor(d['c0']).double()), ('ridx', idx), ('rsgn', sgn), ('lmed', torch.as_tensor(d['lmed']).double()), ('lsc', torch.as_tensor(d['lsc']).double())): self.register_buffer(n_, v_, persistent=False)
        if variant == 8:      # 11-10: + tx(): the 104 instrument columns DECODED (book in rank order, same layout for bid and ask), used by Feat in place of the raw levels and for the row differences
            dq_ = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); dd_ = torch.load('/workspace/cx/runs/qdp.pt', weights_only=False)
            for n_, v_ in (('pq', dq_['q'].double()), ('pA0', (dq_['A0'] / dq_['nw']).double()), ('pA1', (dq_['A1'] / dq_['nw']).double()), ('tG', dq_['dvG'].double()), ('tQ', dq_['dvQ'].double()), ('dG', dd_['q'].double()), ('dQ', dd_['Q'].double())): self.register_buffer(n_, v_, persistent=False)
        self.px = variant in (4, 5, 9); self.tr = variant in (5, 6)      # 9: LOBGRID = variant 1 + 44 scale-free physical half-tick cumulative depth profile features
        if variant == 9:
            for n_, v_ in (('c0', torch.as_tensor(d['c0']).double()), ('med_tot', torch.as_tensor(d['med_tot']).double()), ('sc_tot', torch.as_tensor(d['sc_tot']).double()), ('lob_d', torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 22.0], dtype=torch.float64))): self.register_buffer(n_, v_, persistent=False)
        if self.px or self.tr:
            dq_ = torch.load('/workspace/cx/runs/qpx_v2.pt' if (pxv or variant == 9) else '/workspace/cx/runs/qpx.pt', weights_only=False)      # v2: price maps exact in r2/r3 too (r0/r1 identical)
            for n_, v_ in (('pq', dq_['q'].double()), ('pA0', (dq_['A0'] / dq_['nw']).double()), ('pA1', (dq_['A1'] / dq_['nw']).double()), ('tG', dq_['dvG'].double()), ('tQ', dq_['dvQ'].double())): self.register_buffer(n_, v_, persistent=False)
            self.out += (44 if self.px else 0) + (10 if self.tr else 0)      # layout after the 176: px [i0 bid 11, i0 ask 11, i1 bid 11, i1 ask 11], then trades [i0 5, i1 5]

    def tx(self, x):
        """x (B,T,112) raw -> (B,T,112) decoded, column for column in the same blocks: per instrument [bid prices 11: mid echo, log2 best distance, 9 log2 gaps | ask prices 11 | bid volumes 11: echo, 10 log2 volumes by rank | ask volumes 11 |
        trade prices 4: (a, da, b, db) half ticks / 4 | trade volumes 4: asinh / 2], extras unchanged.  Under the bid/ask mirror this is a signed permutation of columns (MIRP / MIRS below)."""
        r = self.reg_r; T = x.shape[1]; out = []
        with torch.autocast('cuda', enabled=False):
            def gk(z, tab):
                pc = torch.special.ndtr(z.double()) * 99.0; j = pc.floor().clamp(0, 98).long(); g0 = torch.gather(tab, 2, j); return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)
            pt = self.pq[r][:, None, :].expand(-1, T, -1); vt = torch.cat([self.cum, self.cum[:, -1:]], 1)[r][:, None, :].expand(-1, T, -1) if False else None
            sl = self.sl[r][:, None, :].expand(-1, T, -1); cum = self.cum[r][:, None, :].expand(-1, T, -1); c0 = self.c0[r][:, None, None]
            def gq(z):
                pc = torch.special.ndtr(z.double()) * 99.0; j = pc.floor().clamp(0, 98).long(); return torch.gather(cum, 2, j) + (pc - j) * torch.gather(sl, 2, j)
            dt = self.dG[r][:, None, :].expand(-1, T, -1); tt = self.tG[r][:, None, :].expand(-1, T, -1)
            for k, lo in enumerate((0, 52)):
                for sd_, A_ in ((0, self.pA0), (1, self.pA1)):
                    m_ = gk(x[..., lo + 11 * sd_:lo + 11 * sd_ + 11], pt) @ A_.T; dl = -m_[..., 1:]
                    out += [(m_[..., :1].clamp(-8, 8) / 2), torch.log2(dl[..., :1].clamp(1, 64)), torch.log2((dl[..., 1:] - dl[..., :-1]).clamp(2, 128) / 2)]
                for sd_ in (0, 1):
                    bi = 2 * k + sd_; n = ((gq(x[..., lo + 22 + 11 * sd_:lo + 33 + 11 * sd_]) + c0) @ self.A[bi])[..., self.ridx[sd_]] * self.rsgn[sd_]
                    out += [(torch.asinh(n[..., :1]) / 2).clamp(-6, 6), ((torch.log2(n[..., 1:].clamp(min=0.5)) - self.lmed[r, bi][:, None]) / self.lsc[r, bi][:, None]).clamp(-6, 6)]
                out += [((gk(x[..., lo + 44:lo + 48], dt) @ self.dQ).clamp(-16, 16) / 4), (torch.asinh(gk(x[..., lo + 48:lo + 52], tt) @ self.tQ) / 2).clamp(-6, 6)]
            out += [x[..., 104:112].double()]
        return torch.cat(out, -1).to(x.dtype)

    def forward(self, x, prev):
        r = self.reg_r; assert r is not None and r.shape[0] == x.shape[0], 'UnmixQ needs reg_r (regime index per sequence)'
        xp = torch.cat([prev[:, None], x[:, :-1]], 1); T = x.shape[1]; outs = []
        ol = self.old(x, prev).float() if self.variant == 3 else None
        with torch.autocast('cuda', enabled=False):
            sl = self.sl[r][:, None, :].expand(-1, T, -1); cum = self.cum[r][:, None, :].expand(-1, T, -1)
            def gq(z):
                pc = torch.special.ndtr(z.double()) * 99.0; j = pc.floor().clamp(0, 98).long()
                return torch.gather(cum, 2, j) + (pc - j) * torch.gather(sl, 2, j)
            for bi, (lo, hi) in (self.blocks if self.variant in (7, 8) else []):
                sd_ = bi % 2; c0 = self.c0[r][:, None, None]; n = ((gq(x[..., lo:hi]) + c0) @ self.A[bi])[..., self.ridx[sd_]] * self.rsgn[sd_]; np_ = ((gq(xp[..., lo:hi]) + c0) @ self.A[bi])[..., self.ridx[sd_]] * self.rsgn[sd_]
                lev = torch.cat([(torch.asinh(n[..., :1]) / 2).clamp(-6, 6), ((torch.log2(n[..., 1:].clamp(min=0.5)) - self.lmed[r, bi][:, None]) / self.lsc[r, bi][:, None]).clamp(-6, 6)], -1); d = (n - np_) / self.dsc[r, bi][:, None][..., self.ridx[sd_]]      # increments on the same scale as variant 1 (per-source increment scale), so the variant isolates rank order + sign + log2 absolute levels
                e = d.abs(); mx, am = e.max(-1, keepdim=True); oh = torch.zeros_like(d).scatter_(-1, am, 1.0) * (e >= mx) * (mx > 1e-3) * torch.sign(d); dom = (e * e).max(-1, keepdim=True)[0] / ((e * e).sum(-1, keepdim=True) + 1e-18)
                outs += [lev.float(), torch.asinh(d).clamp(-6, 6).float(), oh.float(), (oh * dom).float()]
            n_lob = []
            for bi, (lo, hi) in (self.blocks if self.variant not in (7, 8) else []):
                A = self.A[bi]; gx_ = gq(x[..., lo:hi]); n0 = gx_ @ A; n = n0 + self.off[r, bi][:, None]; d = (n0 - gq(xp[..., lo:hi]) @ A) / self.dsc[r, bi][:, None]
                if self.variant == 9: n_lob.append(((gx_ + self.c0[r][:, None, None]) @ A)[..., 1:].clamp_min(0.0))
                e = d.abs(); mx, am = e.max(-1, keepdim=True)
                oh = torch.zeros_like(d).scatter_(-1, am, 1.0) * (e >= mx) * (mx > 1e-3) * torch.sign(d)
                dom = (e * e).max(-1, keepdim=True)[0] / ((e * e).sum(-1, keepdim=True) + 1e-18)
                lev = ((n - self.med[r, bi][:, None]) / self.scl[r, bi][:, None]).clamp(-5, 5) if self.variant == 2 else torch.asinh((n - self.med[r, bi][:, None]) / self.sc[r, bi][:, None]).clamp(-8, 8)
                outs += [lev.float(), torch.asinh(d).clamp(-6, 6).float(), oh.float(), ol[..., 44 * bi:44 * bi + 11] if self.variant == 3 else (oh * dom).float()]
            if self.px or self.tr:
                def gk(z, tab):      # piecewise-linear map with knot VALUES tab (B,T,100) at p = 0..99
                    pc = torch.special.ndtr(z.double()) * 99.0; j = pc.floor().clamp(0, 98).long(); g0 = torch.gather(tab, 2, j); return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)
                pxo = []; tro = []
                for ik, lo in enumerate((0, 52)):
                    if self.px:
                        tab = self.pq[r][:, None, :].expand(-1, T, -1); mb = gk(x[..., lo:lo + 11], tab) @ self.pA0.T; ma = gk(x[..., lo + 11:lo + 22], tab) @ self.pA1.T
                        if self.variant == 9:
                            for sd_, m_ in ((0, mb), (1, ma)):
                                bi_ = 2 * ik + sd_; dl = (-m_[..., 1:]).clamp(0.5, 256.0); vk = n_lob[bi_]; vtot = vk.sum(-1, keepdim=True)
                                wt = (1.0 - (dl[..., None] - self.lob_d[None, None, None, :]).clamp(0.0, 1.0))      # (B,T,10,8): exact 1 for dl <= delta, smooth 1-ht ramp
                                fcum = ((vk[..., None] * wt).sum(-2) / (vtot + 1.0)).clamp(0.0, 1.0)                 # (B,T,8) scale-free depth profile in [0,1]
                                ltot = torch.asinh((vtot - self.med_tot[r, bi_][:, None, None]) / self.sc_tot[r, bi_][:, None, None]).clamp(-6.0, 6.0)
                                pxo += [(torch.log2(dl[..., :1].clamp(1.0, 64.0)) - 1.0).float(), torch.asinh(m_[..., :1]).clamp(-4.0, 4.0).float(), ltot.float(), (2.0 * fcum - 1.0).float()]
                        else:
                            for m_ in (mb, ma):
                                dl = -m_[..., 1:]; pxo += [torch.log2(dl[..., :1].clamp(1, 64)).float(), torch.asinh(m_[..., :1]).clamp(-4, 4).float(), torch.log2((dl[..., 1:] - dl[..., :-1]).clamp(2, 128) / 2).float()]
                    if self.tr:
                        tab = self.tG[r][:, None, :].expand(-1, T, -1); w_ = gk(x[..., lo + 48:lo + 52], tab) @ self.tQ; x1 = w_[..., 0:1]; x2 = w_[..., 2:3]
                        tro += [torch.asinh(torch.cat([x1, x2, x1 + w_[..., 1:2], x2 + w_[..., 3:4], x1 - x2], -1)).clamp(-10, 10).float()]
                outs += pxo + tro
        return torch.cat(outs, -1).to(x.dtype)


class Feat(nn.Module):
    """x -> [x, clipped scaled diff (, slow context)]; all causal and cheap to stream.
    slow: comma list of time constants; for each, EMA of x and EMA of |diff| (activity) are appended (long-horizon context)."""
    BLOCKS = [(0, 22), (22, 33), (33, 44), (44, 48), (48, 52), (52, 74), (74, 85), (85, 96), (96, 100), (100, 104)]

    def __init__(self, dscale, use_diff=True, slow='', flags=0, unmix=0, center='', zero='', stdz=0, plr=0, hawk=0, qimb=0, qage=0, sx='', dclip=5.0, sxev=0, evd=0, qtd=None):
        self.dclip = dclip; self.sxev = sxev; self.evd = evd      # evd: + [x - x at the last i0 quote change (a6 sentinel)] of the 112 columns, appended to the slow-context block      # sxev: slow-context EMAs advance only on rows where i0 (cols 0-51) changed (i0 event clock)      # clamp of the scaled row differences (default 5 = 5 std of changed-row diffs)
        super().__init__()
        self.sx = [float(t) for t in sx.split(',')] if sx else []      # sx 'tau1,tau2': slow context = [x - EMA_tau(x), EMA_tau(|dx|)] of the raw 112 columns, APPENDED after the standard layout
        self.sxd = 2 * NF * len(self.sx) + (NF if evd else 0)
        self.qage = qage            # qage: log rows since each of the 104 instrument columns last changed (per-level staleness), state = ages of the last row
        self.stdz = stdz            # per-column standardisation of the level inputs (several price columns have std ~0.03)
        if stdz: self.register_buffer('xmu', torch.zeros(NF)); self.register_buffer('xsd', torch.ones(NF))     # only when used: old checkpoints stay loadable
        self.qj = 8 if stdz == 2 else 0                  # stdz=2: + per-column quantile hinge embedding of the standardised levels
        if self.qj:
            self.register_buffer('qk', torch.zeros(NF, self.qj)); self.qproj = nn.Linear(NF * self.qj, 64)
        # center: 'tau;a:b,c:d' -> those level columns are replaced by their deviation from a causal EMA (removes day-level shifts)
        self.ctau = float(center.split(';')[0]) if center else 0.0
        self.ccols = sum([list(range(*map(int, s.split(':')))) for s in center.split(';')[1].split(',')], []) if center else []
        self.zcols = [int(v) for v in zero.split(',')] if zero else []
        self.flags = flags
        self.qtd = (QTD[0] if qtd is None else int(qtd)) if unmix == 1 else 0      # exact volume decode: from the checkpoint cfg when recorded there, else from CX_QTD
        self.um = UnmixQ(variant=self.qtd) if self.qtd else Unmix(([f'/workspace/cx/runs/pnlp_{a}_{b}.pt' for a, b in ((0, 11), (11, 22))] if unmix == 3 else []) + ([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((44, 52), (96, 104))] if unmix == 5 else []) + [f'/workspace/cx/runs/{"pnl2n" if unmix == 2 else PNLQ}_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))]) if unmix else None   # unmix=2: joint refit (pnlflow2); unmix=3: + i0 price blocks; unmix=5: + sparse-unmixed trade blocks
        self.plr = PLR([f'/workspace/cx/runs/plr_{a}_{b}.pt' for a, b in {1: ((0, 11), (11, 22)), 2: ((0, 11), (11, 22), (52, 63), (63, 74)), 3: ((0, 11), (11, 22), (52, 63), (63, 74), (44, 52), (96, 104)), 4: ((44, 52), (96, 104))}[plr]]) if plr else None   # plr 1: i0 prices, 2: +i1 prices, 3: + trades, 4: trades only
        self.register_buffer('dscale', torch.as_tensor(dscale, dtype=torch.float32))
        self.use_diff = use_diff
        self.taus = [float(t) for t in slow.split(',')] if slow else []
        self.out = NF * ((2 if use_diff else 1) + 2 * len(self.taus)) + (len(self.BLOCKS) if flags else 0) + (self.um.out if unmix else 0) + (self.plr.out if plr else 0)
        self.hawk = hawk; self.htaus = [4.0, 16.0, 64.0, 256.0]; self.out += (9 * 4 if hawk else 0)    # hawk: multi-scale counts of 9 event types
        self.qimb = qimb; self.qtaus = [4.0, 16.0, 64.0]; self.out += (2 + 2 * 3 if qimb else 0)          # qimb: best-queue imbalance + depletion-rate EMAs (needs unmix)
        self.out += 64 if self.qj else 0
        self.out += 104 if qage else 0
        self.sig = SIG[0]; self.sigtaus = [16.0, 128.0, 1024.0]
        if self.sig: assert unmix == 1, 'CX_SIG needs unmix 1'; self.sxd += 3 * len(self.sigtaus)     # path signature: Levy areas of (qb, qa, qb-qa) pairs at 3 scales
        self.rank = RANK[0]; self.rkoffs = [list(range(1, 33)), list(range(8, 257, 8))]
        if self.rank: self.sxd += NF * len(self.rkoffs)      # causal rank of each raw column in its own recent history (dense 1..32, strided 8..256)
        self.path = PATH[0]; self.ptaus = [30.0, 300.0, 3000.0]
        if self.path:      # integrated price paths of i0 (a6 events) and i1 (transient price-block states, one-row delay), decoded with the 4 per-regime linear dmid decoders (data/dir_w.npy)
            _w = torch.tensor(np.load(D + 'dir_w.npy')[:, 1], dtype=torch.float32); self.register_buffer('pw', _w[:, :22].T.contiguous(), persistent=False); self.register_buffer('pb', _w[:, 22].contiguous(), persistent=False)
            self.sxd += 8 * len(self.ptaus)
        self.tailx = TAILX[0]
        self.xpath = XPATH[0]; self.xtaus = [4.0, 16.0, 64.0, 256.0, 1024.0]
        if self.xpath:      # exact i0 quote moves (dask, dbid in ticks) decoded from [px_t, px_{t-1}] at a6 event rows by a frozen MLP trained on clean events (11-10); raw moves + windowed moves at 5 scales
            _d = torch.load('/workspace/cx/runs/xdec2_w512.pt' if self.xpath == 2 else '/workspace/cx/runs/xdec_w512.pt', map_location='cpu'); self.xK = int(_d['K'])      # xpath 2: decoder v2 (all price-block change rows, (0,0) on echo rows) applied to BOTH instruments (i1 has the same price-block encoding)
            for j, li in enumerate((0, 2, 4, 6)): self.register_buffer(f'xw{j}', _d['sd'][f'{li}.weight'].float().clone()); self.register_buffer(f'xb{j}', _d['sd'][f'{li}.bias'].float().clone())
            self.xnc = 8 if self.xpath == 2 else 4; self.sxd += self.xnc * (1 + len(self.xtaus))
        self.out += self.sxd

    def forward(self, x, prev=None):
        # x (B,T,112); prev: (B,112) last row of previous chunk, or (last row, slow state) when slow features are on
        sxs = None; evs = None; sgs = None; rks = None; pts = None; xps = None
        if self.xpath and prev is not None: prev, xps = prev
        if self.path and prev is not None: prev, pts = prev
        if self.rank and prev is not None: prev, rks = prev
        if self.sig and prev is not None: prev, sgs = prev
        if self.evd and prev is not None: prev, evs = prev
        if self.sx and prev is not None: prev, sxs = prev
        x0 = x
        ag = None
        if self.qage and prev is not None: prev, ag = prev
        qk = None
        if self.qimb and prev is not None: prev, qk = prev
        hk = None
        if self.hawk and prev is not None: prev, hk = prev
        if self.hawk:       # event indicators -> exact multi-scale decayed counts (state carried across chunks in self.last_hk)
            p0 = x[:, :1] if prev is None else (prev[0] if isinstance(prev, tuple) else prev)[:, None]
            xp = torch.cat([p0.to(x.dtype), x[:, :-1]], 1); chg = lambda a, b: (x[..., a:b] != xp[..., a:b]).any(-1)
            e = torch.stack([x[..., 109] < -5, x[..., 110] < -5, x[..., 111] < -5, chg(44, 48), chg(48, 52), chg(96, 100), chg(100, 104), chg(22, 44), chg(74, 96)], -1).float()
            B_, T_ = e.shape[:2]; tau = torch.tensor(self.htaus, device=x.device)
            b_ = (e[..., None] / tau).reshape(B_, T_, -1); la = torch.log1p(-1.0 / tau).repeat(9).expand(B_, T_, -1)
            st = _signed_scan(la.contiguous(), b_, None if hk is None else hk.float()); self.last_hk = st[:, -1].detach()
            hfeat = torch.log1p(st * tau.repeat(9)).to(x.dtype)
        slow = None
        if self.taus and prev is not None: prev, slow = prev
        cs = None
        if self.ccols and prev is not None: prev, cs = prev
        p = x[:, :1] if prev is None else prev[:, None]
        d = x - torch.cat([p, x[:, :-1]], 1)
        d0 = d
        xt = None
        if self.tailx:      # 11-10: decompress the extreme quantile bins (|z| > Phi^-1(98/99)) of volume/trade columns; levels and diffs use the expanded value, unmix/sx keep the raw one
            assert not (self.zcols or self.stdz or self.ccols or self.qj)
            xt = tail_expand(x); d = (xt - torch.cat([tail_expand(p), xt[:, :-1]], 1)).to(d.dtype); xt = xt.to(x.dtype)
        p_raw = p
        if self.zcols:
            x = x.clone(); x[..., self.zcols] = 0; d = d.clone(); d[..., self.zcols] = 0; p = p.clone(); p[..., self.zcols] = 0     # also the previous row (unmix diffs at chunk starts)
        if self.stdz: x = ((x - self.xmu) / self.xsd).clamp(-10, 10)
        qe = [self.qproj(torch.relu(x[..., None].float() - self.qk).flatten(-2)).to(x.dtype)] if self.qj else []
        if self.ccols:
            xc = x[..., self.ccols]; e = ema(xc, xc[:, 0] if cs is None else cs, 1.0 / self.ctau); self.last_c = e[:, -1]
            x = x.clone(); x[..., self.ccols] = (xc - e).to(x.dtype)
        fl = [torch.stack([(d[..., a:b] != 0).any(-1) for a, b in self.BLOCKS], -1).to(x.dtype)] if self.flags else []   # which book/trade block changed on this row
        d = (d * self.dscale).clamp(-self.dclip, self.dclip)
        if self.um is not None: fl = fl + [self.um(x, p[:, 0])]
        if self.plr is not None: fl = fl + [self.plr(x, p[:, 0])]
        if self.hawk: fl = fl + [hfeat]
        if self.qimb:       # decoded best queues (unmix block 0 comp 4 = best bid, block 1 comp 10 = best ask), standardised units
            u = self.um(x, p[:, 0]); qb, qa = u[..., 4], u[..., 44 + 10]; dqb, dqa = u[..., 11 + 4], u[..., 44 + 11 + 10]
            imb = torch.stack([qb - qa, (qb - qa) / (qb.abs() + qa.abs() + 1.0)], -1)
            B_, T_ = qb.shape; tau = torch.tensor(self.qtaus, device=x.device)
            b_ = (torch.stack([dqb, dqa], -1)[..., None] / tau).reshape(B_, T_, -1).float(); la = torch.log1p(-1.0 / tau).repeat(2).expand(B_, T_, -1)
            st = _signed_scan(la.contiguous(), b_, None if qk is None else qk.float()); self.last_qk = st[:, -1].detach()
            fl = fl + [imb.to(x.dtype), (st * tau.repeat(2)).clamp(-10, 10).to(x.dtype)]
        if self.qage:       # rows since last change of columns 0..103 (resettable counter via cummax of change positions; ages carried across chunks)
            B_, T_ = x.shape[:2]; idx = torch.arange(T_, device=x.device, dtype=torch.float32)
            chg = (d[..., :104] != 0)
            lc0 = (-1.0 - ag.float()) if ag is not None else torch.full((B_, 104), -1.0, device=x.device)
            pos = torch.where(chg, idx[None, :, None].expand(B_, T_, 104), lc0[:, None, :].expand(B_, T_, 104))
            age = idx[None, :, None] - torch.cummax(pos, 1)[0]; self.last_ag = age[:, -1].detach()
            fl = fl + [(torch.log1p(age) / 3.0).clamp(0, 3).to(x.dtype)]
        sxf = []
        if self.sx:
            ad0 = d0.abs().float(); xf = x0.float(); ns = []
            for i, tau in enumerate(self.sx):
                s0x = xf[:, 0] if sxs is None else sxs[:, 2 * i]; s0a = torch.zeros_like(xf[:, 0]) if sxs is None else sxs[:, 2 * i + 1]
                if self.sxev:      # i0 event clock: s_t = (1 - a e_t) s_{t-1} + a e_t v_t, e_t = 1 if any i0 column changed
                    ev = ((xf[..., 110:111] < -5) if self.sxev == 2 else (d0[..., :52] != 0).any(-1, keepdim=True)).float()      # sxev 2: i0 PRICE-change clock (a6 sentinel)
                    la = torch.log1p(-ev / tau).expand_as(xf).contiguous()
                    ex = _signed_scan(la, (ev / tau * xf).contiguous(), s0x.float()); ea = _signed_scan(la, (ev / tau * ad0).contiguous(), s0a.float())
                else:
                    ex = ema(xf, s0x, 1.0 / tau); ea = ema(ad0, s0a, 1.0 / tau)
                sxf += [(xf - ex).to(x.dtype), ea.to(x.dtype)]; ns += [ex[:, -1], ea[:, -1]]
            self.last_sx = torch.stack(ns, 1).detach()
        if self.evd:      # change since the last i0 quote change: a long-memory quantity given explicitly (minGRU students lose it in long quiet stretches)
            xf = x0.float(); B_, T_ = xf.shape[:2]; idx = torch.arange(T_, device=x.device)
            pos = torch.where(xf[..., 110] < -5, idx[None], torch.full_like(idx[None], -1)).expand(B_, T_)
            lst = torch.cummax(pos, 1)[0]; xe = torch.gather(xf, 1, lst.clamp(min=0)[..., None].expand(-1, -1, NF))
            ref0 = xf[:, 0] if evs is None else evs.float()
            xe = torch.where((lst >= 0)[..., None], xe, ref0[:, None, :])
            sxf += [(xf - xe).to(x.dtype)]; self.last_ev = xe[:, -1].detach()
        if self.sig:      # path signature (Lyons): Levy area A_t = lam A + (X_i dc_j - X_j dc_i)/2 of decoded best queues, X = c - EMA_tau(c); order of moves, not just size
            u = self.um(x, p[:, 0]); c = torch.stack([u[..., 4], u[..., 54], u[..., 4] - u[..., 54]], -1).float()          # (B,T,3)
            B_, T_ = c.shape[:2]; nt = len(self.sigtaus); prs = [(0, 1), (0, 2), (1, 2)]
            c0 = c[:, :1] if sgs is None else sgs[:, :3][:, None]
            dc = c - torch.cat([c0, c[:, :-1]], 1)
            feats = []; ns = [c[:, -1]]
            for k, tau in enumerate(self.sigtaus):
                a_ = 1.0 / tau; la = torch.full((B_, T_, 3), float(np.log1p(-a_)), device=x.device)
                e0 = c[:, 0] if sgs is None else sgs[:, 3 + 6 * k:6 + 6 * k]
                e = _sigscan(la, (a_ * c).contiguous(), e0.contiguous()); X = c - e
                b = torch.stack([0.5 * (X[..., i] * dc[..., j] - X[..., j] * dc[..., i]) for i, j in prs], -1)
                A0 = None if sgs is None else sgs[:, 6 + 6 * k:9 + 6 * k].contiguous()
                A = _sigscan(la, b.contiguous(), A0); feats.append(torch.asinh(A * tau ** 0.5)); ns += [e[:, -1], A[:, -1]]
            self.last_sg = torch.cat(ns, 1).detach(); sxf = sxf + [torch.cat(feats, -1).to(x.dtype)]
        if self.rank:     # r_t = mean_k sign(x_t - x_{t-k}): scale-free position of each value in its own recent history; state = last 256 raw rows
            xf = x0.float(); B_, T_ = xf.shape[:2]; H = self.rkoffs[-1][-1]
            xa = torch.cat([xf[:, :1].expand(B_, H, NF) if rks is None else rks.float(), xf], 1)
            for offs in self.rkoffs:
                sxf = sxf + [(sum(torch.sign(xf - xa[:, H - k:H - k + T_]) for k in offs) / len(offs)).to(x.dtype)]
            self.last_rk = xa[:, -H:].detach()
        if self.path:     # EMA_tau of decoded mid changes (x tau = windowed move in ticks), asinh-squashed; state = last 2 raw rows + EMA states
            xf = x0.float(); B_, T_ = xf.shape[:2]; NS = 8 * len(self.ptaus)
            xa = torch.cat([xf[:, :1].expand(B_, 2, NF) if pts is None else pts[:, :2 * NF].reshape(B_, 2, NF), xf], 1)       # rows t-2, t-1, then the chunk
            d0r = xa[:, 2:, :22] - xa[:, 1:-1, :22]; ev0 = (xa[:, 2:, 110] < -5).float()
            b1 = xa[..., 52:74]; ch1 = ((b1[:, 1:] - b1[:, :-1]).abs().amax(-1) > 1e-3).float()          # ch1[:, j] = block change at xa row j+1
            ev1 = ch1[:, :-1] * ch1[:, 1:]                                                                  # transient state at row t-1 (known at t)
            d1r = b1[:, 1:-1] - b1[:, :-2]
            inc = torch.cat([(d0r @ self.pw + self.pb) * ev0[..., None], (d1r @ self.pw + self.pb) * ev1[..., None]], -1)       # (B,T,8)
            if pts is None: inc[:, :2] = 0
            feats = []; ns = []
            for k, tau in enumerate(self.ptaus):
                a_ = 1.0 / tau; la = torch.full((B_, T_, 8), float(np.log1p(-a_)), device=x.device)
                e0 = torch.zeros_like(inc[:, 0]) if pts is None else pts[:, 2 * NF + 8 * k:2 * NF + 8 * k + 8]
                e = _sigscan(la, (a_ * inc).contiguous(), e0.contiguous()); feats.append(torch.asinh(e * tau / 4)); ns.append(e[:, -1])
            self.last_pt = torch.cat([xa[:, -2:].reshape(B_, 2 * NF)] + ns, 1).detach(); sxf = sxf + [torch.cat(feats, -1).to(x.dtype)]
        if self.xpath:
            with torch.autocast('cuda', enabled=False):      # the decoder must run in fp32 (lattice points are ~.03 apart in z)
                xf = x0.float(); B_, T_ = xf.shape[:2]; K_ = self.xK
                xpv_ = torch.cat([p_raw.float(), xf[:, :-1]], 1)
                h_ = torch.cat([xf[..., :22], xpv_[..., :22]], -1)
                def _xd(h_):
                    for j in range(3): h_ = torch.nn.functional.gelu(torch.nn.functional.linear(h_, getattr(self, f'xw{j}'), getattr(self, f'xb{j}')))
                    return torch.nn.functional.linear(h_, self.xw3, self.xb3).view(-1, 2, 2 * K_ + 1).argmax(-1)
                h_ = h_.reshape(B_ * T_, 44)      # big eval batches (64 x 5000 rows) go through the decoder in slices (3 concurrent evals ran out of GPU memory)
                dq = _xd(h_) if B_ * T_ <= 65536 else torch.cat([_xd(h_[i_:i_ + 65536]) for i_ in range(0, B_ * T_, 65536)])
                if self.xpath == 2:
                    dq = (dq.view(B_, T_, 2) - K_).float() * (xf[..., :22] != xpv_[..., :22]).any(-1, keepdim=True).float()
                    h1_ = torch.cat([xf[..., 52:74], xpv_[..., 52:74]], -1).reshape(B_ * T_, 44)
                    d1 = _xd(h1_) if B_ * T_ <= 65536 else torch.cat([_xd(h1_[i_:i_ + 65536]) for i_ in range(0, B_ * T_, 65536)])
                    dq = torch.cat([dq, (d1.view(B_, T_, 2) - K_).float() * (xf[..., 52:74] != xpv_[..., 52:74]).any(-1, keepdim=True).float()], -1)      # (B,T,4): i0 dask, dbid, i1 dask, dbid
                else: dq = (dq.view(B_, T_, 2) - K_).float() * (xf[..., 110:111] < -5).float()
                if xps is None: dq = torch.cat([torch.zeros_like(dq[:, :1]), dq[:, 1:]], 1)      # first row of a sequence: no previous row
                inc = torch.cat([dq, dq.abs()], -1); feats = [(inc * 0.5).clamp(-4, 4)]; ns = []; NC_ = self.xnc                                     # (B,T,4|8): moves and |moves|
                for k, tau in enumerate(self.xtaus):
                    a_ = 1.0 / tau; la = torch.full((B_, T_, NC_), float(np.log1p(-a_)), device=x.device)
                    e0 = torch.zeros_like(inc[:, 0]) if xps is None else xps[:, NC_ * k:NC_ * k + NC_].float()
                    e = _sigscan(la, (a_ * inc).contiguous(), e0.contiguous()); feats.append(torch.asinh(e * tau / 2)); ns.append(e[:, -1])
                self.last_xp = torch.cat(ns, 1).detach(); self.last_dq = dq; xpf = torch.cat(feats, -1)
            sxf = sxf + [xpf.to(x.dtype)]
        if ZLEV:      # screen: zero only the LEVEL copy of these columns in the output (diffs, unmix and other derived inputs keep them)
            x = x.clone(); x[..., ZLEV] = 0
        if not self.taus:
            return torch.cat([x if xt is None else xt, d] + fl + qe + sxf, -1) if self.use_diff else (x if xt is None else xt)
        ad = d.abs(); fs = [x, d]; ns = []
        for i, tau in enumerate(self.taus):
            s0x = x[:, 0] if slow is None else slow[:, 2 * i]; s0a = torch.zeros_like(x[:, 0]) if slow is None else slow[:, 2 * i + 1]
            ex = ema(x, s0x, 1.0 / tau); ea = ema(ad, s0a, 1.0 / tau)
            fs += [x - ex, ea]; ns += [ex[:, -1], ea[:, -1]]
        self.last_slow = torch.stack(ns, 1)
        return torch.cat(fs, -1)


class PLE(nn.Module):
    """Per-feature piecewise-linear expansion (hinge basis) -> linear embedding e; output [e, gain*(e - e_prev)].
    Lets the net undo the per-column quantile transform before mixing / differencing."""
    def __init__(self, E=64, J=16, lo=-2.4, hi=2.4):
        super().__init__()
        self.register_buffer('knots', torch.linspace(lo, hi, J))
        self.lin = nn.Linear(NF * (J + 2), E)
        self.gain = nn.Parameter(torch.full((E,), 3.0))
        self.out = 2 * E; self.E = E

    def embed(self, x):
        x = x.clamp(-5.2, 5.2)
        xc = x.clamp(min=-2.6)
        phi = torch.cat([xc[..., None], (x < -4).to(x.dtype)[..., None], torch.relu(xc[..., None] - self.knots)], -1)
        return self.lin(phi.flatten(-2))

    def forward(self, x, prev=None):
        e = self.embed(x)
        p = e[:, :1] if prev is None else prev[:, None].to(e.dtype)
        d = (e - torch.cat([p, e[:, :-1]], 1)) * self.gain
        return torch.cat([e, d], -1), e[:, -1]


class TCN(nn.Module):
    """Causal dilated residual conv stack. forward(f, hist) with hist = last RF input rows of the previous chunk.
    spec e.g. 'tcn', 'tcn-k2', 'tcn-k2-relu-nomix' (cheap streaming form: h += relu(W [h_t, h_{t-d}]))."""
    def __init__(self, inp, ch=128, levels=9, spec='tcn'):
        super().__init__()
        o = spec.split('-'); k = self.k = 2 if 'k2' in o else 3
        self.act = torch.relu if 'relu' in o else torch.nn.functional.gelu
        self.inp = nn.Linear(inp, ch)
        self.convs = nn.ModuleList([nn.Conv1d(ch, ch, k, dilation=2 ** i) for i in range(levels)])
        self.mix = None if 'nomix' in o else nn.ModuleList([nn.Conv1d(ch, ch, 1) for _ in range(levels)])
        self.rf = 1 + (k - 1) * (2 ** levels - 1); self.hidden_size = ch

    def forward(self, f, hist=None):
        B, T, _ = f.shape
        if hist is None: hist = f[:, :1].expand(B, self.rf, f.shape[-1])
        z = torch.cat([hist, f], 1); new_hist = z[:, -self.rf:]
        h = self.inp(z).transpose(1, 2)
        for i, cv in enumerate(self.convs):
            pad = (self.k - 1) * 2 ** i
            u = self.act(cv(torch.nn.functional.pad(h, (pad, 0))))
            h = h + (u if self.mix is None else self.mix[i](u))
        return h.transpose(1, 2)[:, -T:], new_hist



class LRULayer(nn.Module):
    """Linear Recurrent Unit (Orvieto et al. 2023): diagonal complex recurrence h_t = lam*h_{t-1} + gamma*B u_t, y = Re(C h_t) + D*u_t.
    Training uses an FFT convolution over the chunk plus the carried-in state; streaming inference is one complex multiply-add per state."""
    def __init__(self, d, N, rmin=0.9, rmax=0.999, pmax=0.1):
        super().__init__()
        u1, u2 = torch.rand(N), torch.rand(N)
        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.log(u1 * (rmax ** 2 - rmin ** 2) + rmin ** 2)))
        self.theta_log = nn.Parameter(torch.log(u2 * 3.14159 * pmax + 1e-4))      # pmax: max phase / pi
        self.B_re = nn.Parameter(torch.randn(N, d) / (2 * d) ** 0.5); self.B_im = nn.Parameter(torch.randn(N, d) / (2 * d) ** 0.5)
        self.C_re = nn.Parameter(torch.randn(d, N) / N ** 0.5); self.C_im = nn.Parameter(torch.randn(d, N) / N ** 0.5)
        self.D = nn.Parameter(torch.randn(d) * 0.1)
    def lam(self):
        mod = torch.exp(-torch.exp(self.nu_log)); ang = torch.exp(self.theta_log); return torch.polar(mod, ang)
    def forward(self, u, h0=None):
        B_, T, d = u.shape; lam = self.lam(); gam = torch.sqrt(1 - lam.abs() ** 2).to(torch.complex64)
        Bc = torch.complex(self.B_re, self.B_im) * gam[:, None]; bu = torch.einsum('btd,nd->btn', u.float().to(torch.complex64), Bc)
        n = torch.arange(T, device=u.device, dtype=torch.float32)
        K = torch.exp(torch.log(lam)[None, :] * n[:, None])                     # (T, N) lam^n
        L2 = 1 << int(2 * T - 1).bit_length()
        h = torch.fft.ifft(torch.fft.fft(bu, n=L2, dim=1) * torch.fft.fft(K, n=L2, dim=0)[None], dim=1)[:, :T]
        if h0 is not None: h = h + (K * lam[None])[None] * h0[:, None, :]             # contribution of the carried state: lam^(t+1) h0
        C = torch.complex(self.C_re, self.C_im)
        y = torch.einsum('btn,dn->btd', h, C).real + self.D * u.float()
        return y.to(u.dtype), h[:, -1]

class LRUNet(nn.Module):
    """Stack: input proj -> [LayerNorm -> LRU -> GELU MLP (GLU)] x layers with residuals. spec 'lru-N256' (N = complex state size)."""
    def __init__(self, inp, d=256, layers=3, spec='lru'):
        super().__init__()
        o = {s[0]: int(s[1:]) for s in spec.split('-')[1:]}; N = o.get('N', d)
        self.inp = nn.Linear(inp, d); self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        kw = dict(rmin=o.get('a', 900) / 1000, rmax=o.get('b', 9990) / 10000, pmax=o.get('p', 10) / 100)      # spec -a<rmin*1000> -b<rmax*1e4> -p<phase%>: eigenvalue init ranges (Orvieto et al. 2023)
        self.lrus = nn.ModuleList([LRULayer(d, N, **kw) for _ in range(layers)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        self.hidden_size = d
    def forward(self, f, hist=None):
        x = self.inp(f); hs = []
        for i, (nm, lr, ml) in enumerate(zip(self.norms, self.lrus, self.mlps)):
            y, hT = lr(nm(x), None if hist is None else hist[i]); x = x + ml(torch.nn.functional.gelu(y)); hs.append(hT.detach())
        return x, tuple(hs)




class GLALayer(nn.Module):
    """Gated linear attention with a per-head scalar data-dependent forget gate (mLSTM / Mamba-2 SSD style): matrix state per head
    S_t = f_t S_{t-1} + k_t v_t^T, o_t = S_t^T q_t, then per-head RMS norm and a SiLU output gate. Chunkwise-parallel form (chunk C)."""
    def __init__(self, d, H=4, dk=32, C=50, blo=3.0, bhi=7.0):
        super().__init__()
        self.H, self.dk, self.dv, self.C = H, dk, d // H, C
        self.q = nn.Linear(d, H * dk, bias=False); self.k = nn.Linear(d, H * dk, bias=False); self.v = nn.Linear(d, d, bias=False)
        self.f = nn.Linear(d, H); nn.init.zeros_(self.f.weight)
        with torch.no_grad(): self.f.bias.copy_(torch.linspace(blo, bhi, H))       # forget gates sigmoid(3..7) = .95 .. .999 at init
        self.g = nn.Linear(d, d); self.o = nn.Linear(d, d, bias=False); self.nw = nn.Parameter(torch.ones(d))
    def forward(self, u, S0=None):
        B_, T, d = u.shape; H, dk, dv, C = self.H, self.dk, self.dv, self.C
        q = self.q(u).float().view(B_, T, H, dk) * dk ** -0.5; k = self.k(u).float().view(B_, T, H, dk); v = self.v(u).float().view(B_, T, H, dv)
        lf = torch.nn.functional.logsigmoid(self.f(u).float())                       # (B,T,H) log forget
        S = torch.zeros(B_, H, dk, dv, device=u.device) if S0 is None else S0.float()
        msk = torch.ones(C, C, device=u.device, dtype=torch.bool).tril()
        outs = []
        for a in range(0, T, C):
            qc, kc, vc, lc = q[:, a:a + C], k[:, a:a + C], v[:, a:a + C], lf[:, a:a + C]; L = qc.shape[1]
            G = torch.cumsum(lc, 1)                                                    # (B,L,H)
            D = (G[:, :, None] - G[:, None]).permute(0, 3, 1, 2)                       # (B,H,L,L) G_t - G_s
            W = torch.exp(D.masked_fill(~msk[:L, :L], -float('inf')))
            A = torch.einsum('bthk,bshk->bhts', qc, kc) * W
            o = torch.einsum('bhts,bshv->bthv', A, vc) + torch.einsum('bthk,bhkv->bthv', qc * torch.exp(G)[..., None], S)
            GL = G[:, -1]                                                              # (B,H)
            S = S * torch.exp(GL)[..., None, None] + torch.einsum('bshk,bshv->bhkv', kc * torch.exp(GL[:, None] - G)[..., None], vc)
            outs.append(o)
        o = torch.cat(outs, 1)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5)
        o = o.reshape(B_, T, d) * self.nw
        y = self.o((o * torch.nn.functional.silu(self.g(u).float())).to(u.dtype))
        return y, S

class GLANet(nn.Module):
    """Stack: input proj -> [LayerNorm -> GLA -> res -> LayerNorm -> GLU MLP -> res] x layers. spec 'gla-H4-k32-c50'."""
    def __init__(self, inp, d=192, layers=2, spec='gla'):
        super().__init__()
        o = {s[0]: int(s[1:]) for s in spec.split('-')[1:]}
        self.inp = nn.Linear(inp, d); self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)]); self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cells = nn.ModuleList([GLALayer(d, o.get('H', 4), o.get('k', 32), o.get('c', 50)) for _ in range(layers)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        self.hidden_size = d
    def forward(self, f, hist=None):
        x = self.inp(f); hs = []
        for i in range(len(self.cells)):
            y, S = self.cells[i](self.n1[i](x), None if hist is None else hist[i]); x = x + y; x = x + self.mlps[i](self.n2[i](x)); hs.append(S.detach())
        return x, tuple(hs)


class HybNet(nn.Module):
    """HYBRID stack (Mamba App. E.4: LTI layers near the raw signal, input-selective layers deeper): input proj -> l LRU blocks
    [LayerNorm -> LRU -> GELU MLP (GLU)] -> (layers - l) minGRU blocks [LayerNorm -> minGRU -> res -> LayerNorm -> GLU MLP -> res].
    spec 'hyb-N128-H192-l1' (N complex LRU states, H minGRU width, l LRU layers first; -o1: minGRU blocks first, LRU last)."""
    def __init__(self, inp, d=256, layers=3, spec='hyb'):
        super().__init__()
        o = {s[0]: int(s[1:]) for s in spec.split('-')[1:]}; N = o.get('N', 128); H = o.get('H', d); nl = o.get('l', 1); self.rev = o.get('o', 0)
        self.inp = nn.Linear(inp, d); self.kinds = (['g'] * (layers - nl) + ['l'] * nl) if self.rev else (['l'] * nl + ['g'] * (layers - nl))
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)]); self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cells = nn.ModuleList([LRULayer(d, N) if k == 'l' else MinGRULayer(d, H) for k in self.kinds])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        self.hidden_size = d
    def forward(self, f, hist=None):
        x = self.inp(f); hs = []
        for i, k in enumerate(self.kinds):
            hp = None if hist is None else hist[i]
            if k == 'l':
                y, hT = self.cells[i](self.n1[i](x), hp); x = x + self.mlps[i](torch.nn.functional.gelu(y))
            else:
                y, hT = self.cells[i](self.n1[i](x), hp); x = x + y; x = x + self.mlps[i](self.n2[i](x))
            hs.append(hT.detach())
        return x, tuple(hs)

def _g(x): return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))
FASTSCAN = [os.environ.get('CX_FASTSCAN', '0') == '1']   # train.py --fast 1 or env CX_FASTSCAN=1 (teacher.py, eval scripts): minGRU recurrence through the fused Triton kernel (linscan.py) instead of the log-space scan

def _log_g(x): return torch.where(x >= 0, torch.log(torch.relu(x) + 0.5), -torch.nn.functional.softplus(-x))

def _sigscan(log_a, b, h0=None):
    """Feature-only linear recurrence (no gradient needed): fused Triton kernel when FASTSCAN (a Python block loop unrolled by torch.compile
    on 5000-row eval chunks takes minutes of CPU), else _signed_scan."""
    if FASTSCAN[0] and b.is_cuda:
        import linscan
        return linscan.linrec(torch.exp(log_a).float(), b.float(), torch.zeros_like(b[:, 0]).float() if h0 is None else h0.float())
    return _signed_scan(log_a, b, h0)

def _signed_scan(log_a, b, h0=None, K=16, G=16):
    """h_t = exp(log_a_t) h_{t-1} + b_t for signed b: exact block scan (within-block decay matrix computed G blocks at a time to bound
    memory, then a sequential carry across blocks)."""
    B, T, H = b.shape; P = (-T) % K
    if P: log_a = torch.cat([log_a, torch.zeros_like(log_a[:, :P])], 1); b = torch.cat([b, torch.zeros_like(b[:, :P])], 1)
    nb = (T + P) // K; la = log_a.view(B, nb, K, H); bb = b.view(B, nb, K, H)
    A = torch.cumsum(la, 2); dec = torch.exp(A)                                        # (B,nb,K,H) decay from block start
    msk = torch.ones(K, K, device=b.device, dtype=torch.bool).tril()[None, None, :, :, None]
    hl = []
    for g in range(0, nb, G):
        Ag = A[:, g:g + G]; W = torch.exp((Ag[:, :, :, None] - Ag[:, :, None]).masked_fill(~msk, -float('inf')))
        hl.append(torch.einsum('bntsh,bnsh->bnth', W, bb[:, g:g + G]))
    hl = torch.cat(hl, 1)
    out = []; c = torch.zeros(B, H, device=b.device, dtype=b.dtype) if h0 is None else h0
    for n in range(nb):
        hn = hl[:, n] + dec[:, n] * c[:, None]; out.append(hn); c = hn[:, -1]
    return torch.cat(out, 1)[:, :T]

class MinGRULayer(nn.Module):
    """minGRU (Feng et al. 2024): z = sigmoid(Wz u), h~ = g(Wh u), h_t = (1-z) h_{t-1} + z h~ ; log-space parallel scan (Heinsen) with carried state."""
    def __init__(self, d, H, act=0, wcd=0, evu=0):
        super().__init__(); self.lin = nn.Linear(d, 2 * H); self.out = nn.Linear(H, d); self.H = H; self.act = act      # act: 0 g (positive), 1 identity, 2 tanh, 3 softplus, 4 exp
        self.evu = evu              # evu: the last evu units are EVENT-CLOCKED (update only on i0 quote-change rows, a6 sentinel): gate forced shut elsewhere
        self.wcd = wcd              # wcd: extra wall-clock decay exp(-softplus(delta_u) * dt_t) of the state (neural-Hawkes / GRU-D style), dt from a0
        if wcd == 1: self.delta = nn.Parameter(torch.full((H,), -4.0))
    def forward(self, u, h0=None, dt=None, ev=None):
        k, hx = self.lin(u.float()).chunk(2, -1)
        if self.evu and ev is not None:
            ke = torch.where(ev[..., None], k[..., self.H - self.evu:], torch.full_like(k[..., self.H - self.evu:], -30.0))
            k = torch.cat([k[..., :self.H - self.evu], ke], -1)
        if FASTSCAN[0] and self.act == 0 and not (self.wcd and dt is not None):       # fused Triton linear recurrence (linscan.py), same function as the log-space scan
            import linscan
            h = linscan.minrec(k, hx, h0); return self.out(h).to(u.dtype), h[:, -1]
        log_z = -torch.nn.functional.softplus(-k); log_a = -torch.nn.functional.softplus(k)        # log z, log(1-z)
        if self.wcd == 2 and dt is not None: log_a = log_a * dt[..., None].float().clamp(0.1, 10.0)      # TIDES-style (spec flag w2): decay (1-z_t)^dt, input-dependent rate x elapsed time
        elif self.wcd and dt is not None: log_a = log_a - torch.nn.functional.softplus(self.delta)[None, None, :] * dt[..., None].float()
        if self.act in (3, 4):                                                                  # other positive candidates: 3 softplus, 4 exp
            log_b = log_z + (torch.log(torch.nn.functional.softplus(hx) + 1e-6) if self.act == 3 else hx.clamp(-20, 8))
            if h0 is not None:
                log_a = torch.cat([torch.zeros_like(log_a[:, :1]), log_a], 1); log_b = torch.cat([torch.log(h0.clamp_min(1e-12))[:, None], log_b], 1)
            a_star = torch.cumsum(log_a, 1); h = torch.exp(a_star + torch.logcumsumexp(log_b - a_star, 1))
            if h0 is not None: h = h[:, 1:]
            return self.out(h).to(u.dtype), h[:, -1]
        if self.act:
            h = _signed_scan(log_a, torch.exp(log_z) * (hx if self.act == 1 else torch.tanh(hx)), h0)
            return self.out(h).to(u.dtype), h[:, -1]
        log_b = log_z + _log_g(hx)
        if h0 is not None:                                                                        # prepend the carried state as an extra step
            log_a = torch.cat([torch.zeros_like(log_a[:, :1]), log_a], 1); log_b = torch.cat([torch.log(h0.clamp_min(1e-12))[:, None], log_b], 1)
        a_star = torch.cumsum(log_a, 1); h = torch.exp(a_star + torch.logcumsumexp(log_b - a_star, 1))
        if h0 is not None: h = h[:, 1:]
        return self.out(h).to(u.dtype), h[:, -1]

class S6Layer(nn.Module):
    """Selective SSM cell (Mamba S6, Gu & Dao 2023) on the fused Triton linear scan: per channel h (H) and state n (N),
    h_t[h,n] = exp(D_t[h] A[h,n]) h_{t-1}[h,n] + D_t[h] B_t[n] x_t[h],  y_t[h] = sum_n C_t[n] h_t[h,n] + Dskip[h] x_t[h], out = W (y * silu(z)).
    Input-dependent step D (selectivity, like minGRU's gate) with a large diagonal state (long memory, like LRU). spec flag 'sN' in 'mingru-H192-s16'."""
    def __init__(self, d, H, N=16):
        super().__init__(); self.H = H; self.N = N
        self.xz = nn.Linear(d, 2 * H); self.dt = nn.Linear(d, H); self.bc = nn.Linear(d, 2 * N); self.out = nn.Linear(H, d)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(H, 1))       # S4D-real init A = -(1..N)
        self.Dskip = nn.Parameter(torch.ones(H))
        with torch.no_grad():      # step init log-uniform in [1e-4, 1e-1] -> memories from ~10 to ~10^4 rows
            dt0 = torch.exp(torch.empty(H).uniform_(np.log(1e-4), np.log(1e-1))); self.dt.bias.copy_(dt0 + torch.log(-torch.expm1(-dt0)))
    def forward(self, u, h0=None):
        ck = int(min(1000, max(100, 1.0e8 // (u.shape[0] * self.H * self.N))))      # rows per sub-chunk: keeps each (B,T,H*N) fp32 scan tensor <= ~400 MB
        if u.shape[1] > ck:      # long inputs / big evaluation batches: sub-chunks with carried state
            ys = []
            for t in range(0, u.shape[1], ck): y_, h0 = self.forward(u[:, t:t + ck], h0); ys.append(y_)
            return torch.cat(ys, 1), h0
        import linscan
        B_, T_ = u.shape[:2]; x, z = self.xz(u.float()).chunk(2, -1); dlt = torch.nn.functional.softplus(self.dt(u.float()))       # (B,T,H)
        Bm, Cm = self.bc(u.float()).chunk(2, -1)                                                                                    # (B,T,N)
        a = torch.exp(dlt[..., None] * -torch.exp(self.A_log)[None, None])                                                       # (B,T,H,N)
        b = (dlt * x)[..., None] * Bm[:, :, None, :]
        if h0 is None: h0 = torch.zeros(B_, self.H * self.N, device=u.device, dtype=torch.float32)
        h = linscan.linrec(a.reshape(B_, T_, -1), b.reshape(B_, T_, -1), h0.float())                                              # (B,T,H*N)
        y = (h.view(B_, T_, self.H, self.N) * Cm[:, :, None, :]).sum(-1) + self.Dskip * x
        return self.out(y * torch.nn.functional.silu(z)).to(u.dtype), h[:, -1]

class GRUBlockLayer(nn.Module):
    """Standard (cuDNN) GRU cell used inside the minGRU block wrapper, for ablations: spec 'mingru-H192-g1'."""
    def __init__(self, d, H, r=1, i=0, n=1):
        super().__init__(); self.gru = nn.GRU(d, H, 1, batch_first=True); self.out = nn.Linear(H, d); self.H = H
        # component knock-outs (weights forced to fixed values, gradients masked): r=0 no reset gate (r==1), i=1 gates see only the
        # input (no hidden->gate weights), n=0 candidate sees no hidden state
        g = self.gru; mih, mhh, mbi, mbh = (torch.ones_like(p) for p in (g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0))
        with torch.no_grad():
            if not r:
                g.weight_ih_l0[:H] = 0; g.weight_hh_l0[:H] = 0; g.bias_ih_l0[:H] = 20.0; g.bias_hh_l0[:H] = 0; mih[:H] = 0; mhh[:H] = 0; mbi[:H] = 0; mbh[:H] = 0
            if i: g.weight_hh_l0[:2 * H] = 0; mhh[:2 * H] = 0; g.bias_hh_l0[:2 * H] = 0; mbh[:2 * H] = 0
            if not n: g.weight_hh_l0[2 * H:] = 0; mhh[2 * H:] = 0; g.bias_hh_l0[2 * H:] = 0; mbh[2 * H:] = 0
        if (not r) or i or (not n):
            for p, mk in ((g.weight_ih_l0, mih), (g.weight_hh_l0, mhh), (g.bias_ih_l0, mbi), (g.bias_hh_l0, mbh)): p.register_hook(lambda gr, mk=mk: gr * mk.to(gr.device))
    def forward(self, u, h0=None):
        y, hn = self.gru(u.float(), None if h0 is None else h0[None].contiguous())
        return self.out(y).to(u.dtype), hn[0]

class NormGRULayer(nn.Module):
    """Decoupled, normalised gates (sLSTM-style): f = sigmoid(Wf u) forget, i = exp(Wi u) importance, g positive candidate;
    N_t = f N_{t-1} + i g,  D_t = f D_{t-1} + i,  h_t = N_t / D_t  (importance-weighted running average instead of a leaky sum).
    'Ignore this row' (i~0) and 'forget' (f) are independent, unlike minGRU where a = 1-z couples them. State = [N_T, D_T] (2H)."""
    def __init__(self, d, H, cnt=0):
        super().__init__(); self.lin = nn.Linear(d, 3 * H); self.H = H; self.cnt = cnt
        # cnt=1 (spec d2): readout [N/D, log1p(D)] (average AND count) and a learned per-unit decay floor f = lam + (1-lam) sigmoid(kf) (RG-LRU-style: cannot fully reset)
        self.out = nn.Linear(2 * H if cnt else H, d)
        if cnt: self.lam = nn.Parameter(torch.full((H,), -3.0))
    def forward(self, u, h0=None):
        kf, ki, hx = self.lin(u.float()).chunk(3, -1)
        log_f = -torch.nn.functional.softplus(-kf); log_i = ki.clamp(-20, 8)
        if self.cnt:
            lam = torch.sigmoid(self.lam)[None, None, :]; log_f = torch.log(lam + (1 - lam) * torch.exp(log_f))
        lbN = log_i + _log_g(hx); lbD = log_i
        if h0 is not None:
            N0, D0 = h0.float().chunk(2, -1)
            log_f = torch.cat([torch.zeros_like(log_f[:, :1]), log_f], 1)
            lbN = torch.cat([torch.log(N0.clamp_min(1e-12))[:, None], lbN], 1); lbD = torch.cat([torch.log(D0.clamp_min(1e-12))[:, None], lbD], 1)
        a_star = torch.cumsum(log_f, 1)
        logN = a_star + torch.logcumsumexp(lbN - a_star, 1); logD = a_star + torch.logcumsumexp(lbD - a_star, 1)
        if h0 is not None: logN, logD = logN[:, 1:], logD[:, 1:]
        h = torch.exp(logN - logD)
        if self.cnt: h = torch.cat([h, torch.log1p(torch.exp(logD))], -1)
        return self.out(h).to(u.dtype), torch.cat([torch.exp(logN[:, -1]), torch.exp(logD[:, -1])], -1)

class SiamRNN(nn.Module):
    """Siamese first stage: the SAME minGRU block (input Linear + 1 layer, width ds) runs on the i0 group and on the i1 group
    ([x52, d52, unmix88] each; separate states, shared weights, via batch stacking), then [o_i0, o_i1, extras16] -> main minGRU stack."""
    def __init__(self, ds, d, layers, spec):
        super().__init__()
        self.s = MinGRUNet(192, ds, 1, spec.replace(f"-H{d}", f"-H{ds}") if f"-H{d}" in spec else spec)
        self.m = MinGRUNet(2 * ds + 16, d, layers, spec); self.hidden_size = d
        self.register_buffer('i0idx', torch.tensor(list(range(0, 52)) + list(range(112, 164)) + list(range(224, 312))))
        self.register_buffer('i1idx', torch.tensor(list(range(52, 104)) + list(range(164, 216)) + list(range(312, 400))))
        self.register_buffer('exidx', torch.tensor(list(range(104, 112)) + list(range(216, 224))))
    def forward(self, f, hist=None):
        B, T = f.shape[:2]; hs, hm = hist if hist is not None else (None, None)
        g = torch.cat([f[..., self.i0idx], f[..., self.i1idx]], 0)                     # (2B,T,192): i0 rows then i1 rows
        o, hs = self.s(g, hs); o = torch.cat([o[:B], o[B:], f[..., self.exidx].to(o.dtype)], -1)
        x, hm = self.m(o, hm)
        return x, (hs, hm)

class MinGRUNet(nn.Module):
    """Stack: input proj -> [LayerNorm -> minGRU -> residual -> LayerNorm -> GLU MLP -> residual] x layers. spec 'mingru-H256'."""
    def __init__(self, inp, d=256, layers=3, spec='mingru'):
        super().__init__()
        o = {s[0]: int(s[1:]) for s in spec.split('-')[1:]}; H = o.get('H', d)
        self.inp = nn.Linear(inp, d); self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)]); self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        Cell = GRUBlockLayer if o.get('g', 0) else (NormGRULayer if o.get('d', 0) else MinGRULayer); self.use_mlp = o.get('m', 1)     # d1: normalised decoupled-gate cell
        if o.get('s', 0): Cell = S6Layer      # s16: selective SSM cell with state 16 per channel
        kw = dict(r=o.get('r', 1), i=o.get('i', 0), n=o.get('n', 1)) if Cell is GRUBlockLayer else (dict(cnt=1 if o.get('d', 0) >= 2 else 0) if Cell is NormGRULayer else dict(act=o.get('a', 0), wcd=o.get('w', 0), evu=o.get('v', 0)))
        if Cell is S6Layer: kw = dict(N=o['s'])
        assert not (Cell is NormGRULayer and o.get('k', 0)), 'd1 cell: no conv cache (state is 2H)'
        self.wcd = o.get('w', 0) if Cell is MinGRULayer else 0
        self.evu = o.get('v', 0) if Cell is MinGRULayer else 0      # v<n>: n event-clocked units per cell (dual clock: rows + i0 quote changes)
        self.cells = nn.ModuleList([Cell(d, H, **kw) for _ in range(layers)])
        if o.get('c', 0) and Cell is MinGRULayer:       # chrono-style init: update gate sigmoid(k) ~ 1/T, T log-uniform on (1, c) -> memories spread over 1..c rows
            with torch.no_grad():
                for c in self.cells: c.lin.bias[:H] = -torch.log(torch.exp(torch.empty(H).uniform_(0, float(np.log(o['c'])))) - 1 + 1e-3)
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        self.K = o.get('k', 0); self.H = H; self.d = d
        self.E = o.get('e', 0)      # e4: BatchEnsemble (Wen 2020) - E members share every weight, member-specific rank-1 input/output scales around the
        if self.E > 1:              # input projection, each cell and each MLP; training: batch row b -> member b % E; eval: all E members, predictions averaged in Net
            rs = lambda n: nn.Parameter(1.0 + 0.5 * torch.randn(self.E, n))
            self.be_ri = rs(inp); self.be_si = rs(d)
            self.be_rc = nn.ParameterList([rs(d) for _ in range(layers)]); self.be_sc = nn.ParameterList([rs(d) for _ in range(layers)])
            self.be_rm = nn.ParameterList([rs(d) for _ in range(layers)]); self.be_sm = nn.ParameterList([rs(d) for _ in range(layers)])
        self.learn_h0 = o.get('h', 0)
        if self.learn_h0: self.h0 = nn.Parameter(torch.full((layers, H), 0.5))      # learned initial recurrent state (cold start), flag 'h1' in the spec
        if self.K:       # causal depthwise conv (kernel K) on the normalised input before each cell (Feng et al. 2024 block: Conv -> minRNN -> MLP); identity init
            w = torch.zeros(layers, d, self.K); w[..., -1] = 1.0
            self.cw = nn.Parameter(w); self.cb = nn.Parameter(torch.zeros(layers, d))
        self.hidden_size = d
    def _conv(self, i, u, cache):
        # u (B,T,d); cache (B,K-1,d) previous normalised inputs (zeros at sequence start)
        K = self.K; full = torch.cat([cache.to(u.dtype), u], 1); out = self.cb[i].to(u.dtype)
        for j in range(K): out = out + full[:, j:j + u.shape[1]] * self.cw[i, :, j].to(u.dtype)
        return out, full[:, -(K - 1):]
    def forward(self, f, hist=None, dt=None, ev=None):
        E = self.E
        if E > 1:
            if not self.training: f = f.repeat(E, 1, 1); mi = torch.arange(f.shape[0], device=f.device) // (f.shape[0] // E)      # eval: member-major copies
            else: mi = torch.arange(f.shape[0], device=f.device) % E
            g = lambda p: p[mi][:, None, :]
            x = self.inp(f * g(self.be_ri).to(f.dtype)) * g(self.be_si).to(f.dtype)
        else:
            x = self.inp(f)
        hs = []
        for i in range(len(self.cells)):
            u = self.n1[i](x); hp = None if hist is None else hist[i]
            if E > 1: u = u * g(self.be_rc[i]).to(u.dtype)
            if hp is None and self.learn_h0 and not self.K: hp = self.h0[i].to(u.dtype)[None].expand(u.shape[0], -1)
            if self.K:
                B = u.shape[0]; sw = self.H * getattr(self.cells[i], 'N', 1)      # recurrent state width (S6: H x N)
                cache = torch.zeros(B, self.K - 1, self.d, device=u.device, dtype=u.dtype) if hp is None else hp[:, sw:].view(B, self.K - 1, self.d)
                hp = None if hp is None else hp[:, :sw]; u, cache = self._conv(i, u, cache)
            y, hT = (self.cells[i](u, hp, dt, ev) if self.evu else self.cells[i](u, hp, dt) if self.wcd else self.cells[i](u, hp))
            x = x + (y * g(self.be_sc[i]).to(y.dtype) if E > 1 else y)
            if self.K: hT = torch.cat([hT, cache.reshape(cache.shape[0], -1).to(hT.dtype)], 1)
            if self.use_mlp:
                if E > 1: x = x + self.mlps[i](self.n2[i](x) * g(self.be_rm[i]).to(x.dtype)) * g(self.be_sm[i]).to(x.dtype)
                else: x = x + self.mlps[i](self.n2[i](x))
            hs.append(hT.detach())
        return x, tuple(hs)


class TFBlock(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d)); self.h = heads

    def forward(self, x, rot):
        B, T, D = x.shape; q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        cos, sin = rot
        def r(t):
            t1, t2 = t[..., ::2], t[..., 1::2]
            return torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], -1).flatten(-2)
        a = torch.nn.functional.scaled_dot_product_attention(r(q), r(k), v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.n2(x))


class TF(nn.Module):
    """Causal transformer over rows with rotary positions. Same streaming interface as TCN: hist = last K input rows.
    Rows are processed in sub-chunks of `sub`, each seeing the K rows before it. spec 'tf-k512-s512-h8'."""
    def __init__(self, inp, d=256, layers=6, spec='tf'):
        super().__init__()
        o = {s[0]: int(s[1:]) for s in spec.split('-')[1:]}
        self.K = o.get('k', 512); self.sub = o.get('s', 512); heads = o.get('h', 8)
        self.inp = nn.Linear(inp, d); self.blocks = nn.ModuleList([TFBlock(d, heads, 4 * d) for _ in range(layers)]); self.nf = nn.LayerNorm(d)
        self.hidden_size = d; self.rf = self.K
        hd = d // heads; self.register_buffer('freq', 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd)), persistent=False)

    def forward(self, f, hist=None):
        B, T, _ = f.shape
        if hist is None: hist = f[:, :1].expand(B, self.K, f.shape[-1])
        z = torch.cat([hist, f], 1); new_hist = z[:, -self.K:]; outs = []
        for s in range(0, T, self.sub):
            w = z[:, s:s + self.K + min(self.sub, T - s)]
            ang = torch.arange(w.shape[1], device=f.device, dtype=torch.float32)[:, None] * self.freq[None]
            rot = (ang.cos()[None, None].to(w.dtype), ang.sin()[None, None].to(w.dtype))
            h = self.inp(w)
            for blk in self.blocks: h = blk(h, rot)
            outs.append(self.nf(h[:, self.K:]))
        return torch.cat(outs, 1), new_hist


class Net(nn.Module):
    def __init__(self, dscale, hid=256, layers=2, use_diff=True, drop=0.0, cell='gru', proj=0, heads=2, ple=0, knots=16, enc='', dist=0, slow='', hind='', hid1=256, feedh=1, headmlp=0, flags=0, unmix=0, fdrop=0.0, taps=0, evt=0, joint=0, center='', zero='', stdz=0, mh=1, plr=0, hawk=0, qimb=0, qage=0, senc=0, reset=0, hskip=0, sside=0, siam=0, hier=0, sx='', dclip=5.0, sxev=0, evd=0, period=0, zdiff=0, rcond=0, tick=0, hz=0, qtd=None):
        super().__init__()
        self.hz = hz                # hz H (11-10): hazard-mixture head = H component distributions (one per 'rows to the next i0 quote change' bucket) + a gate over the buckets; P(y|x) = sum_h P(h|x) P(y|x,h). The bucket is observed in training (train.py --hzt), marginalised at inference
        self.hier = hier            # hier E2 (with sside E1): side encoder -> per-instrument shared encoder Linear(2*E1+16 -> E2)+GELU on [bid, ask, trades16]
        self.siam = siam            # siam ds: siamese first recurrent stage shared by the two instruments (width ds), then layers-1 main layers
        self.sside = sside          # sside E: ONE encoder shared by the 4 (instrument, side) book groups [px11, dpx11, vol11, dvol11, unmix44], per-side learned input scale + bias
        self.hskip = hskip          # hskip: the head also sees the current-row input features (highway/skip path)
        self.reset = reset          # reset: zero the recurrent state every `reset` rows (train AND inference; see predict)
        self.evt = evt; self.joint = joint; self.mh = mh      # mh: number of categorical heads whose distributions are averaged
        self.zdiff = zdiff; self.tick = tick
        self.odrop = 0.0; self.innoise = 0.0          # training-only regularisers, set by train.py (not part of cfg)
        self.mix = None                                # --mixup: (lambda, partner index) set per batch by train.py; latent mixup of the recurrent input, training only
        self.jit = 0.0; self._js = None                # --jit: per-sequence scale jitter of the raw level/diff feature groups (market augmentation), training only
        self.fdrop = fdrop
        self.feat = Feat(dscale, use_diff, slow, flags, unmix, center, zero, stdz, plr, hawk, qimb, qage, sx, dclip, sxev, evd, qtd)
        self.sxd = self.feat.sxd
        self.cfg = dict(hid=hid, layers=layers, use_diff=use_diff, drop=drop, cell=cell, proj=proj, heads=heads, ple=ple, knots=knots, enc=enc, dist=dist, slow=slow, hind=hind, hid1=hid1, feedh=feedh, headmlp=headmlp, flags=flags, unmix=unmix, fdrop=fdrop, taps=taps, evt=evt, joint=joint, center=center, zero=zero, stdz=stdz, mh=mh, plr=plr, hawk=hawk, qimb=qimb, qage=qage, senc=senc, reset=reset, hskip=hskip, sside=sside, siam=siam, hier=hier, sx=sx, dclip=dclip, sxev=sxev, evd=evd, period=period, zdiff=zdiff, rcond=rcond, tick=tick)
        if hz: self.cfg['hz'] = hz
        if self.feat.qtd: self.cfg['qtd'] = self.feat.qtd
        inp = self.feat.out
        self.has_sside = bool(sside)
        if sside:            # groups: i0 bid, i0 ask, i1 bid, i1 ask; rest (trades x/d of both instruments + extras x/d) passes through
            um_ = self.feat.um; qpx = bool(getattr(um_, 'px', False)); qtr = bool(getattr(um_, 'tr', False)); self.qx = (44 if qpx else 0) + (10 if qtr else 0)      # exact price / trade decode extras sit at 400..400+qx (before the slow-context block)
            assert unmix == 1 and use_diff and inp - self.sxd == 400 + self.qx and not senc, 'sside expects the [x112, d112, unmix176 (+ decoded extras)] layout'
            def grp(px, vol, ub): return list(range(px, px + 11)) + list(range(112 + px, 112 + px + 11)) + list(range(vol, vol + 11)) + list(range(112 + vol, 112 + vol + 11)) + list(range(224 + 44 * ub, 224 + 44 * ub + 44)) + (list(range(400 + 11 * ub, 400 + 11 * ub + 11)) if qpx else [])
            G = [grp(0, 22, 0), grp(11, 33, 1), grp(52, 74, 2), grp(63, 85, 3)]
            self.register_buffer('sgrp', torch.tensor(G))                                   # (4, 88)
            rest = [i for i in range(400 + self.qx) if i not in set(sum(G, []))]; self.register_buffer('srest', torch.tensor(rest)); GS = len(G[0])
            self.sside_lin = nn.Linear(GS, sside); self.sside_sc = nn.Parameter(torch.ones(2, GS)); self.sside_b = nn.Parameter(torch.zeros(2, GS))
            inp = 4 * sside + len(rest)
            if hier:
                tb_ = 400 + (44 if qpx else 0)
                self.register_buffer('htr0', torch.tensor(list(range(44, 52)) + list(range(156, 164)) + (list(range(tb_, tb_ + 5)) if qtr else [])))
                self.register_buffer('htr1', torch.tensor(list(range(96, 104)) + list(range(208, 216)) + (list(range(tb_ + 5, tb_ + 10)) if qtr else [])))
                self.register_buffer('hex', torch.tensor(list(range(104, 112)) + list(range(216, 224))))
                self.hier_lin = nn.Linear(2 * sside + 16 + (5 if qtr else 0), hier); inp = 2 * hier + 16
                if self.sxd: self.sx_proj = nn.Linear(self.sxd, 16); inp += 16      # slow context -> 16 dims next to the extras
        self.senc = None
        if senc:             # shared instrument encoder: the same Linear+GELU maps the i0 block and the i1 block ([x52, d52, unmix 88]) -> senc; extras (a0-a7 levels+diffs) pass through
            assert unmix == 1 and use_diff and inp == 400, 'senc expects the [x112, d112, unmix176] layout'
            self.senc = nn.Sequential(nn.Linear(192, senc), nn.GELU())
            self.register_buffer('i0idx', torch.tensor(list(range(0, 52)) + list(range(112, 164)) + list(range(224, 312))))
            self.register_buffer('i1idx', torch.tensor(list(range(52, 104)) + list(range(164, 216)) + list(range(312, 400))))
            self.register_buffer('exidx', torch.tensor(list(range(104, 112)) + list(range(216, 224))))
            inp = 2 * senc + 16
        self.ple = None
        if ple:
            self.ple = PLE(ple, knots); inp = self.ple.out
        self.proj = None
        if proj:
            self.proj = nn.Sequential(nn.Linear(inp, proj)); inp = proj   # linear bottleneck: cheap input layer at inference
        if enc:                                   # per-row ReLU MLP encoder, e.g. '512,256'
            mods = []
            for w in [int(v) for v in enc.split(',')]:
                mods += [nn.Linear(inp, w), nn.ReLU()]; inp = w
            self.proj = nn.Sequential(*mods)
        self.taps = taps
        if taps:             # exact lagged taps (1,2,4,...,256 rows back) of a low-dim projection of the input, appended to the RNN input
            self.tapproj = nn.Linear(inp, taps); self.taplags = [2 ** i for i in range(9)]; inp = inp + taps * len(self.taplags)
        self.lags = [int(v) for v in hind.split(',')] if hind else []
        if self.lags:        # stage 1: hindsight GRU that reconstructs the labels of k rows ago; its outputs feed stage 2
            self.rnn1 = nn.GRU(inp, hid1, 1, batch_first=True); self.head1 = nn.Linear(hid1, 2 * len(self.lags)); self.feedh = feedh
            inp = inp + 2 * len(self.lags) + (hid1 if feedh else 0)
        if siam:
            assert cell.startswith('mingru') and unmix == 1 and use_diff and inp == 400 and not (senc or sside) and layers >= 2
            self.rnn = SiamRNN(siam, hid, layers - 1, cell)
        elif cell.startswith('mingru'):
            self.rnn = MinGRUNet(inp, hid, layers, cell)
        elif cell.startswith('lru'):
            self.rnn = LRUNet(inp, hid, layers, cell)
        elif cell.startswith('hyb'):
            self.rnn = HybNet(inp, hid, layers, cell)
        elif cell.startswith('gla'):
            self.rnn = GLANet(inp, hid, layers, cell)
        elif cell.startswith('tf'):
            self.rnn = TF(inp, hid, layers, cell)
        elif cell.startswith('tcn'):
            self.rnn = TCN(inp, hid, layers, cell)
        else:
            R = nn.GRU if cell == 'gru' else nn.LSTM
            self.rnn = R(inp, hid, layers, batch_first=True, dropout=drop)
        if evt:              # slow GRU that ticks only on i0 quote-change rows (a6 sentinel), i.e. in the label's own event time
            self.rnn_e = nn.GRU(hid, evt, 1, batch_first=True); hid_head = hid + evt
        else: hid_head = hid
        self.dist = dist
        if dist:                                  # distributional head: per-target categorical over target bins
            heads = dist * dist if joint else 2 * dist
            if hz: assert not joint and mh == 1 and not tick and not headmlp; heads = hz * 2 * dist + hz
            self.register_buffer('m1', torch.zeros(2, dist)); self.register_buffer('m0', torch.ones(2, dist))
            if tick:
                self.register_buffer('m1r', torch.zeros(4, 2, dist)); self.register_buffer('m0r', torch.ones(4, 2, dist))
            if tick == 7:
                self.register_buffer('m1rs', torch.zeros(4, 4, 2, dist)); self.register_buffer('m0rs', torch.ones(4, 4, 2, dist))
                self.register_buffer('sw', torch.zeros(4, 23))
            if tick in (8, 9):
                _dq = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False)
                self.register_buffer('z_pq', _dq['q'].double(), persistent=False)
                self.register_buffer('z_wb', (_dq['A0'][1] / _dq['nw']).double(), persistent=False)
                self.register_buffer('z_wa', (_dq['A1'][1] / _dq['nw']).double(), persistent=False)
                self.register_buffer('z_units', torch.tensor([0.125, 0.241, 0.469, 0.657], dtype=torch.float32), persistent=False)
                _zg = [-20.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0] + [float(k) for k in range(1, dist - 9)] + [28.0]
                assert len(_zg) == dist, (len(_zg), dist)
                self.register_buffer('z_grid', torch.tensor(_zg, dtype=torch.float32), persistent=False)
        self.skipdim = (3 * hid + inp if hskip == 2 else (inp if hskip else 0)); hid_head = hid_head + self.skipdim
        self.period = period      # period 1: learned period embedding (train = 0, recent valid = 1) added to the recurrent input and to the head bias; inference uses CX_PERIOD (default 1 = recent)
        if period:
            self.pemb = nn.Parameter(torch.zeros(inp)); self.phead = nn.Parameter(torch.zeros(heads * mh)); self.register_buffer('pflag', torch.ones(1, 1, 1), persistent=False)
        self.rcond = rcond      # rcond 1: tick-class conditioning, regime index reg_r (B,): learned input embedding (recurrent input) + FiLM scale/shift on the head input; zero-init
        if rcond:
            self.rc_in = nn.Parameter(torch.zeros(4, inp)); self.rc_g = nn.Parameter(torch.zeros(4, hid_head)); self.rc_b = nn.Parameter(torch.zeros(4, hid_head))
        self.head = nn.Linear(hid_head, heads * mh) if not headmlp else nn.Sequential(nn.Linear(hid_head, headmlp), nn.ReLU(), nn.Linear(headmlp, heads))

    def calc_spread(self, x, tr_b):
        with torch.autocast('cuda', enabled=False):
            T_ = x.shape[1]; tab = self.z_pq[tr_b][:, None, :].expand(-1, T_, -1)
            def _gk(z):
                pc = torch.special.ndtr(z.double()) * 99.0; j = pc.floor().clamp(0, 98).long(); g0 = torch.gather(tab, 2, j)
                return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)
            b1 = _gk(x[..., :11]) @ self.z_wb; a1 = _gk(x[..., 11:22]) @ self.z_wa
            return (-0.5 * (b1 + a1)).round().clamp(1.0, 12.0).float()

    def forward(self, x, state=None):
        """state = (h, prev_x) or None. returns out (B,T,heads), new state"""
        h, prev = state if state is not None else (None, None)
        es = None; ms_st = None
        if self.hskip == 2 and h is not None: h, ms_st = h
        if self.evt and h is not None: h, es = h
        if self.ple is not None:
            f, last = self.ple(x, prev)
        else:
            f = self.feat(x, prev); last = x[:, -1]
            if self.zdiff: f = torch.cat([f[..., :112], torch.zeros_like(f[..., 112:224]), f[..., 224:]], -1)      # zdiff: the 112 difference columns are zeroed (layout kept) - ablation
            if self.training and self.innoise > 0: f = f + self.innoise * torch.randn_like(f)
            if self.training and self.jit > 0:      # one log-normal scale per sequence and feature group (i0/i1 x prices/volumes/trades, levels and diffs), constant across chunks
                if state is None or self._js is None or self._js.shape[0] != f.shape[0]:
                    g = torch.exp(self.jit * torch.randn(f.shape[0], 12, device=f.device)); js = torch.ones(f.shape[0], f.shape[2], device=f.device)
                    for k, (a, b) in enumerate(((0, 22), (22, 44), (44, 52), (52, 74), (74, 96), (96, 104))):
                        js[:, a:b] = g[:, k:k + 1]; js[:, 112 + a:112 + b] = g[:, 6 + k:7 + k]
                    self._js = js
                f = f * self._js[:, None, :].to(f.dtype)
            if self.training and self.fdrop > 0:      # drop whole input features for a whole sequence chunk (robustness to day/instrument shift)
                f = f * (torch.rand(f.shape[0], 1, f.shape[2], device=f.device) > self.fdrop).to(f.dtype) / (1 - self.fdrop)
            if self.feat.taus: last = (last, self.feat.last_slow)
            if self.feat.ccols: last = (last, self.feat.last_c)
            if self.feat.hawk: last = (last, self.feat.last_hk)
            if self.feat.qimb: last = (last, self.feat.last_qk)
            if self.feat.qage: last = (last, self.feat.last_ag)
            if self.feat.sx: last = (last, self.feat.last_sx)
            if self.feat.evd: last = (last, self.feat.last_ev)
            if self.feat.sig: last = (last, self.feat.last_sg)
            if self.feat.rank: last = (last, self.feat.last_rk)
            if self.feat.path: last = (last, self.feat.last_pt)
            if self.feat.xpath: last = (last, self.feat.last_xp)
        if self.senc is not None:
            f = torch.cat([self.senc(f[..., self.i0idx]), self.senc(f[..., self.i1idx]), f[..., self.exidx]], -1)
        if self.has_sside:
            side = torch.arange(4, device=f.device) % 2      # [0, 1, 0, 1] built on the GPU (a host->GPU copy per call breaks CUDA-graph capture)
            g = f[..., self.sgrp] * self.sside_sc[side].to(f.dtype) + self.sside_b[side].to(f.dtype)          # (B,T,4,88)
            es = torch.nn.functional.gelu(self.sside_lin(g))                                                      # (B,T,4,E1)
            if self.hier:
                u0 = torch.cat([es[..., 0, :], es[..., 1, :], f[..., self.htr0]], -1); u1 = torch.cat([es[..., 2, :], es[..., 3, :], f[..., self.htr1]], -1)
                f = torch.cat([torch.nn.functional.gelu(self.hier_lin(u0)), torch.nn.functional.gelu(self.hier_lin(u1)), f[..., self.hex]] + ([torch.nn.functional.gelu(self.sx_proj(f[..., 400 + self.qx:400 + self.qx + self.sxd]))] if self.sxd else []), -1)
            else:
                f = torch.cat([es.flatten(-2), f[..., self.srest]], -1)
        if self.proj is not None:
            f = self.proj(f)
        if self.training and self.mix is not None: lm_ = self.mix[0].to(f.dtype); f = lm_ * f + (1 - lm_) * f[self.mix[1]]      # latent mixup of whole sequences (same partner on every chunk)
        f_in = f
        if getattr(self, 'save_fin', False): self.last_fin = f_in
        if self.period:
            pf = self.pflag if self.training else PCONST
            f = f + self.pemb.to(f.dtype) * pf
        if self.rcond:
            rr_ = self.reg_r; f = f + self.rc_in[rr_][:, None].to(f.dtype)
        if self.taps:
            hg, th = h if h is not None else (None, None)
            pr = self.tapproj(f); th = pr[:, :1].expand(-1, 256, -1) if th is None else th
            z = torch.cat([th.to(pr.dtype), pr], 1); T_ = f.shape[1]
            f = torch.cat([f] + [z[:, 256 - lg:256 - lg + T_] for lg in self.taplags], -1)
            o, hg = self.rnn(f, hg); h = (hg, z[:, -256:])
        elif self.lags:
            h1, h = h if h is not None else (None, None)
            o1, h1 = self.rnn1(f, h1); hp = self.head1(o1); self.last_hind = hp
            f = torch.cat([f, hp.to(f.dtype)] + ([o1] if self.feedh else []), -1)
            o, h = self.rnn(f, h); h = (h1, h)
        elif getattr(self.rnn, 'evu', 0):
            o, h = self.rnn(f, h, ev=(x[..., 110] < -5))      # event-clocked units tick only on i0 quote changes (a6 sentinel)
        elif getattr(self.rnn, 'wcd', 0):
            o, h = self.rnn(f, h, dt=torch.exp(x[..., 104].float()).clamp(max=20.0))      # wall-clock decay: dt = exp(a0) (a0 ~ log inter-row time)
        else:
            o, h = self.rnn(f, h)
        if self.evt:
            hg = h
            he, laste = es if es is not None else (None, torch.zeros(o.shape[0], self.evt, device=o.device, dtype=o.dtype))
            ev = x[..., 110] < -5; B_, T_ = ev.shape; ne = ev.sum(1); E = int(ne.max().item())
            if E > 0:
                rank = torch.cumsum(ev, 1) - 1                                   # index of the latest event at/before each row (-1: none yet)
                idx = torch.full((B_, E), T_ - 1, device=o.device, dtype=torch.long)
                bi, ti = torch.nonzero(ev, as_tuple=True); idx[bi, rank[bi, ti]] = ti
                oe, _ = self.rnn_e(torch.gather(o, 1, idx[..., None].expand(-1, -1, o.shape[-1])), he)
                oe = oe.to(o.dtype); full = torch.cat([laste[:, None], oe], 1)                  # slot 0 = state before the first event of this chunk
                se = torch.gather(full, 1, (rank + 1)[..., None].expand(-1, -1, self.evt))
                last_i = (ne - 1).clamp_min(0); he_new = oe[torch.arange(B_, device=o.device), last_i]
                has = (ne > 0)[:, None]
                he = torch.where(has, he_new, he[0] if he is not None else torch.zeros_like(he_new))[None]
                laste = torch.where(has, he_new, laste)
            else:
                se = laste[:, None].expand(-1, T_, -1)
            o = torch.cat([o, se], -1); h = (hg, (he, laste))
        if self.training and self.odrop > 0:          # locked dropout: one mask per sequence chunk, shared over time
            o = o * (torch.rand(o.shape[0], 1, o.shape[2], device=o.device) > self.odrop).to(o.dtype) / (1 - self.odrop)
        self.last_o = o
        if self.hskip == 2:
            of = o.float()
            s8, s64, s256 = (of[:, 0].contiguous(), of[:, 0].contiguous(), of[:, 0].contiguous()) if ms_st is None else ms_st
            if FASTSCAN[0] and of.is_cuda:
                import linscan
                n8 = linscan.linrec(torch.full_like(of, 1.0 - 0.125), (0.125 * of).contiguous(), s8)
                n64 = linscan.linrec(torch.full_like(of, 1.0 - 0.015625), (0.015625 * of).contiguous(), s64)
                n256 = linscan.linrec(torch.full_like(of, 1.0 - 0.00390625), (0.00390625 * of).contiguous(), s256)
            else:
                B_, T_, D_ = of.shape
                n8 = torch.empty_like(of); n64 = torch.empty_like(of); n256 = torch.empty_like(of)
                c8, c64, c256 = s8.clone(), s64.clone(), s256.clone()
                for t in range(T_):
                    ot = of[:, t]
                    c8 = c8 + 0.125 * (ot - c8); c64 = c64 + 0.015625 * (ot - c64); c256 = c256 + 0.00390625 * (ot - c256)
                    n8[:, t] = c8; n64[:, t] = c64; n256[:, t] = c256
            o = torch.cat([o, (of - n8).to(o.dtype), (n64 - of).to(o.dtype), (n256 - of).to(o.dtype), f_in.to(o.dtype)], -1)
            h = (h, (n8[:, -1], n64[:, -1], n256[:, -1]))
        elif self.hskip: o = torch.cat([o, f_in.to(o.dtype)], -1)
        if self.rcond: o = o * (1 + self.rc_g[self.reg_r][:, None].to(o.dtype)) + self.rc_b[self.reg_r][:, None].to(o.dtype)
        out = self.head(o)
        if self.period: out = out + self.phead.to(out.dtype) * pf
        if self.dist:
            if self.joint:
                lj = out.float(); pj = lj.softmax(-1).view(*out.shape[:2], self.dist, self.dist)
                pr = torch.stack([pj.sum(-1), pj.sum(-2)], -2)                               # marginals of t0 and t1
                p = (pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4)
                out = torch.cat([p, lj], -1)
            else:
                if getattr(self, 'hz', 0):      # hazard mixture: marginal distribution = gate-weighted sum of the component distributions; lg = log of the mixture
                    H_ = self.hz; of_ = out.float(); lgc_ = of_[..., :H_ * 2 * self.dist].reshape(*out.shape[:2], H_, 2, self.dist); gl_ = of_[..., H_ * 2 * self.dist:]
                    pr = (gl_.softmax(-1)[..., None, None] * lgc_.softmax(-1)).sum(2); lg = torch.log(pr.clamp_min(1e-8))
                elif self.mh > 1:      # average the K heads' distributions; return log-probabilities as logits (softmax(log pr) = pr)
                    pr = out.float().view(*out.shape[:2], self.mh, 2, self.dist).softmax(-1).mean(2); lg = torch.log(pr.clamp_min(1e-8))
                else:
                    lg = out.float().view(*out.shape[:2], 2, self.dist); pr = lg.softmax(-1)
                tr_ = getattr(self, 'tick_r', None)
                if tr_ is not None and getattr(self, 'tick', 0) in (5, 6):
                    lg = out.float().view(*out.shape[:2], 2, self.dist); pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
                    m1_, m0_ = self.m1r[tr_][:, None], self.m0r[tr_][:, None]
                    if pr1.shape[0] != m1_.shape[0]: m1_, m0_ = m1_.repeat(pr1.shape[0] // m1_.shape[0], 1, 1, 1), m0_.repeat(pr1.shape[0] // m0_.shape[0], 1, 1, 1)
                    p = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]).sum(-1) + 1e-4)
                elif tr_ is not None and getattr(self, 'tick', 0) == 7 and hasattr(self, 'm1rs'):
                    tr_b = tr_ if pr.shape[0] == tr_.shape[0] else tr_.repeat(pr.shape[0] // tr_.shape[0])
                    sw_ = self.sw[tr_b]
                    st_ = ((x[..., :22].float() * sw_[:, None, :22]).sum(-1) + sw_[:, None, 22]).round().long().sub(1).clamp(0, 3)
                    m1_ = self.m1rs[tr_b[:, None], st_]; m0_ = self.m0rs[tr_b[:, None], st_]
                    p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
                elif getattr(self, 'tick', 0) in (8, 9):
                    tr_z = tr_ if tr_ is not None else (self.feat.um.reg_r if getattr(self.feat, 'qtd', 0) else None)
                    assert tr_z is not None, 'tick 8/9 needs tick_r or feat.um.reg_r'
                    if pr.shape[0] != tr_z.shape[0]: tr_z = tr_z.repeat(pr.shape[0] // tr_z.shape[0])
                    sp_ = self.calc_spread(x, tr_z)
                    u_ = self.z_units[tr_z][:, None, None, None]
                    yk_ = (u_ * (self.z_grid[None, None, None, :] - sp_[..., None, None])).clamp(-CLIP, CLIP)
                    p = (pr * (yk_.abs() * yk_)).sum(-1) / ((pr * yk_.abs()).sum(-1) + 1e-4)
                elif tr_ is not None:      # --tick: classes are integer tick counts; per-regime class means (m1r/m0r) chosen by the sequence's regime index tick_r (B,)
                    m1_, m0_ = self.m1r[tr_][:, None], self.m0r[tr_][:, None]
                    if pr.shape[0] != m1_.shape[0]: m1_, m0_ = m1_.repeat(pr.shape[0] // m1_.shape[0], 1, 1, 1), m0_.repeat(pr.shape[0] // m0_.shape[0], 1, 1, 1)
                    p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
                else:
                    p = (pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4)       # metric-optimal point prediction E[|y|y]/E[|y|]
                out = torch.cat([p, lg.flatten(2)], -1)
                if getattr(self, 'hz', 0): out = torch.cat([out, lgc_.flatten(2), gl_], -1)      # + component logits and gate logits for the training loss
        E = getattr(self.rnn, 'E', 0)
        if E > 1 and not self.training:      # BatchEnsemble eval: average the members' point predictions (rows are member-major copies)
            out = out.view(E, -1, *out.shape[1:]); out = torch.cat([out[..., :2].mean(0), out[0, ..., 2:]], -1)
        return out, (h, last)


def detach(state):
    h, p = state
    def dt(a): return tuple(dt(b) for b in a) if isinstance(a, tuple) else (a.detach() if a is not None else None)
    h = dt(h)
    return h, dt(p)      # p may nest (prev row, centering EMA) when --center is used


def wcorr_loss(p, y, w):
    """1 - weighted pearson pooled over all rows, per target, averaged. p,y (N,2), w (N,2) incl. |y|."""
    p = p.clamp(-CLIP, CLIP)
    s = w.sum(0) + 1e-8
    my = (w * y).sum(0) / s; mp = (w * p).sum(0) / s
    yc, pc = y - my, p - mp
    c = (w * yc * pc).sum(0) / torch.sqrt((w * yc * yc).sum(0) * (w * pc * pc).sum(0) + 1e-8)
    return (1 - c).mean()


EDGES = [-1.9, -1.4, -1.0, -0.7, -0.45, -0.2, -1e-6, 1e-6, 0.2, 0.45, 0.7, 1.0, 1.4, 1.9]     # 15 bins of the clipped target


LOOK = [0, []]   # information probe (diagnostic only, NOT causal): [k, cols] -> those columns are replaced by their value k rows ahead
def look(x):
    k, cols = LOOK
    if not k or not cols: return x
    x = x.clone(); x[:, :-k, cols] = x[:, k:, cols]; return x
AUG = []   # stacking experiment: list of (frozen model, [col0, col1]); their point predictions overwrite weak feature columns


@torch.no_grad()
def augment(x):
    outs = []
    for mdl, cols in AUG:
        st = None; ps = []
        for t in range(0, x.shape[1], 5000):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o, st = mdl(x[:, t:t + 5000], st)
            ps.append(o[..., :2].float())
        outs.append((torch.cat(ps, 1), cols))
    for p, cols in outs:
        x[:, :, cols[0]] = p[..., 0]; x[:, :, cols[1]] = p[..., 1]
    return x


ZLEV = [int(v) for v in os.environ.get('CX_ZLEV', '').split(',') if v]   # see Feat.forward
SIG = [os.environ.get('CX_SIG', '0') == '1']   # path-signature context features (Feat.sig)
RANK = [os.environ.get('CX_RANK', '0') == '1']   # causal within-sequence rank features (Feat.rank)
PATH = [os.environ.get('CX_PATH', '0') == '1']   # integrated decoded i0/i1 price-path context features (Feat.path)
XPATH = [int(os.environ.get('CX_XPATH', '0'))]   # EXACT decoded i0 quote moves (frozen MLP decoder runs/xdec_w512.pt, 99.4-100% exact) as context features (Feat.xpath)
TAILX = [int(os.environ.get('CX_TAILX', '0'))]   # 11-10: the features are QuantileTransformer outputs with 100 quantiles -> the first/last bin (|z| > Phi^-1(98/99) = 2.32257) is ~100x compressed (and flat in fp16); 1 = expand it for volume+trade columns (Feat.tailx)
TX_KINK, TX_P1 = 2.3225745319461946, 98.0 / 99.0
TX_C, TX_K = float(os.environ.get('CX_TAILX_C', '0.5')), float(os.environ.get('CX_TAILX_K', '75'))    # z' = sign * (kink + C * log1p(K * frac)), frac = position inside the extreme bin (linear in the raw value); C*K ~ slope continuity at the kink
TX_SL = ((22, 52), (74, 104)) if TAILX[0] != 2 else ((22, 44),)
def tail_expand(x):
    with torch.autocast('cuda', enabled=False):
        out = x.float().clone()
        for a, b in TX_SL:
            z = x[..., a:b].double(); az = z.abs()
            fr = ((torch.special.ndtr(az) - TX_P1) * 99.0).clamp(0.0, 1.0)
            out[..., a:b] = torch.where(az > TX_KINK, torch.sign(z) * (TX_KINK + TX_C * torch.log1p(TX_K * fr)), z).float()
    return out
LAGHACK = [0, None]   # oracle experiment: [lag k, Y memmap] -> overwrite two weak feature columns with labels lagged by k rows


def laghack(x, y, k):
    x[:, :, 111] = 0; x[:, :, 103] = 0
    if k > 0:
        x[:, k:, 111] = y[:, :-k, 0]; x[:, k:, 103] = y[:, :-k, 1]
    else:       # k<0: long-horizon realised activity oracle: EMA(tau=3000) of |y| and of big-move indicator, both lagged by |k| rows
        k = -k; ay = y.abs().sum(-1, keepdim=True); mv = (y.abs().max(-1, keepdim=True)[0] > 1.2).float(); v = torch.cat([ay, mv], -1)
        outs = []; s = v[:, 0] * 0 + v.mean((0, 1))
        for t in range(0, v.shape[1], 4000):
            e = ema(v[:, t:t + 4000], s, 1 / 3000.); s = e[:, -1]; outs.append(e)
        e = torch.cat(outs, 1)
        x[:, k:, 111] = e[:, :-k, 0] * 3 - 2; x[:, k:, 103] = e[:, :-k, 1] * 10 - 1
    return x


_RIDX = {}
def _ridx(n):      # per-sequence regime index (0..3 = tick .125/.241/.469/.657) of the train (10607) or valid (1873) array
    if n not in _RIDX:
        u = np.load(D + ('train_unit.npy' if n == 10607 else 'valid_unit.npy')); assert len(u) == n, (n, len(u))
        _RIDX[n] = np.argmin(np.abs(u[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1).astype(np.int64)
    return _RIDX[n]
@torch.no_grad()
def predict(model, X, idx, bs=64, dev='cuda', chunk=5000, ridx=None, amp=True):
    model.eval()      # ridx: per-sequence regime index (--tick models), aligned with idx
    if ridx is None and hasattr(model, 'm1r'): ridx = _ridx(len(X))[np.asarray(idx)]
    old_tr = getattr(model, 'tick_r', None)
    old_rq = model.feat.um.reg_r if getattr(getattr(model, 'feat', None), 'qtd', 0) else None      # training's regime tensor is captured by the CUDA graph: restore it after predicting
    out = np.zeros((len(idx), L, 2), np.float32)
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(np.asarray(X[idx[i:i + bs]])).to(dev).float()
        if AUG: x = augment(x)
        if LOOK[0]: x = look(x)
        if LAGHACK[0]: x = laghack(x, torch.from_numpy(np.asarray(LAGHACK[1][idx[i:i + bs]])).to(dev).clamp(-2, 2), LAGHACK[0])
        if ridx is not None: model.tick_r = torch.from_numpy(np.asarray(ridx[i:i + bs])).to(dev)
        if getattr(getattr(model, 'feat', None), 'qtd', 0): model.feat.um.reg_r = torch.from_numpy(_ridx(len(X))[np.asarray(idx[i:i + bs])]).to(dev)      # exact volume decode: regime of each sequence
        if getattr(model, 'rcond', 0): model.reg_r = torch.from_numpy(_ridx(len(X))[np.asarray(idx[i:i + bs])]).to(dev)      # tick-class conditioning: regime index of each sequence (train or valid, by array length)
        st = None; ps = []; rs = getattr(model, 'reset', 0) or 0; ch = min(chunk, rs) if rs else chunk
        for t in range(0, L, ch):
            if rs and t % rs == 0: st = None            # periodic state reset (model trained the same way)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(amp)):
                o, st = Net.forward(model, x[:, t:t + ch], st)
            ps.append(o.float()[..., :2])
        out[i:i + bs] = torch.cat(ps, 1).cpu().numpy()
    if old_tr is not None: model.tick_r = old_tr
    if old_rq is not None: model.feat.um.reg_r = old_rq
    return out
