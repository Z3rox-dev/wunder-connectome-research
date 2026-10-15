"""Shared data access, metric and model code."""
import numpy as np, torch, torch.nn as nn

D = '/workspace/cx/data/'
L, WARM, NF = 20000, 99, 112
CLIP = 2.0


def load(name):
    X = np.load(D + f'{name}_x.npy', mmap_mode='r')
    Y = np.load(D + f'{name}_y.npy', mmap_mode='r')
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


class Unmix(nn.Module):
    """Applies the fitted post-nonlinear unmixing s = W g(z) to the four volume blocks and builds order-event features:
    s, clipped ds, and a signed one-hot of the dominant changed component (which level changed, up or down)."""
    def __init__(self, files):
        super().__init__()
        self.blocks = []
        for i, f in enumerate(files):
            d = torch.load(f); C = d['W'].shape[0]; K = d['K']
            sl = torch.nn.functional.softplus(d['theta'].expand(C, K)) + 0.02
            cum = torch.cat([torch.zeros(C, 1), torch.cumsum(sl, 1)], 1) * (d['b'] - d['a']) / K
            self.register_buffer(f'sl{i}', sl); self.register_buffer(f'cum{i}', cum); self.register_buffer(f'W{i}', d['W'])
            self.register_buffer(f'mu{i}', d.get('mu', torch.zeros(C))); self.register_buffer(f'sd{i}', d.get('sd', torch.ones(C))); self.register_buffer(f'dsd{i}', d.get('dsd', torch.ones(C)))
            self.blocks.append((i, d['cols'], K, d['a'], d['b']))
        self.out = len(files) * 11 * 4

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
            s = self.g(i, x[..., lo:hi].float(), K, a, b) @ W.T; sp = self.g(i, xp[..., lo:hi].float(), K, a, b) @ W.T
            ds = s - sp; e = ds.abs(); mx, am = e.max(-1, keepdim=True)
            oh = torch.zeros_like(ds).scatter_(-1, am, 1.0) * (e >= mx) * (mx > 1e-4) * torch.sign(ds)
            dom = (e * e).max(-1, keepdim=True)[0] / ((e * e).sum(-1, keepdim=True) + 1e-12)
            outs += [((s - getattr(self, f'mu{i}')) / getattr(self, f'sd{i}')).clamp(-5, 5), (ds / getattr(self, f'dsd{i}')).clamp(-5, 5), oh, oh * dom]
        return torch.cat(outs, -1).to(x.dtype)


class Feat(nn.Module):
    """x -> [x, clipped scaled diff (, slow context)]; all causal and cheap to stream.
    slow: comma list of time constants; for each, EMA of x and EMA of |diff| (activity) are appended (long-horizon context)."""
    BLOCKS = [(0, 22), (22, 33), (33, 44), (44, 48), (48, 52), (52, 74), (74, 85), (85, 96), (96, 100), (100, 104)]

    def __init__(self, dscale, use_diff=True, slow='', flags=0, unmix=0, center='', zero='', stdz=0):
        super().__init__()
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
        self.um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))]) if unmix else None
        self.register_buffer('dscale', torch.as_tensor(dscale, dtype=torch.float32))
        self.use_diff = use_diff
        self.taus = [float(t) for t in slow.split(',')] if slow else []
        self.out = NF * ((2 if use_diff else 1) + 2 * len(self.taus)) + (len(self.BLOCKS) if flags else 0) + (self.um.out if unmix else 0)
        self.out += 64 if self.qj else 0

    def forward(self, x, prev=None):
        # x (B,T,112); prev: (B,112) last row of previous chunk, or (last row, slow state) when slow features are on
        slow = None
        if self.taus and prev is not None: prev, slow = prev
        cs = None
        if self.ccols and prev is not None: prev, cs = prev
        p = x[:, :1] if prev is None else prev[:, None]
        d = x - torch.cat([p, x[:, :-1]], 1)
        if self.zcols:
            x = x.clone(); x[..., self.zcols] = 0; d = d.clone(); d[..., self.zcols] = 0
        if self.stdz: x = ((x - self.xmu) / self.xsd).clamp(-10, 10)
        qe = [self.qproj(torch.relu(x[..., None].float() - self.qk).flatten(-2)).to(x.dtype)] if self.qj else []
        if self.ccols:
            xc = x[..., self.ccols]; e = ema(xc, xc[:, 0] if cs is None else cs, 1.0 / self.ctau); self.last_c = e[:, -1]
            x = x.clone(); x[..., self.ccols] = (xc - e).to(x.dtype)
        fl = [torch.stack([(d[..., a:b] != 0).any(-1) for a, b in self.BLOCKS], -1).to(x.dtype)] if self.flags else []   # which book/trade block changed on this row
        d = (d * self.dscale).clamp(-5, 5)
        if self.um is not None: fl = fl + [self.um(x, p[:, 0])]
        if not self.taus:
            return torch.cat([x, d] + fl + qe, -1) if self.use_diff else x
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
    def __init__(self, d, N, rmin=0.9, rmax=0.999):
        super().__init__()
        u1, u2 = torch.rand(N), torch.rand(N)
        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.log(u1 * (rmax ** 2 - rmin ** 2) + rmin ** 2)))
        self.theta_log = nn.Parameter(torch.log(u2 * 3.14159 * 0.1 + 1e-4))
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
        self.lrus = nn.ModuleList([LRULayer(d, N) for _ in range(layers)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        self.hidden_size = d
    def forward(self, f, hist=None):
        x = self.inp(f); hs = []
        for i, (nm, lr, ml) in enumerate(zip(self.norms, self.lrus, self.mlps)):
            y, hT = lr(nm(x), None if hist is None else hist[i]); x = x + ml(torch.nn.functional.gelu(y)); hs.append(hT.detach())
        return x, tuple(hs)



def _g(x): return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))
def _log_g(x): return torch.where(x >= 0, torch.log(torch.relu(x) + 0.5), -torch.nn.functional.softplus(-x))

class MinGRULayer(nn.Module):
    """minGRU (Feng et al. 2024): z = sigmoid(Wz u), h~ = g(Wh u), h_t = (1-z) h_{t-1} + z h~ ; log-space parallel scan (Heinsen) with carried state."""
    def __init__(self, d, H):
        super().__init__(); self.lin = nn.Linear(d, 2 * H); self.out = nn.Linear(H, d); self.H = H
    def forward(self, u, h0=None):
        k, hx = self.lin(u.float()).chunk(2, -1)
        log_z = -torch.nn.functional.softplus(-k); log_a = -torch.nn.functional.softplus(k)        # log z, log(1-z)
        log_b = log_z + _log_g(hx)
        if h0 is not None:                                                                        # prepend the carried state as an extra step
            log_a = torch.cat([torch.zeros_like(log_a[:, :1]), log_a], 1); log_b = torch.cat([torch.log(h0.clamp_min(1e-12))[:, None], log_b], 1)
        a_star = torch.cumsum(log_a, 1); h = torch.exp(a_star + torch.logcumsumexp(log_b - a_star, 1))
        if h0 is not None: h = h[:, 1:]
        return self.out(h).to(u.dtype), h[:, -1]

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

class MinGRUNet(nn.Module):
    """Stack: input proj -> [LayerNorm -> minGRU -> residual -> LayerNorm -> GLU MLP -> residual] x layers. spec 'mingru-H256'."""
    def __init__(self, inp, d=256, layers=3, spec='mingru'):
        super().__init__()
        o = {s[0]: int(s[1:]) for s in spec.split('-')[1:]}; H = o.get('H', d)
        self.inp = nn.Linear(inp, d); self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)]); self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        Cell = GRUBlockLayer if o.get('g', 0) else MinGRULayer; self.use_mlp = o.get('m', 1)
        kw = dict(r=o.get('r', 1), i=o.get('i', 0), n=o.get('n', 1)) if Cell is GRUBlockLayer else {}
        self.cells = nn.ModuleList([Cell(d, H, **kw) for _ in range(layers)])
        if o.get('c', 0) and Cell is MinGRULayer:       # chrono-style init: update gate sigmoid(k) ~ 1/T, T log-uniform on (1, c) -> memories spread over 1..c rows
            with torch.no_grad():
                for c in self.cells: c.lin.bias[:H] = -torch.log(torch.exp(torch.empty(H).uniform_(0, float(np.log(o['c'])))) - 1 + 1e-3)
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        self.hidden_size = d
    def forward(self, f, hist=None):
        x = self.inp(f); hs = []
        for i in range(len(self.cells)):
            y, hT = self.cells[i](self.n1[i](x), None if hist is None else hist[i]); x = x + y
            if self.use_mlp: x = x + self.mlps[i](self.n2[i](x))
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
    def __init__(self, dscale, hid=256, layers=2, use_diff=True, drop=0.0, cell='gru', proj=0, heads=2, ple=0, knots=16, enc='', dist=0, slow='', hind='', hid1=256, feedh=1, headmlp=0, flags=0, unmix=0, fdrop=0.0, taps=0, evt=0, joint=0, center='', zero='', stdz=0):
        super().__init__()
        self.evt = evt; self.joint = joint
        self.odrop = 0.0; self.innoise = 0.0          # training-only regularisers, set by train.py (not part of cfg)
        self.fdrop = fdrop
        self.feat = Feat(dscale, use_diff, slow, flags, unmix, center, zero, stdz)
        self.cfg = dict(hid=hid, layers=layers, use_diff=use_diff, drop=drop, cell=cell, proj=proj, heads=heads, ple=ple, knots=knots, enc=enc, dist=dist, slow=slow, hind=hind, hid1=hid1, feedh=feedh, headmlp=headmlp, flags=flags, unmix=unmix, fdrop=fdrop, taps=taps, evt=evt, joint=joint, center=center, zero=zero, stdz=stdz)
        inp = self.feat.out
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
        if cell.startswith('mingru'):
            self.rnn = MinGRUNet(inp, hid, layers, cell)
        elif cell.startswith('lru'):
            self.rnn = LRUNet(inp, hid, layers, cell)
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
            self.register_buffer('m1', torch.zeros(2, dist)); self.register_buffer('m0', torch.ones(2, dist))
        self.head = nn.Linear(hid_head, heads) if not headmlp else nn.Sequential(nn.Linear(hid_head, headmlp), nn.ReLU(), nn.Linear(headmlp, heads))

    def forward(self, x, state=None):
        """state = (h, prev_x) or None. returns out (B,T,heads), new state"""
        h, prev = state if state is not None else (None, None)
        es = None
        if self.evt and h is not None: h, es = h
        if self.ple is not None:
            f, last = self.ple(x, prev)
        else:
            f = self.feat(x, prev); last = x[:, -1]
            if self.training and self.innoise > 0: f = f + self.innoise * torch.randn_like(f)
            if self.training and self.fdrop > 0:      # drop whole input features for a whole sequence chunk (robustness to day/instrument shift)
                f = f * (torch.rand(f.shape[0], 1, f.shape[2], device=f.device) > self.fdrop).to(f.dtype) / (1 - self.fdrop)
            if self.feat.taus: last = (last, self.feat.last_slow)
            if self.feat.ccols: last = (last, self.feat.last_c)
        if self.proj is not None:
            f = self.proj(f)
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
        out = self.head(o)
        if self.dist:
            if self.joint:
                lj = out.float(); pj = lj.softmax(-1).view(*out.shape[:2], self.dist, self.dist)
                pr = torch.stack([pj.sum(-1), pj.sum(-2)], -2)                               # marginals of t0 and t1
                p = (pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4)
                out = torch.cat([p, lj], -1)
            else:
                lg = out.float().view(*out.shape[:2], 2, self.dist); pr = lg.softmax(-1)
                p = (pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4)       # metric-optimal point prediction E[|y|y]/E[|y|]
                out = torch.cat([p, lg.flatten(2)], -1)
        return out, (h, last)


def detach(state):
    h, p = state
    def dt(a): return tuple(dt(b) for b in a) if isinstance(a, tuple) else (a.detach() if a is not None else None)
    h = dt(h)
    return h, (tuple(a.detach() for a in p) if isinstance(p, tuple) else p.detach())


def wcorr_loss(p, y, w):
    """1 - weighted pearson pooled over all rows, per target, averaged. p,y (N,2), w (N,2) incl. |y|."""
    p = p.clamp(-CLIP, CLIP)
    s = w.sum(0) + 1e-8
    my = (w * y).sum(0) / s; mp = (w * p).sum(0) / s
    yc, pc = y - my, p - mp
    c = (w * yc * pc).sum(0) / torch.sqrt((w * yc * yc).sum(0) * (w * pc * pc).sum(0) + 1e-8)
    return (1 - c).mean()


EDGES = [-1.9, -1.4, -1.0, -0.7, -0.45, -0.2, -1e-6, 1e-6, 0.2, 0.45, 0.7, 1.0, 1.4, 1.9]     # 15 bins of the clipped target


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


@torch.no_grad()
def predict(model, X, idx, bs=64, dev='cuda', chunk=5000):
    model.eval()
    out = np.zeros((len(idx), L, 2), np.float32)
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(np.asarray(X[idx[i:i + bs]])).to(dev).float()
        if AUG: x = augment(x)
        if LAGHACK[0]: x = laghack(x, torch.from_numpy(np.asarray(LAGHACK[1][idx[i:i + bs]])).to(dev).clamp(-2, 2), LAGHACK[0])
        st = None; ps = []
        for t in range(0, L, chunk):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o, st = model(x[:, t:t + chunk], st)
            ps.append(o.float()[..., :2])
        out[i:i + bs] = torch.cat(ps, 1).cpu().numpy()
    return out
