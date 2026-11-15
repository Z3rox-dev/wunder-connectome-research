"""Fused first-order linear recurrence h_t = a_t * h_{t-1} + b_t (fp32) as a Triton kernel with an exact reverse-scan backward,
registered as a torch custom op so torch.compile keeps one graph. Used by the minGRU layer (common.FASTSCAN) in place of the
log-space cumsum/logcumsumexp scan, which dominated the training step (~50% of GPU time).
Layout (B, T, H), H contiguous; one program per (batch, block of channels) walks the time axis in tiles of TT steps
(parallel associative scan inside a tile, sequential carry between tiles)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _comb(a1, b1, a2, b2):        # (a1, b1) earlier step, (a2, b2) later step of h -> a h + b
    return a1 * a2, a2 * b1 + b2


@triton.jit
def _fwd(A, Bv, H0, Out, T, H, BLOCK: tl.constexpr, TT: tl.constexpr):
    # tiles of TT time steps x BLOCK channels: parallel associative scan inside the tile, sequential carry across tiles
    pb = tl.program_id(0); ph = tl.program_id(1)
    offs = ph * BLOCK + tl.arange(0, BLOCK); m = offs < H; tr = tl.arange(0, TT)
    h = tl.load(H0 + pb * H + offs, mask=m, other=0.0)
    base = pb * T * H
    for t0 in range(0, T, TT):
        tt = t0 + tr; mm = (tt < T)[:, None] & m[None, :]; p = base + tt[:, None] * H + offs[None, :]
        a = tl.load(A + p, mask=mm, other=1.0); b = tl.load(Bv + p, mask=mm, other=0.0)
        ac, bc = tl.associative_scan((a, b), 0, _comb)
        hh = ac * h[None, :] + bc
        tl.store(Out + p, hh, mask=mm)
        h = tl.sum(tl.where((tr == TT - 1)[:, None], hh, 0.0), 0)


@triton.jit
def _bwd(A, Hs, H0, G, DA, DB, DH0, T, H, BLOCK: tl.constexpr, TT: tl.constexpr):
    # lam_t = g_t + a_{t+1} lam_{t+1};  db_t = lam_t;  da_t = lam_t * h_{t-1} (h_{-1} = h0);  dh0 = a_0 lam_0.
    # Tiles are loaded in REVERSED time order (row r <-> t = t_hi - r) so the same forward associative scan applies.
    pb = tl.program_id(0); ph = tl.program_id(1)
    offs = ph * BLOCK + tl.arange(0, BLOCK); m = offs < H; tr = tl.arange(0, TT)
    base = pb * T * H
    lam = tl.zeros([BLOCK], dtype=tl.float32)
    for i0 in range(0, T, TT):
        tt = T - 1 - i0 - tr; ok = tt >= 0; mm = ok[:, None] & m[None, :]; p = base + tt[:, None] * H + offs[None, :]
        g = tl.load(G + p, mask=mm, other=0.0)
        an = tl.load(A + p + H, mask=(ok & (tt + 1 < T))[:, None] & m[None, :], other=0.0)      # a_{t+1} (0 past the end)
        an = tl.where(mm, an, 1.0)
        ac, lc = tl.associative_scan((an, g), 0, _comb)
        ll = ac * lam[None, :] + lc
        hp = tl.load(Hs + p - H, mask=((tt > 0) & ok)[:, None] & m[None, :], other=0.0)
        h0 = tl.load(H0 + pb * H + offs, mask=m, other=0.0)
        hp = tl.where((tt == 0)[:, None], h0[None, :], hp)
        tl.store(DB + p, ll, mask=mm); tl.store(DA + p, ll * hp, mask=mm)
        lam = tl.sum(tl.where((tr == TT - 1)[:, None], ll, 0.0), 0)
    a0 = tl.load(A + base + offs, mask=m, other=0.0)        # after the last tile the carry is lam_0 (masked rows t < 0 are identity steps)
    tl.store(DH0 + pb * H + offs, a0 * lam, mask=m)


def _grid(B, H, BLOCK):
    return (B, triton.cdiv(H, BLOCK))


BLK = 32
TT = 64


@torch.library.custom_op('cx::linrec', mutates_args=())
def linrec(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    a = a.contiguous(); b = b.contiguous(); h0 = h0.contiguous(); B, T, H = a.shape
    out = torch.empty_like(b)
    _fwd[_grid(B, H, BLK)](a, b, h0, out, T, H, BLOCK=BLK, TT=TT)
    return out


@linrec.register_fake
def _(a, b, h0):
    return torch.empty_like(b)


@torch.library.custom_op('cx::linrec_bwd', mutates_args=())
def linrec_bwd(a: torch.Tensor, h: torch.Tensor, h0: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a = a.contiguous(); h = h.contiguous(); h0 = h0.contiguous(); g = g.contiguous(); B, T, H = a.shape
    da = torch.empty_like(a); db = torch.empty_like(a); dh0 = torch.empty_like(h0)
    _bwd[_grid(B, H, BLK)](a, h, h0, g, da, db, dh0, T, H, BLOCK=BLK, TT=TT)
    return da, db, dh0


@linrec_bwd.register_fake
def _(a, h, h0, g):
    return torch.empty_like(a), torch.empty_like(a), torch.empty_like(h0)


def _setup(ctx, inputs, output):
    a, b, h0 = inputs; ctx.save_for_backward(a, h0, output)


def _backward(ctx, g):
    a, h0, h = ctx.saved_tensors
    da, db, dh0 = linrec_bwd(a, h, h0, g)
    return da, db, dh0


linrec.register_autograd(_backward, setup_context=_setup)


def minrec(k, hx, h0=None):
    """minGRU recurrence with the positive candidate g: z = sigmoid(k), g = hx + .5 (hx >= 0) else sigmoid(hx); h_t = (1-z) h_{t-1} + z g."""
    k = k.float(); hx = hx.float()
    z = torch.sigmoid(k); g = torch.where(hx >= 0, hx + 0.5, torch.sigmoid(hx))
    if h0 is None: h0 = torch.zeros(k.shape[0], k.shape[2], device=k.device, dtype=torch.float32)
    return linrec(1 - z, z * g, h0.float())
