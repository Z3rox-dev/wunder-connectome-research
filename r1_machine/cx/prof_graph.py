"""Whole-step CUDA-graph prototype for the TBPTT chunk loop (label recipe): forward + losses + backward + grad clipping + fused capturable
AdamW are captured once (one graph for the first chunk, which starts from an empty state, one for the following chunks) and replayed,
removing the per-kernel CPU launch cost that dominates on slower CPUs. Compares ms/batch and the trajectory against the eager loop.
usage: python prof_graph.py [--ck runs/LE8T_s300.pt] [--bs 16] [--chunk 1000] [--nbatch 4] [--compile 0|1]"""
import argparse, time, numpy as np, torch
import common
from common import Net, wcorr_loss, detach, EDGES, CLIP
ap = argparse.ArgumentParser()
ap.add_argument('--ck', default='runs/LE8T_s300.pt'); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--chunk', type=int, default=1000)
ap.add_argument('--nbatch', type=int, default=4); ap.add_argument('--compile', type=int, default=0); ap.add_argument('--L', type=int, default=20000)
a = ap.parse_args(); dev = 'cuda'; WARM = 99; common.FASTSCAN[0] = True
torch.backends.cuda.matmul.allow_tf32 = True
X = np.load(common.D + 'train_x.npy', mmap_mode='r'); Y = np.load(common.D + 'train_y.npy', mmap_mode='r')
nch = a.L // a.chunk; edges = torch.tensor(EDGES, device=dev)

_BC = {}
def batch(i):
    if i in _BC: return _BC[i]
    _BC[i] = _batch(i); return _BC[i]

def _batch(i):
    idx = np.sort((np.arange(a.bs) * 37 + i * 101) % 10000)
    x = torch.from_numpy(np.asarray(X[idx][:, :a.L])).to(dev).float(); y = torch.from_numpy(np.asarray(Y[idx][:, :a.L])).to(dev).float().clamp(-CLIP, CLIP)
    w = y.abs(); w[:, :WARM] = 0
    return x, y, w

def make(seed=0):
    torch.manual_seed(seed); ck = torch.load(a.ck, weights_only=False); m = Net(ck['dscale'], **ck['cfg']).to(dev); m.load_state_dict(ck['sd']); m.train()
    return m, (ck['cfg'].get('dist', 15) or 15)

def losses(o, yy, ww, rw, nb):
    o = o.float(); oa = o[..., 2:]; oo = o[..., :2].reshape(-1, 2); yy = yy.reshape(-1, 2); ww = ww.reshape(-1, 2)
    loss = wcorr_loss(oo, yy, ww) + 0.1 * (ww * (oo - yy) ** 2).sum() / (ww.sum() + 1e-8)
    lg = oa.reshape(-1, 2, nb)
    ce = sum(torch.nn.functional.cross_entropy(lg[:, k], torch.bucketize(yy[:, k].contiguous(), edges), reduction='none') for k in range(2))
    return loss + (ce * rw).sum() / rw.sum()

def rw_of(c):
    return (torch.arange(c * a.chunk, (c + 1) * a.chunk, device=dev) >= WARM).float().repeat(a.bs)

# ---------- eager reference (fast path of train.py) ----------
def eager(nbatch):
    m, nb = make(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2, fused=True)
    fwd = torch.compile(m.forward) if a.compile else m.forward; out = []
    for i in range(nbatch):
        x, y, w = batch(i); state = None; tl = torch.zeros((), device=dev)
        for c in range(nch):
            sl = slice(c * a.chunk, (c + 1) * a.chunk)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o, state = fwd(x[:, sl], state)
            state = detach(state); loss = losses(o, y[:, sl], w[:, sl], rw_of(c), nb)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tl += loss.detach()
        out.append(float(tl) / nch)
    return out

# ---------- whole-step CUDA graphs ----------
def graphed(nbatch):
    m, nb = make(); params = [p for p in m.parameters()]
    if a.compile: m.forward = torch.compile(m.forward)      # inductor kernels inside the captured graph (compiled during warm-up)
    opt = torch.optim.AdamW(params, lr=torch.tensor(1e-3, device=dev), weight_decay=1e-2, fused=True, capturable=True)
    sx = torch.zeros(a.bs, a.chunk, 112, device=dev); sy = torch.zeros(a.bs, a.chunk, 2, device=dev); sw = torch.zeros_like(sy); srw = torch.zeros(a.bs * a.chunk, device=dev)
    holder = {}

    def step(first):
        st = None if first else holder['state']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o, ns = m(sx, st)
        ns = detach(ns); loss = losses(o, sy, sw, srw, nb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        for p in params: p.grad = None
        return loss.detach(), ns

    def load(x, y, w, c):
        sl = slice(c * a.chunk, (c + 1) * a.chunk); sx.copy_(x[:, sl]); sy.copy_(y[:, sl]); sw.copy_(w[:, sl]); srw.copy_(rw_of(c))

    # warm-up (real optimisation steps) on a side stream: first chunk + one continuing chunk, then capture both graphs
    x, y, w = batch(0); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        load(x, y, w, 0); _, ns = step(True); holder['state'] = torch.utils._pytree.tree_map(lambda v: v.clone(), ns)
        load(x, y, w, 1); _, ns = step(False)
    torch.cuda.current_stream().wait_stream(s)
    st_static = torch.utils._pytree.tree_map(lambda v: v.clone(), ns); holder['state'] = st_static
    pool = torch.cuda.graph_pool_handle()
    g0 = torch.cuda.CUDAGraph(); g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0, pool=pool):
        l0, ns0 = step(True)
        torch.utils._pytree.tree_map(lambda d, s_: d.copy_(s_), st_static, ns0)
    with torch.cuda.graph(g1, pool=pool):
        l1, ns1 = step(False)
        torch.utils._pytree.tree_map(lambda d, s_: d.copy_(s_), st_static, ns1)
    out = []
    for i in range(nbatch):
        x, y, w = batch(i); tl = torch.zeros((), device=dev)
        for c in range(nch):
            load(x, y, w, c)
            if c == 0: g0.replay(); tl += l0
            else: g1.replay(); tl += l1
        out.append(float(tl) / nch)
    return out

for i in range(a.nbatch): batch(i)          # preload: data loading overlaps in train.py (producer thread)
for name, fn in (('eager', eager), ('graph', graphed)):
    fn(2); torch.cuda.synchronize(); t = time.perf_counter(); r = fn(a.nbatch); torch.cuda.synchronize(); dt = (time.perf_counter() - t) / a.nbatch
    print(f'{name:6s} compile {a.compile}: {dt * 1000:.0f} ms/batch (incl. setup amortised over {a.nbatch}) | losses {[round(v, 4) for v in r]}', flush=True)
