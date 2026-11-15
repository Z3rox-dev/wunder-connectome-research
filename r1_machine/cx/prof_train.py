"""Training-step profiler: replicates the label-recipe chunk loop of train.py (TBPTT chunks of 1000 rows, wcorr+mse+CE losses,
AdamW + OneCycle, bf16 autocast, compiled forward) on real train sequences and times variants.
usage: python prof_train.py --ck runs/LE8T_s300.pt [--bs 16] [--noitem] [--fused] [--closs] [--mode default|reduce-overhead|max-autotune-no-cudagraphs] [--prof]"""
import argparse, time, numpy as np, torch
import common
from common import Net, wcorr_loss, detach, EDGES, CLIP
ap = argparse.ArgumentParser()
ap.add_argument('--ck', default='runs/LE8T_s300.pt'); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--chunk', type=int, default=1000)
ap.add_argument('--nbatch', type=int, default=6); ap.add_argument('--noitem', action='store_true'); ap.add_argument('--fused', action='store_true')
ap.add_argument('--closs', action='store_true'); ap.add_argument('--mode', default='default'); ap.add_argument('--nocompile', action='store_true')
ap.add_argument('--prof', action='store_true'); ap.add_argument('--fastscan', type=int, default=0); ap.add_argument('--L', type=int, default=20000)
a = ap.parse_args(); dev = 'cuda'; WARM = 99; common.FASTSCAN[0] = bool(a.fastscan)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
ck = torch.load(a.ck, weights_only=False); model = Net(ck['dscale'], **ck['cfg']).to(dev); model.train(); nb = ck['cfg'].get('dist', 15) or 15
X = np.load(common.D + 'train_x.npy', mmap_mode='r'); Y = np.load(common.D + 'train_y.npy', mmap_mode='r')
idx = np.arange(a.bs) * 37
x = torch.from_numpy(np.asarray(X[idx][:, :a.L])).to(dev).float(); y = torch.from_numpy(np.asarray(Y[idx][:, :a.L])).to(dev).float().clamp(-CLIP, CLIP)
w = y.abs(); w[:, :WARM] = 0; edges = torch.tensor(EDGES, device=dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2, fused=a.fused)
nch = a.L // a.chunk; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=(a.nbatch + 4) * nch + 10, pct_start=0.05)
fwd = model.forward
if not a.nocompile: model.forward = torch.compile(fwd, mode=a.mode)

def losses(o, yy, ww, rwm):
    o = o.float(); oa = o[..., 2:]; oo = o[..., :2].reshape(-1, 2); yy = yy.reshape(-1, 2); ww = ww.reshape(-1, 2)
    loss = wcorr_loss(oo, yy, ww) + 0.1 * (ww * (oo - yy) ** 2).sum() / (ww.sum() + 1e-8)
    lg = oa.reshape(-1, 2, nb); rw = rwm.reshape(-1)
    ce = sum(torch.nn.functional.cross_entropy(lg[:, k], torch.bucketize(yy[:, k].contiguous(), edges), reduction='none') for k in range(2))
    return loss + (ce * rw).sum() / rw.sum()
lossf = torch.compile(losses) if a.closs else losses
rwm_all = (torch.arange(a.L, device=dev) >= WARM).float()[None].expand(a.bs, a.L)

def run_batch():
    state = None; tl = torch.zeros((), device=dev); tli = 0.0
    for c in range(nch):
        sl = slice(c * a.chunk, (c + 1) * a.chunk)
        if a.mode == 'reduce-overhead': torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o, state = model(x[:, sl], state)
        state = detach(state)
        if a.mode == 'reduce-overhead': state = torch.utils._pytree.tree_map(lambda v: v.clone() if torch.is_tensor(v) else v, state)
        loss = lossf(o, y[:, sl], w[:, sl], rwm_all[:, sl])
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if a.noitem: tl = tl + loss.detach()
        else: tli += loss.item()
    return float(tl) if a.noitem else tli

for _ in range(2): run_batch()          # warm-up / compile
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(a.nbatch): run_batch()
torch.cuda.synchronize(); dt = (time.perf_counter() - t) / a.nbatch
print(f'fastscan {a.fastscan} bs {a.bs} chunk {a.chunk} mode {a.mode} noitem {a.noitem} fused {a.fused} closs {a.closs} compile {not a.nocompile}: {dt * 1000:.0f} ms/batch, '
      f'{dt / nch * 1000:.2f} ms/step, {dt / a.bs * 1000:.1f} ms per sequence, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
if a.prof:
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        run_batch(); torch.cuda.synchronize()
    print(p.key_averages().table(sort_by='cuda_time_total', row_limit=25))
    print(p.key_averages().table(sort_by='cpu_time_total', row_limit=12))
