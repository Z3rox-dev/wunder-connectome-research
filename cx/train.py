"""Stateful-TBPTT GRU training with a metric-matched loss.
Selection is done on valid V1 (scored mask); V2 is only reported."""
import argparse, json, time, threading, queue, numpy as np, torch
from common import *
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--hid', type=int, default=256); ap.add_argument('--layers', type=int, default=2)
ap.add_argument('--cell', default='gru'); ap.add_argument('--proj', type=int, default=0); ap.add_argument('--drop', type=float, default=0.0)
ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--nb', type=int, default=15); ap.add_argument('--fold', default=''); ap.add_argument('--sam', type=float, default=0.0); ap.add_argument('--rw3', type=float, default=1.0); ap.add_argument('--ema', type=float, default=0.0); ap.add_argument('--stdz', type=int, default=0); ap.add_argument('--yclip', type=float, default=0.0); ap.add_argument('--odrop', type=float, default=0.0); ap.add_argument('--innoise', type=float, default=0.0); ap.add_argument('--chunk', type=int, default=2000)
ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--wd', type=float, default=1e-2); ap.add_argument('--mse', type=float, default=0.1)
ap.add_argument('--maskw', default=''); ap.add_argument('--maskfloor', type=float, default=0.1)
ap.add_argument('--nodiff', action='store_true'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--teacher', default=''); ap.add_argument('--kd', type=float, default=0.0)
ap.add_argument('--addvalid', default=''); ap.add_argument('--ple', type=int, default=0); ap.add_argument('--knots', type=int, default=16); ap.add_argument('--evals', type=int, default=0); ap.add_argument('--enc', default=''); ap.add_argument('--f32', type=int, default=-1); ap.add_argument('--nseq', type=int, default=0); ap.add_argument('--aux', type=float, default=0.0); ap.add_argument('--ssl', type=float, default=0.0); ap.add_argument('--dist', type=float, default=0.0); ap.add_argument('--slow', default=''); ap.add_argument('--init', default=''); ap.add_argument('--regime', type=float, default=0.0); ap.add_argument('--mirror', default=''); ap.add_argument('--td', type=float, default=0.0); ap.add_argument('--validonly', default=''); ap.add_argument('--shift', type=int, default=0); ap.add_argument('--aug', default=''); ap.add_argument('--swap', type=float, default=0.0); ap.add_argument('--i1aux', type=float, default=0.0); ap.add_argument('--swapw', type=float, default=1.0); ap.add_argument('--flags', type=int, default=0); ap.add_argument('--unmix', type=int, default=0); ap.add_argument('--fdrop', type=float, default=0.0); ap.add_argument('--taps', type=int, default=0); ap.add_argument('--wpow', type=float, default=1.0); ap.add_argument('--center', default=''); ap.add_argument('--zero', default=''); ap.add_argument('--cew', type=float, default=0.0); ap.add_argument('--evt', type=int, default=0); ap.add_argument('--joint', type=int, default=0); ap.add_argument('--nolabel', action='store_true'); ap.add_argument('--headmlp', type=int, default=0); ap.add_argument('--fut', type=float, default=0.0); ap.add_argument('--hind2', default=''); ap.add_argument('--hid1', type=int, default=256); ap.add_argument('--hw', type=float, default=1.0); ap.add_argument('--feedh', type=int, default=1); ap.add_argument('--laghack', type=int, default=0); ap.add_argument('--hind', type=float, default=0.0); ap.add_argument('--occ', type=float, default=0.0); ap.add_argument('--b1', type=float, default=0.9); ap.add_argument('--b2', type=float, default=0.999); ap.add_argument('--pmirror', type=float, default=0.5); ap.add_argument('--chrono', type=float, default=0.0)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cudnn.benchmark = True
dev = 'cuda'
X, Y = load('train'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
sp = splits(); fit = sp['fit']
if a.nseq: fit = fit[:a.nseq]
if a.fold:        # 'k/K': leave fold k out of training (for out-of-fold teacher predictions)
    k_, K_ = map(int, a.fold.split('/')); fit = fit[(np.random.RandomState(123).permutation(10607) % K_)[fit] != k_]; print('fold', a.fold, 'train seqs', len(fit))
if a.regime: fit = fit[np.abs(np.load(D + 'train_unit.npy')[fit] - a.regime) < 0.03]; print('regime subset', len(fit))
if a.f32 >= 0:      # load the subset (and valid) into RAM, either exact float32 from parquet (1) or the float16 copy (0)
    import pyarrow.parquet as pq, sys
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
    def ram(name, groups, src):
        if not a.f32: return np.stack([np.asarray(src[g]).astype(np.float32) for g in groups])
        out = np.empty((len(groups), L, NF), np.float32)
        def rd(i):
            pf = pq.ParquetFile(f'/workspace/wnn_connectome_starterpack/datasets/{name}.parquet')
            for j in range(i, len(groups), 24):
                t_ = pf.read_row_group(int(groups[j]), columns=FEATURE_COLUMNS, use_threads=False)
                out[j] = np.column_stack([t_[c].to_numpy() for c in FEATURE_COLUMNS])
        with ThreadPoolExecutor(24) as ex: list(ex.map(rd, range(24)))
        return out
    class Sub:
        def __init__(s, arr, groups): s.arr = arr; s.pos = {int(g): i for i, g in enumerate(groups)}
        def __getitem__(s, idx): return s.arr[[s.pos[int(i)] for i in np.atleast_1d(idx)]]
    X = Sub(ram('train', fit, X), fit); VX = Sub(ram('valid', np.arange(1873), VX), np.arange(1873)); print('loaded to RAM', flush=True)
UNIT = np.load(D + 'train_unit.npy')
W = np.load(a.maskw, mmap_mode='r') if a.maskw else None          # (N,L) float16 predicted P(scored) for train
T = np.load(a.teacher, mmap_mode='r') if a.teacher else None
VT = np.load(a.teacher.replace('train_', 'valid_'), mmap_mode='r') if a.teacher else None      # (N,L,2) float16 teacher preds for train
st = np.load(D + 'dstd.npy') if False else None
# diff scale from a sample
s = np.asarray(X[fit[:64]]).astype(np.float32); dstd = np.diff(s, axis=1).reshape(-1, NF).std(0); dscale = 1.0 / np.maximum(dstd, 1e-3)
torch.manual_seed(a.seed)
model = Net(dscale, a.hid, a.layers, not a.nodiff, a.drop, a.cell, a.proj, 2 + (3 if a.aux > 0 else 0), a.ple, a.knots, a.enc, a.nb if a.dist > 0 else 0, a.slow, a.hind2, a.hid1, a.feedh, a.headmlp, a.flags, a.unmix, a.fdrop, a.taps, a.evt, a.joint, a.center, a.zero, stdz=a.stdz).to(dev)
if a.chrono > 0:      # chrono init (Tallec & Ollivier 2018): GRU update-gate bias = log(T-1), T ~ U(1, chrono) -> memories spread over 1..chrono rows
    with torch.no_grad():
        for mn, mod in model.named_modules():
            if isinstance(mod, torch.nn.GRU):
                Hh = mod.hidden_size
                for l in range(mod.num_layers):
                    getattr(mod, f'bias_ih_l{l}')[Hh:2 * Hh] = torch.log(torch.empty(Hh, device=dev).uniform_(1, a.chrono - 1)); getattr(mod, f'bias_hh_l{l}')[Hh:2 * Hh] = 0.0
                print('chrono init', mn, flush=True)
model.odrop = a.odrop; model.innoise = a.innoise
if a.stdz:
    sx = s.reshape(-1, NF); model.feat.xmu.copy_(torch.as_tensor(sx.mean(0))); model.feat.xsd.copy_(torch.as_tensor(np.maximum(sx.std(0), 1e-3)))
    print('stdz: smallest column std', np.round(np.sort(sx.std(0))[:5], 4), flush=True)
    if a.stdz == 2:
        zq = np.clip((sx - sx.mean(0)) / np.maximum(sx.std(0), 1e-3), -10, 10)
        model.feat.qk.copy_(torch.as_tensor(np.quantile(zq, np.linspace(0.05, 0.95, 8), axis=0).T.astype(np.float32)))
if a.init: model.load_state_dict(torch.load(a.init, weights_only=False)['sd'])
edges = torch.tensor(EDGES if a.nb == 15 else [(k + 0.5) * 4.0 / (a.nb - 1) for k in range(-(a.nb // 2), a.nb // 2)], device=dev)      # nb=33: one bin per 0.125 step
if a.dist > 0 and not a.init:
    ys = torch.from_numpy(np.asarray(Y[fit[:400]][:, WARM:])).to(dev).clamp(-CLIP, CLIP).reshape(-1, 2)
    for k in range(2):
        b = torch.bucketize(ys[:, k].contiguous(), edges); cnt = torch.bincount(b, minlength=a.nb).float().clamp_min(1)
        model.m1[k] = torch.bincount(b, weights=(ys[:, k].abs() * ys[:, k]).double(), minlength=a.nb).float() / cnt
        model.m0[k] = torch.bincount(b, weights=ys[:, k].abs().double(), minlength=a.nb).float() / cnt
    print('bin m1', model.m1.cpu().numpy().round(2), 'm0', model.m0.cpu().numpy().round(2), flush=True)
fut_head = torch.nn.Linear(a.hid, 8).to(dev) if a.fut > 0 else None    # multi-horizon aux: labels 10/50/200/1000 rows AHEAD
i1_head = torch.nn.Linear(a.hid, 2).to(dev) if a.i1aux > 0 else None
hind_head = torch.nn.Linear(a.hid, 6).to(dev) if a.hind > 0 else None    # hindsight aux: predict the labels of 25/100/400 rows ago
ssl_head = torch.nn.Linear(a.hid, 3 * NF).to(dev) if a.ssl > 0 else None
occ_head = torch.nn.Linear(a.hid, 5).to(dev) if a.occ > 0 else None   # occurrence/intensity aux: time to next i0 quote change, #changes in next 20/100/500 rows, change-now     # self-supervised: predict future feature moves (training only)
dsc = torch.as_tensor(dscale, device=dev)
print(a, sum(p.numel() for p in model.parameters()), flush=True)
nb = int((len(fit) + {'': 0, 'v1': 936, 'all': 1873}[a.addvalid]) / a.bs * a.epochs) if not a.validonly else int(936 / a.bs * a.epochs); nch = L // a.chunk; total = nb * nch
opt = torch.optim.AdamW((list(hind_head.parameters()) if a.hind > 0 else []) + (list(i1_head.parameters()) if a.i1aux > 0 else []) + (list(fut_head.parameters()) if a.fut > 0 else []) + list(model.parameters()) + (list(ssl_head.parameters()) if ssl_head is not None else []) + (list(occ_head.parameters()) if occ_head is not None else []), lr=a.lr, weight_decay=a.wd, betas=(a.b1, a.b2))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05, anneal_strategy='cos', final_div_factor=50)

vadd = {'': np.zeros(0, int), 'v1': sp['v1'], 'all': np.arange(1873)}[a.addvalid]   # valid sequences used for training (true mask as weight)
pool = np.concatenate([fit, -1 - vadd])
if a.validonly: pool = -1 - sp['v1']; VPM = np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')                                             # negative ids = valid rows
def producer(q):
    r = np.random.RandomState(a.seed); order = []
    for _ in range(nb):
        if len(order) < a.bs: order = list(r.permutation(pool))
        idx = np.sort(order[:a.bs]); order = order[a.bs:]
        ti = idx[idx >= 0]; vi = np.sort(-1 - idx[idx < 0])
        xs = [np.asarray(X[ti])] if len(ti) else []; ys = [np.asarray(Y[ti])] if len(ti) else []; ws = ([np.asarray(W[ti]).astype(np.float32)] if len(ti) else []) if W is not None else None
        if ws is not None and a.rw3 != 1.0 and len(ti): ws[0] = ws[0] * np.where(np.abs(UNIT[ti] - 0.657) < 0.03, a.rw3, 1.0)[:, None].astype(np.float32)     # up-weight large-tick sequences
        if len(vi):
            xs.append(np.asarray(VX[vi])); ys.append(np.asarray(VY[vi]))
            if ws is not None: ws.append(np.asarray(VM[vi]).astype(np.float32) if a.validonly in ('', 'true') else (np.asarray(VPM[vi]).astype(np.float32) if a.validonly == 'pred' else np.ones((len(vi), L), np.float32)))
        item = [torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))]
        item.append(torch.from_numpy(np.concatenate(ws)) if ws is not None else None)
        if T is not None:
            ts = [np.asarray(T[ti])] + ([np.asarray(VT[vi])] if len(vi) else [])
            item.append(torch.from_numpy(np.concatenate(ts)))
        else: item.append(None)
        q.put(item)
    q.put(None)
q = queue.Queue(6); threading.Thread(target=producer, args=(q,), daemon=True).start()

import common
for j, nm in enumerate([v for v in a.aug.split(',') if v]):
    ck_ = torch.load(f'runs/{nm}.pt', weights_only=False); m_ = Net(ck_['dscale'], **ck_['cfg']).to(dev); m_.load_state_dict(ck_['sd']); m_.eval()
    common.AUG.append((m_, [[111, 103], [102, 101], [100, 99]][j]))
if a.laghack: common.LAGHACK[0] = a.laghack; common.LAGHACK[1] = VY
def evaluate(mdl=None):
    mdl = model if mdl is None else mdl
    out = {}
    for k in ('v1', 'v2'):
        idx = sp[k]; P = predict(mdl, VX, idx); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])
        if a.shift: y = np.concatenate([np.zeros_like(y[:, :a.shift]), y[:, :-a.shift]], 1); m = np.concatenate([np.zeros_like(m[:, :a.shift]), m[:, :-a.shift]], 1)
        out[k] = score(y, P, m)[0]; out[k + '_t'] = [round(v, 4) for v in score(y, P, m)[1]]; out[k + '_all'] = score(y, P)[0]
    return out

LAB = None
if a.swap > 0 or a.i1aux > 0:          # role-swap augmentation: second instrument becomes the target instrument, labels from the non-causal labeler
    class Lab(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.rnn = torch.nn.GRU(104, 256, 2, batch_first=True, bidirectional=True); s.head = torch.nn.Linear(512, 2)
        def forward(s, b):
            d = torch.zeros_like(b); d[:, 1:] = ((b[:, 1:] - b[:, :-1]) * s.ds).clamp(-5, 5)
            return s.head(s.rnn(torch.cat([b, d], -1))[0])
    ck_ = torch.load('runs/labeler.pt'); LAB = Lab().to(dev); LAB.load_state_dict(ck_['sd']); LAB.ds = ck_['dscale'].to(dev); LAB.eval()
MIR = torch.load(a.mirror) if a.mirror else None
if MIR is not None: MIR = (MIR['M'].to(dev), MIR['bias'].to(dev))
t0 = time.time(); step = 0; best = -1; hist = []
import copy
ema_model = copy.deepcopy(model) if a.ema > 0 else None
sam_params = [p for p in model.parameters() if p.requires_grad]; sam_e = None      # exponential moving average of the weights (evaluated and saved at the end)
for b in range(nb):
    item = q.get()
    x = item[0].to(dev).float(); y = item[1].to(dev).clamp(-CLIP, CLIP)
    if a.yclip > 0: y = y.clamp(-a.yclip, a.yclip)          # 'clean' the big moves in the TRAINING targets only (evaluation uses the real ones)
    tch = item[3].to(dev).float() if item[3] is not None else None
    y_i1 = None
    if a.i1aux > 0:        # auxiliary task: also predict the second instrument's (pseudo-)targets
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            y_i1 = torch.cat([LAB(x[:, c:c + 2500, 52:104]) for c in range(0, L, 2500)], 1).float().clamp(-CLIP, CLIP)
    swsel = None
    if LAB is not None and a.swap > 0:
        swsel = torch.rand(x.shape[0], device=dev) < a.swap
        if swsel.any():
            xs = x[swsel]
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                ps = torch.cat([LAB(xs[:, c:c + 2500, 52:104]) for c in range(0, L, 2500)], 1).float().clamp(-CLIP, CLIP)
            xn = torch.cat([xs[..., 52:104], xs[..., 0:52], torch.zeros_like(xs[..., 104:])], -1); xn[..., 111] = 4.0
            x[swsel] = xn; y[swsel] = ps
            if tch is not None: tch[swsel] = ps
    if MIR is not None:       # buy/sell mirror augmentation: transformed features, swapped targets
        sel = torch.rand(x.shape[0], device=dev) < a.pmirror
        x[sel] = x[sel] @ MIR[0].T + MIR[1]; y[sel] = y[sel].flip(-1)
        if tch is not None: tch[sel] = tch[sel].flip(-1)
    if common.AUG: x = common.augment(x)
    if a.laghack: x = laghack(x, y, a.laghack)
    if a.shift:
        y = torch.cat([torch.zeros_like(y[:, :a.shift]), y[:, :-a.shift]], 1)
        if item[2] is not None: item[2] = torch.cat([torch.zeros_like(item[2][:, :a.shift]), item[2][:, :-a.shift]], 1)
    td = None
    if a.td > 0 and tch is not None:      # privileged target: teacher's prediction at the LAST row of the same constant-target run
        ev = x[..., 110] < -5; ar = torch.arange(L, device=dev)[None].expand(x.shape[0], L)
        pos = torch.where(ev, ar, torch.full_like(ar, L)); nxt = torch.flip(torch.cummin(torch.flip(pos, [1]), 1)[0], [1])
        nxt = torch.cat([nxt[:, 1:], torch.full_like(nxt[:, :1], L)], 1)            # first reset strictly after t
        td = torch.gather(tch, 1, (nxt - 1).clamp(0, L - 1)[..., None].expand(-1, -1, 2))
    w = y.abs() ** a.wpow        # wpow > 1: emphasise big moves beyond the metric's own |y| weighting
    if item[2] is not None: w = w * (a.maskfloor + item[2].to(dev).float())[..., None]
    w[:, :WARM] = 0
    if swsel is not None: w[swsel] = w[swsel] * a.swapw
    model.train(); state = None; tl = 0
    for c in range(nch):
        sl = slice(c * a.chunk, (c + 1) * a.chunk)
        if a.sam > 0 and sam_e is not None:            # sharpness-aware step (stale-gradient variant): evaluate the gradient at w + e, e from the previous chunk
            with torch.no_grad():
                for p_, e_ in zip(sam_params, sam_e): p_.add_(e_)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if ssl_head is None: o, state = model(x[:, sl], state)
            else:
                hcap = []; hk = model.rnn.register_forward_hook(lambda m_, i_, out_: hcap.append(out_[0]))
                o, state = model(x[:, sl], state); hk.remove()
        o = o.float(); state = detach(state); oa = o[..., 2:]; o = o[..., :2]
        yy = y[:, sl].reshape(-1, 2); ww = w[:, sl].reshape(-1, 2); oo = o.reshape(-1, 2)
        loss = wcorr_loss(oo, yy, ww) + a.mse * (ww * (oo - yy) ** 2).sum() / (ww.sum() + 1e-8)
        if a.nolabel: loss = loss * 0
        if y_i1 is not None:
            yl = y_i1[:, sl]; wl = (yl.abs() + 0.1) * (torch.arange(sl.start, sl.stop, device=dev) >= WARM)[None, :, None]
            loss = loss + a.i1aux * (wl * (i1_head(model.last_o.float()) - yl) ** 2).sum() / wl.sum()
        if fut_head is not None:
            pf = fut_head(model.last_o.float()); lf = 0
            for j, kk in enumerate((10, 50, 200, 1000)):
                yl = y[:, sl.start + kk:sl.stop + kk]; n_ = yl.shape[1]
                if n_ == 0: continue
                wl = (yl.abs() + 0.05) * w[:, sl][:, :n_].gt(0).any(-1, keepdim=True)
                lf = lf + (wl * (pf[:, :n_, 2 * j:2 * j + 2] - yl) ** 2).sum() / wl.sum().clamp_min(1)
            loss = loss + a.fut * lf
        if a.hind2:
            hp = model.last_hind.float(); lh = 0
            for j, kk in enumerate(model.lags):
                s0 = sl.start - kk; yl = y[:, max(s0, 0):s0 + a.chunk]; pj = hp[:, a.chunk - yl.shape[1]:, 2 * j:2 * j + 2]
                if yl.shape[1]: lh = lh + ((pj - yl) ** 2).mean()
            loss = loss + a.hw * lh / len(model.lags)
        if hind_head is not None:
            ph = hind_head(model.last_o.float()); lh = 0
            for j, kk in enumerate((25, 100, 400)):
                s0 = sl.start - kk
                if s0 < 0: continue
                yl = y[:, s0:s0 + a.chunk]; wl = yl.abs() + 0.1
                lh = lh + (wl * (ph[..., 2 * j:2 * j + 2] - yl) ** 2).sum() / wl.sum()
            loss = loss + a.hind * lh
        if occ_head is not None:
            ev = (x[:, sl, 110] < -5).float(); Tc = ev.shape[1]; cs = torch.cumsum(ev, 1); po = occ_head(model.last_o.float())
            lo = 0
            for j, hz in enumerate((20, 100, 500)):
                cnt = cs[:, hz:] - cs[:, :-hz]; lo = lo + torch.nn.functional.smooth_l1_loss(po[:, :-hz, j], torch.log1p(cnt))
            # rows until next change (within chunk; censored rows skipped)
            nxt = torch.full_like(ev, 1e9); ar = torch.arange(Tc, device=dev).float()[None].expand_as(ev)
            pos = torch.where(ev > 0, ar, torch.full_like(ar, 1e9)); nxt = torch.flip(torch.cummin(torch.flip(pos, [1]), 1)[0], [1])
            nxt = torch.cat([nxt[:, 1:], torch.full_like(nxt[:, :1], 1e9)], 1); ok = nxt < 1e8
            lo = lo + (torch.nn.functional.smooth_l1_loss(po[..., 3], torch.log1p((nxt - ar).clamp(0, 1e4)), reduction='none') * ok).sum() / ok.sum().clamp_min(1)
            loss = loss + a.occ * lo
        if a.dist > 0:
            lg = oa.reshape(-1, 2, a.nb) if not a.joint else None; rw = (a.maskfloor + item[2].to(dev).float())[:, sl].reshape(-1) if item[2] is not None else torch.ones_like(yy[:, 0])
            rw = rw * (torch.arange(sl.start, sl.stop, device=dev) >= WARM).repeat(x.shape[0])
            if a.cew > 0: rw = rw * (a.cew + yy.abs().sum(-1))        # big-move rows count more in the classification loss too
            ce = sum(torch.nn.functional.cross_entropy(lg[:, k], torch.bucketize(yy[:, k].contiguous(), edges), reduction='none') for k in range(2)) if not a.joint else torch.nn.functional.cross_entropy(oa.reshape(-1, 225), torch.bucketize(yy[:, 0].contiguous(), edges) * 15 + torch.bucketize(yy[:, 1].contiguous(), edges), reduction='none')
            loss = loss + a.dist * (ce * rw).sum() / rw.sum()
        if ssl_head is not None:
            xc = x[:, sl]; hs = hcap[0].float(); pr = ssl_head(hs).view(*hs.shape[:2], 3, NF); ls = 0
            for j, hz in enumerate((1, 8, 64)):
                tg = ((xc[:, hz:] - xc[:, :-hz]) * dsc / hz ** 0.5).clamp(-5, 5)
                ls = ls + torch.nn.functional.smooth_l1_loss(pr[:, :-hz, j], tg)
            loss = loss + a.ssl * ls
        if a.aux > 0:      # 3-class move label: 0 none, 1 up (t0>0), 2 down (t1>0)
            cls = (yy[:, 0] > 0).long() + 2 * (yy[:, 1] > 0).long()
            rw = (a.maskfloor + item[2].to(dev).float())[:, sl].reshape(-1) if item[2] is not None else torch.ones_like(yy[:, 0])
            rw = rw * (torch.arange(sl.start, sl.stop, device=dev) >= WARM).repeat(x.shape[0])
            loss = loss + a.aux * (torch.nn.functional.cross_entropy(oa.reshape(-1, 3), cls, reduction='none') * rw).sum() / rw.sum()
        if td is not None:
            wk = (a.maskfloor + item[2].to(dev).float())[:, sl].reshape(-1, 1) if item[2] is not None else 1.0
            loss = loss + a.td * (wk * (oo - td[:, sl].reshape(-1, 2).clamp(-CLIP, CLIP)) ** 2).mean()
        if tch is not None and a.kd > 0:
            wk = (a.maskfloor + item[2].to(dev).float())[:, sl].reshape(-1, 1) if item[2] is not None else 1.0
            loss = loss + a.kd * (wk * (oo - tch[:, sl].reshape(-1, 2).clamp(-CLIP, CLIP)) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        if a.sam > 0:
            with torch.no_grad():
                if sam_e is not None:
                    for p_, e_ in zip(sam_params, sam_e): p_.sub_(e_)
                gn = torch.sqrt(sum((p_.grad.float() ** 2).sum() for p_ in sam_params if p_.grad is not None)) + 1e-12
                sam_e = [(a.sam * p_.grad / gn) if p_.grad is not None else torch.zeros_like(p_) for p_ in sam_params]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1; tl += loss.item()
        if ema_model is not None:
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()): pe.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
    if b % 20 == 0: print(f'b {b}/{nb} loss {tl / nch:.4f} lr {sched.get_last_lr()[0]:.2e} t {time.time() - t0:.0f}s', flush=True)
    if (b + 1) % max(1, nb // (a.evals or int(max(4, a.epochs * 2)))) == 0 or b == nb - 1:
        e = evaluate(); e['b'] = b; e['t'] = time.time() - t0; hist.append(e); print('EVAL', json.dumps(e), flush=True)
        torch.save(dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist), f'runs/{a.name}_last.pt')
        if e['v1'] > best: best = e['v1']; torch.save(dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist), f'runs/{a.name}.pt')
if ema_model is not None:
    e = evaluate(ema_model); print('EVAL_EMA', json.dumps(e), flush=True)
    torch.save(dict(sd=ema_model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist + [e]), f'runs/{a.name}_ema.pt')
print('DONE best v1', best)
