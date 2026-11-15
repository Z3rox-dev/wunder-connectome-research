"""Stateful-TBPTT GRU training with a metric-matched loss.
Selection is done on valid V1 (scored mask); V2 is only reported."""
import argparse, json, time, threading, queue, numpy as np, torch
from common import *
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--hid', type=int, default=256); ap.add_argument('--layers', type=int, default=2)
ap.add_argument('--cell', default='gru'); ap.add_argument('--proj', type=int, default=0); ap.add_argument('--drop', type=float, default=0.0)
ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--nb', type=int, default=15); ap.add_argument('--fold', default=''); ap.add_argument('--sam', type=float, default=0.0); ap.add_argument('--rw3', type=float, default=1.0); ap.add_argument('--ema', type=float, default=0.0); ap.add_argument('--stdz', type=int, default=0); ap.add_argument('--yclip', type=float, default=0.0); ap.add_argument('--odrop', type=float, default=0.0); ap.add_argument('--innoise', type=float, default=0.0); ap.add_argument('--chunk', type=int, default=2000)
ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--wd', type=float, default=1e-2); ap.add_argument('--mse', type=float, default=0.1)
ap.add_argument('--maskw', default=''); ap.add_argument('--maskfloor', type=float, default=0.1); ap.add_argument('--maskwm', default=''); ap.add_argument('--mirreg', default=''); ap.add_argument('--vscale', type=float, default=0.0); ap.add_argument('--pvscale', type=float, default=1.0)      # --maskwm PREFIX: mask weights of the MIRRORED world (maskmodel2m.py: data/train_PREFIX.npy and data/valid_PREFIX.npy), used for the sequences mirrored by --mirror exact
ap.add_argument('--nodiff', action='store_true'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--teacher', default=''); ap.add_argument('--kd', type=float, default=0.0)
ap.add_argument('--swap2', type=float, default=0.0); ap.add_argument('--swap2reg', default=''); ap.add_argument('--swap2anneal', type=int, default=0); ap.add_argument('--addvalid', default=''); ap.add_argument('--ple', type=int, default=0); ap.add_argument('--knots', type=int, default=16); ap.add_argument('--evals', type=int, default=0); ap.add_argument('--enc', default=''); ap.add_argument('--f32', type=int, default=-1); ap.add_argument('--nseq', type=int, default=0); ap.add_argument('--aux', type=float, default=0.0); ap.add_argument('--ssl', type=float, default=0.0); ap.add_argument('--dist', type=float, default=0.0); ap.add_argument('--slow', default=''); ap.add_argument('--init', default=''); ap.add_argument('--regime', type=float, default=0.0); ap.add_argument('--mirror', default=''); ap.add_argument('--td', type=float, default=0.0); ap.add_argument('--validonly', default=''); ap.add_argument('--shift', type=int, default=0); ap.add_argument('--aug', default=''); ap.add_argument('--swap', type=float, default=0.0); ap.add_argument('--i1aux', type=float, default=0.0); ap.add_argument('--swapw', type=float, default=1.0); ap.add_argument('--flags', type=int, default=0); ap.add_argument('--unmix', type=int, default=0); ap.add_argument('--fdrop', type=float, default=0.0); ap.add_argument('--taps', type=int, default=0); ap.add_argument('--wpow', type=float, default=1.0); ap.add_argument('--center', default=''); ap.add_argument('--zero', default=''); ap.add_argument('--cew', type=float, default=0.0); ap.add_argument('--evt', type=int, default=0); ap.add_argument('--joint', type=int, default=0); ap.add_argument('--nolabel', action='store_true'); ap.add_argument('--headmlp', type=int, default=0); ap.add_argument('--fut', type=float, default=0.0); ap.add_argument('--hind2', default=''); ap.add_argument('--hid1', type=int, default=256); ap.add_argument('--hw', type=float, default=1.0); ap.add_argument('--feedh', type=int, default=1); ap.add_argument('--laghack', type=int, default=0); ap.add_argument('--hind', type=float, default=0.0); ap.add_argument('--occ', type=float, default=0.0); ap.add_argument('--b1', type=float, default=0.9); ap.add_argument('--b2', type=float, default=0.999); ap.add_argument('--pmirror', type=float, default=0.5); ap.add_argument('--chrono', type=float, default=0.0); ap.add_argument('--kdanneal', type=int, default=0); ap.add_argument('--gdiag', type=int, default=0); ap.add_argument('--kdext', type=float, default=0.0); ap.add_argument('--seqw', default=''); ap.add_argument('--seqwpow', type=float, default=1.0); ap.add_argument('--tsoft', default=''); ap.add_argument('--tsw', type=float, default=1.0); ap.add_argument('--mh', type=int, default=1); ap.add_argument('--wcw', type=float, default=1.0); ap.add_argument('--plr', type=int, default=0); ap.add_argument('--hawk', type=int, default=0); ap.add_argument('--look', default=''); ap.add_argument('--rblab', default=''); ap.add_argument('--rba', type=float, default=1.0); ap.add_argument('--vrep', type=int, default=1); ap.add_argument('--qimb', type=int, default=0); ap.add_argument('--hier', type=int, default=0); ap.add_argument('--siam', type=int, default=0); ap.add_argument('--sside', type=int, default=0); ap.add_argument('--hskip', type=int, default=0); ap.add_argument('--reset', type=int, default=0); ap.add_argument('--gmom', type=float, default=0.0); ap.add_argument('--hlg', type=float, default=0.0); ap.add_argument('--kdcorr', type=float, default=0.0); ap.add_argument('--qage', type=int, default=0); ap.add_argument('--senc', type=int, default=0); ap.add_argument('--kdyw', type=float, default=0.0); ap.add_argument('--kdws', default='y'); ap.add_argument('--subset', default=''); ap.add_argument('--vkd', type=float, default=1.0); ap.add_argument('--kdreg', default=''); ap.add_argument('--sx', default=''); ap.add_argument('--jit', type=float, default=0.0); ap.add_argument('--seqcorr', type=float, default=0.0); ap.add_argument('--dclip', type=float, default=5.0); ap.add_argument('--sxev', type=int, default=0); ap.add_argument('--kdc1', type=float, default=1.0); ap.add_argument('--aux4', type=float, default=0.0); ap.add_argument('--auxfs', type=float, default=0.0); ap.add_argument('--fast', type=int, default=0); ap.add_argument('--graph', type=int, default=0); ap.add_argument('--evd', type=int, default=0); ap.add_argument('--swa', type=float, default=0.0); ap.add_argument('--swalr', type=float, default=0.0); ap.add_argument('--period', type=int, default=0); ap.add_argument('--rcond', type=int, default=0)
ap.add_argument('--opt', default='adamw'); ap.add_argument('--amp', type=int, default=1); ap.add_argument('--zdiff', type=int, default=0); ap.add_argument('--curric', type=float, default=0.0); ap.add_argument('--curmode', default='small'); ap.add_argument('--vfloor', type=float, default=-1.0); ap.add_argument('--kdmf', type=float, default=-1.0); ap.add_argument('--kdaux', default=''); ap.add_argument('--kdauxw', type=float, default=1.0); ap.add_argument('--smear', type=float, default=0.0); ap.add_argument('--mixup', type=float, default=0.0); ap.add_argument('--trainp', default=''); ap.add_argument('--qdw', type=float, default=0.0); ap.add_argument('--vgroup', default=''); ap.add_argument('--tw', type=float, default=0.0); ap.add_argument('--twp', type=float, default=0.5)      # market-speed (time-warp) augmentation: drop prob of rows w/o i0 quote change, share of warped sequences
ap.add_argument('--mcond', type=int, default=0); ap.add_argument('--tdkd', type=int, default=0); ap.add_argument('--hzt', default=''); ap.add_argument('--hzg', type=float, default=1.0); ap.add_argument('--hzm', type=float, default=0.0); ap.add_argument('--tdc', type=float, default=0.0); ap.add_argument('--tdm', type=int, default=32); ap.add_argument('--tdb', type=float, default=1.0); ap.add_argument('--tdx', type=int, default=0); ap.add_argument('--dro', type=float, default=0.0); ap.add_argument('--tick', type=int, default=0); ap.add_argument('--crps', type=float, default=0.0); ap.add_argument('--vrepsl', default=''); ap.add_argument('--dann', type=float, default=0.0); ap.add_argument('--lablarge', type=float, default=1.0); ap.add_argument('--winset', default=''); ap.add_argument('--winmode', default='rand'); ap.add_argument('--compile', type=int, default=0); ap.add_argument('--win', type=int, default=0); ap.add_argument('--burn', type=int, default=300); ap.add_argument('--wbs', type=int, default=64)      # random-window training: window rows, no-loss burn-in rows, windows per step
a = ap.parse_args()
QW_SPEC = [(int(t.split(':')[0]), float(t.split(':')[1])) for t in os.environ.get('WL_QW', '').split(',') if t]
if QW_SPEC: print('FB quiet weights', QW_SPEC, flush=True)
if a.graph: a.fast = 1      # --graph implies the fast path
torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cudnn.benchmark = True
dev = 'cuda'
X, Y = load('train'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
sp = splits(); fit = sp['fit']
if a.nseq: fit = fit[:a.nseq]
if a.subset: fit = np.sort(np.load(a.subset)); print('subset', a.subset, len(fit))      # explicit training-sequence subset (period-shift proxy)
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
A4T = np.load(D + 'train_aux4.npy', mmap_mode='r') if a.aux4 > 0 else None; A4V = np.load(D + 'valid_aux4.npy', mmap_mode='r') if a.aux4 > 0 else None      # --aux4: directions of the next 4 i0 quote changes (make_aux4.py)
KDA = [n for n in a.kdaux.split(',') if n]      # --kdaux 'ETA,ETB': Hydra-style auxiliary heads, one per teacher subset (training only; inference output unchanged)
AUXT = [np.load(f'/dev/shm/train_tch{n}.npy', mmap_mode='r') for n in KDA]; AUXV = [np.load(f'/dev/shm/valid_tch{n}.npy', mmap_mode='r') for n in KDA]
LTC_T = np.load(D + 'lt_cluster_train.npy') if (a.kdc1 != 1.0 or a.dro > 0) else None; LTC_V = np.load(D + 'lt_cluster_valid.npy') if (a.kdc1 != 1.0 or a.dro > 0) else None
VUNIT = np.load(D + 'valid_unit.npy'); KDREG = np.array([float(v) for v in a.kdreg.split(',')], np.float32) if a.kdreg else None; UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32); DROQ = np.ones(5)
SEQW = None
if a.seqw:
    SEQW = np.load(a.seqw); SEQW = SEQW / (SEQW[fit] ** a.seqwpow).mean() ** (1 / a.seqwpow)    # mean (powered) weight 1 over the fit set
SW2 = None
if a.swap2 > 0:      # --swap2 p: role swap v2 (swap2/build*.py): with prob p a train (and valid) sequence is shown from the SECOND instrument's side: [i1, i0, a0..a4, rebuilt a5/a6, a7], labeler pseudo-labels, P(scored) of the swapped view as weight
    SW2 = {k: (np.load(D + f'train_{k}.npy', mmap_mode='r'), np.load(D + f'valid_{k}.npy', mmap_mode='r')) for k in ('swa', 'swy', 'swpm')}
W = np.load(a.maskw, mmap_mode='r') if a.maskw else None          # (N,L) float16 predicted P(scored) for train
WM = np.load(D + f'train_{a.maskwm}.npy', mmap_mode='r') if a.maskwm else None; VWM = np.load(D + f'valid_{a.maskwm}.npy', mmap_mode='r') if a.maskwm else None
T = np.load(a.teacher, mmap_mode='r') if a.teacher else None
VT = np.load(a.teacher.replace('train_', 'valid_'), mmap_mode='r') if a.teacher else None      # (N,L,2) float16 teacher preds for train
TS = np.load(a.tsoft, mmap_mode='r') if a.tsoft else None
RB = np.load(a.rblab, mmap_mode='r') if a.rblab else None; _rbv = a.rblab.replace('train_', 'valid_') if a.rblab else ''
RBV = np.load(_rbv, mmap_mode='r') if (a.rblab and _rbv != a.rblab and os.path.exists(_rbv)) else None      # valid-sequence RB targets (rb_predict_valid.py); without them batches containing valid sequences fall back to raw labels       # (N,L,2) cross-fitted lookahead-model predictions (Rao-Blackwellised labels)       # (N,L,2,nb) teacher bin distributions for soft distillation
st = np.load(D + 'dstd.npy') if False else None
# diff scale from a sample
s = np.asarray(X[fit[:64]]).astype(np.float32); dstd = np.diff(s, axis=1).reshape(-1, NF).std(0); dscale = 1.0 / np.maximum(dstd, 1e-3)
torch.manual_seed(a.seed)
if not a.amp: torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False      # --amp 0: pure fp32 training (no bf16 autocast, no TF32)
model = Net(dscale, a.hid, a.layers, not a.nodiff, a.drop, a.cell, a.proj, 2 + (3 if a.aux > 0 else 0), a.ple, a.knots, a.enc, a.nb if a.dist > 0 else 0, a.slow, a.hind2, a.hid1, a.feedh, a.headmlp, a.flags, a.unmix, a.fdrop, a.taps, a.evt, a.joint, a.center, a.zero, stdz=a.stdz, mh=a.mh, plr=a.plr, hawk=a.hawk, qimb=a.qimb, qage=a.qage, senc=a.senc, reset=a.reset, hskip=a.hskip, sside=a.sside, siam=a.siam, hier=a.hier, sx=a.sx, dclip=a.dclip, sxev=a.sxev, evd=a.evd, period=a.period, zdiff=a.zdiff, rcond=a.rcond, mcond=a.mcond, tick=a.tick, hz=(len(a.hzt.split(',')) + 1 if a.hzt else 0)).to(dev)
if a.chrono > 0:      # chrono init (Tallec & Ollivier 2018): GRU update-gate bias = log(T-1), T ~ U(1, chrono) -> memories spread over 1..chrono rows
    with torch.no_grad():
        for mn, mod in model.named_modules():
            if isinstance(mod, torch.nn.GRU):
                Hh = mod.hidden_size
                for l in range(mod.num_layers):
                    getattr(mod, f'bias_ih_l{l}')[Hh:2 * Hh] = torch.log(torch.empty(Hh, device=dev).uniform_(1, a.chrono - 1)); getattr(mod, f'bias_hh_l{l}')[Hh:2 * Hh] = 0.0
                print('chrono init', mn, flush=True)
model.odrop = a.odrop; model.innoise = a.innoise; model.jit = a.jit; MIXR = np.random.RandomState(a.seed + 7)
if a.period: model.pflag = torch.ones(a.bs, 1, 1, device=dev)      # --period 1: per-sequence period flag (train 0, valid 1), refreshed in place every batch
if a.tick: model.tick_r = torch.zeros(a.bs, dtype=torch.long, device=dev)
if a.mcond: model.mir_f = torch.zeros(a.bs, device=dev); model.mir_rg = torch.zeros(a.bs, dtype=torch.long, device=dev)      # --mcond 1: mirror-domain flag and regime of each sequence, refreshed in place every batch (CUDA-graph safe, like tick_r)
if a.compile: model.forward = torch.compile(model.forward)      # --compile 1: fuse the many small kernels of the small recurrent net (module object and state_dict keys unchanged)
if a.stdz:
    sx = s.reshape(-1, NF); model.feat.xmu.copy_(torch.as_tensor(sx.mean(0))); model.feat.xsd.copy_(torch.as_tensor(np.maximum(sx.std(0), 1e-3)))
    print('stdz: smallest column std', np.round(np.sort(sx.std(0))[:5], 4), flush=True)
    if a.stdz == 2:
        zq = np.clip((sx - sx.mean(0)) / np.maximum(sx.std(0), 1e-3), -10, 10)
        model.feat.qk.copy_(torch.as_tensor(np.quantile(zq, np.linspace(0.05, 0.95, 8), axis=0).T.astype(np.float32)))
_init_sd = torch.load(a.init, weights_only=False)['sd'] if a.init else None
edges = torch.tensor(EDGES if a.nb == 15 else [(k + 0.5) * 4.0 / (a.nb - 1) for k in range(-(a.nb // 2), a.nb // 2)], device=dev)      # nb=33: one bin per 0.125 step
edges15 = torch.tensor(EDGES, device=dev, dtype=torch.float32)
if a.tick:      # --tick 1: clamped y/unit; --tick 2: unclipped y/unit for CE bins, clipped y for m1r/m0r readout; --tick 3: price-space edges (EDGES) + per-regime m1r/m0r support mask & centers; --tick 4: non-truncating 25-bin tick edges; --tick 5: dual-grid (15 price + 25 tick); --tick 6: dual-grid + ordinal CRPS/RPS loss
    assert a.dist > 0 and a.kdreg
    if (a.tick == 4 and a.nb == 25) or a.tick in (5, 6):
        edges = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device=dev, dtype=torch.float32)
    elif a.tick not in (3, 7):
        edges = torch.tensor([k + 0.5 for k in range(-(a.nb // 2), a.nb // 2)], device=dev, dtype=torch.float32)
    if not hasattr(model, 'm1r'):
        model.register_buffer('m1r', torch.zeros(4, 2, a.nb, device=dev)); model.register_buffer('m0r', torch.ones(4, 2, a.nb, device=dev))
if _init_sd is not None: model.load_state_dict(_init_sd, strict=False)
if a.tick:
    if _init_sd is None or 'm1r' not in _init_sd or a.tick in (4, 5, 6):
        _u = np.load(D + 'train_unit.npy'); _r = np.argmin(np.abs(_u[:, None] - UNITS[None]), 1); mid_ = a.nb // 2
        for r_ in range(4):
            sel_ = fit[_r[fit] == r_][:300]
            yr_ = torch.from_numpy(np.asarray(Y[sel_][:, WARM:])).to(dev).float().reshape(-1, 2)
            ys_ = yr_.clamp(-CLIP, CLIP)
            if a.tick in (5, 6):
                w15_ = [0.65, 0.50, 0.40, 0.45][r_]
                yt25_ = ys_ / float(UNITS[r_])
                for k in range(2):
                    b1 = torch.bucketize(ys_[:, k].contiguous(), edges15); c1 = torch.bincount(b1, minlength=15).float().clamp_min(1)
                    m11 = torch.bincount(b1, weights=(ys_[:, k].abs() * ys_[:, k]).double(), minlength=15).float() / c1
                    mz1 = torch.bincount(b1, weights=ys_[:, k].abs().double(), minlength=15).float() / c1
                    b2 = torch.bucketize(yt25_[:, k].contiguous(), edges); c2 = torch.bincount(b2, minlength=25).float().clamp_min(1)
                    m12 = torch.bincount(b2, weights=(ys_[:, k].abs() * ys_[:, k]).double(), minlength=25).float() / c2
                    mz2 = torch.bincount(b2, weights=ys_[:, k].abs().double(), minlength=25).float() / c2
                    model.m1r[r_, k, :15] = m11 * w15_; model.m0r[r_, k, :15] = torch.where(mz1 > 0, mz1, torch.full_like(mz1, 1e-3))
                    model.m1r[r_, k, 15:] = m12 * (1.0 - w15_); model.m0r[r_, k, 15:] = torch.where(mz2 > 0, mz2, torch.full_like(mz2, 1e-3))
                continue
            yt_ = ys_ if a.tick in (3, 7) else (yr_ if a.tick == 2 else ys_) / float(UNITS[r_])
            for k in range(2):
                b = torch.bucketize(yt_[:, k].contiguous(), edges); cnt = torch.bincount(b, minlength=a.nb).float().clamp_min(1)
                m1_ = torch.bincount(b, weights=(ys_[:, k].abs() * ys_[:, k]).double(), minlength=a.nb).float() / cnt
                mz = torch.bincount(b, weights=ys_[:, k].abs().double(), minlength=a.nb).float() / cnt
                if a.tick == 2:
                    val_ = torch.clamp((torch.arange(a.nb, device=dev, dtype=torch.float32) - mid_) * float(UNITS[r_]), -CLIP, CLIP)
                    m1_ = torch.where(mz > 0, m1_, val_.abs() * val_)
                    mz = torch.where(mz > 0, mz, torch.where(val_.abs() > 0, val_.abs(), torch.full_like(mz, 1e-3)))
                else:
                    mz = torch.where(mz > 0, mz, torch.full_like(mz, 1e-3))
                model.m1r[r_, k] = m1_; model.m0r[r_, k] = mz
        print('tick m1r r3', model.m1r[3].cpu().numpy().round(2), flush=True)
    if a.tick == 7:
        _sw = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy').astype(np.float32)
        model.sw.copy_(torch.from_numpy(_sw).to(dev))
        _tx = np.load(D + 'train_x.npy', mmap_mode='r'); _ty = np.load(D + 'train_y.npy', mmap_mode='r')
        _tu = np.load(D + 'train_unit.npy'); _tr = np.argmin(np.abs(_tu[:, None] - UNITS[None]), 1)
        for r_ in range(4):
            for s_ in range(4):
                model.m1rs[r_, s_] = model.m1r[r_]; model.m0rs[r_, s_] = model.m0r[r_]
            if r_ in (0, 2):
                sel_ = np.where(_tr == r_)[0][:800]
                x_ = np.asarray(_tx[sel_, WARM:, :22], dtype=np.float32)
                st_ = torch.from_numpy(np.clip(np.rint(x_ @ _sw[r_, :22] + _sw[r_, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)).to(dev)
                ys_ = torch.from_numpy(np.asarray(_ty[sel_, WARM:])).to(dev).float().reshape(-1, 2).clamp(-CLIP, CLIP)
                for s_ in range(4):
                    ms_ = (st_ == s_)
                    if ms_.sum() < 100: continue
                    for k in range(2):
                        b = torch.bucketize(ys_[ms_, k].contiguous(), edges); cnt = torch.bincount(b, minlength=a.nb).float().clamp_min(1)
                        m1_ = torch.bincount(b, weights=(ys_[ms_, k].abs() * ys_[ms_, k]).double(), minlength=a.nb).float() / cnt
                        mz_ = torch.bincount(b, weights=ys_[ms_, k].abs().double(), minlength=a.nb).float() / cnt
                        model.m1rs[r_, s_, k] = m1_; model.m0rs[r_, s_, k] = torch.where(mz_ > 0, mz_, torch.full_like(mz_, 1e-3))
elif a.dist > 0 and not a.init:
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
class _GradRev(torch.autograd.Function):      # gradient reversal: identity forward, -grad backward
    @staticmethod
    def forward(ctx, x): return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -g
dann_head = torch.nn.Sequential(torch.nn.Linear(a.hid, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(dev) if a.dann > 0 else None   # --dann: period classifier (train=0 / valid=1)
auxfs_head = torch.nn.Linear(a.hid, 6).to(dev) if a.auxfs > 0 else None   # forward-sum aux (Jane Street 8th): mean of clipped t0/t1 over the next 10/50/200 rows (training only)
aux4_head = torch.nn.Linear(a.hid, 4).to(dev) if a.aux4 > 0 else None   # multi-horizon aux: P(up) of each of the next 4 i0 price changes (training only)
occ_head = torch.nn.Linear(a.hid, 5).to(dev) if a.occ > 0 else None   # occurrence/intensity aux: time to next i0 quote change, #changes in next 20/100/500 rows, change-now     # self-supervised: predict future feature moves (training only)
dsc = torch.as_tensor(dscale, device=dev)
print(a, sum(p.numel() for p in model.parameters()), flush=True)
_va = {'': np.zeros(0, int), 'v1': sp['v1'], 'v2': sp['v2'], 'all': np.arange(1873), 'v1a': sp['v1'][0::2], 'v1b': sp['v1'][1::2]}[a.addvalid]      # v1a/v1b: halves of V1 (clean cross-fit judge)
if a.regime: _va = _va[np.abs(np.load(D + 'valid_unit.npy')[_va] - a.regime) < 0.03]; print('regime valid subset', len(_va))
if a.vgroup: _vu = np.load(D + 'valid_unit.npy')[_va]; _va = _va[(np.abs(_vu - 0.657) < 0.03) == (a.vgroup == 'large')]; print('valid group', a.vgroup, len(_va))      # --vgroup small|large: added valid sequences of that tick group only      # --regime also filters the added valid sequences
nb = int((len(fit) + len(_va)) / a.bs * a.epochs) if not a.validonly else int((1873 if a.validonly == 'all' else 936) / a.bs * a.epochs); nch = L // a.chunk; total = nb * nch
if a.win:      # --win W: every step = a.wbs windows of W rows from random sequences / random starts, zero initial state, same total rows as the default run
    nb = int(nb * a.bs * L / (a.wbs * a.win)); a.chunk = max([a.win] + [int(v) for v in a.winset.split(',') if v]); nch = 1; total = nb; print('random-window training: steps', nb, 'windows/step', a.wbs, 'rows', a.win, 'burn', a.burn, flush=True)
GM = {}
if a.trainp:      # --trainp 'pre1,pre2': SURGICAL fine-tuning (Lee et al. 2023) - only parameters whose names start with these prefixes are trained
    for n_, p_ in model.named_parameters(): p_.requires_grad_(any(n_.startswith(v) for v in a.trainp.split(',')))
    print('trainp: training', sum(p_.numel() for p_ in model.parameters() if p_.requires_grad), 'of', sum(p_.numel() for p_ in model.parameters()), 'parameters', flush=True)
AUXH = torch.nn.Linear(a.hid, 2 * len(KDA)).to(dev) if KDA else None
opt = torch.optim.AdamW((list(hind_head.parameters()) if a.hind > 0 else []) + (list(i1_head.parameters()) if a.i1aux > 0 else []) + (list(fut_head.parameters()) if a.fut > 0 else []) + list(model.parameters()) + (list(AUXH.parameters()) if AUXH is not None else []) + (list(ssl_head.parameters()) if ssl_head is not None else []) + (list(occ_head.parameters()) if occ_head is not None else []) + (list(aux4_head.parameters()) if aux4_head is not None else []) + (list(auxfs_head.parameters()) if auxfs_head is not None else []) + (list(dann_head.parameters()) if dann_head is not None else []), lr=a.lr, weight_decay=a.wd, betas=(a.b1, a.b2), fused=bool(a.fast))      # --fast 1: single fused AdamW kernel (same update)
if a.opt == 'lion':      # --opt lion (Chen et al. 2023): sign of an interpolated momentum, decoupled weight decay; use ~1/3 of the AdamW lr and ~3-10x the weight decay
    class Lion(torch.optim.Optimizer):
        def __init__(self, params, lr, betas=(0.9, 0.99), weight_decay=0.0): super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        @torch.no_grad()
        def step(self, closure=None):
            for g in self.param_groups:
                b1, b2 = g['betas']
                for p_ in g['params']:
                    if p_.grad is None: continue
                    st = self.state[p_]
                    if 'm' not in st: st['m'] = torch.zeros_like(p_)
                    m_ = st['m']; p_.mul_(1 - g['lr'] * g['weight_decay']); p_.add_(torch.sign(b1 * m_ + (1 - b1) * p_.grad), alpha=-g['lr']); m_.mul_(b2).add_(p_.grad, alpha=1 - b2)
    opt = Lion([q_ for g_ in opt.param_groups for q_ in g_['params']], lr=a.lr, betas=(a.b1, 0.99), weight_decay=a.wd)
if a.opt == 'sfadamw':      # --opt sfadamw: schedule-free AdamW (Defazio et al. 2024): no LR schedule, evaluation/checkpoints use the averaged iterate (opt.eval())
    import schedulefree
    opt = schedulefree.AdamWScheduleFree([q_ for g_ in opt.param_groups for q_ in g_['params']], lr=a.lr, weight_decay=a.wd, betas=(a.b1, a.b2), warmup_steps=int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    opt.train()
else:
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05, anneal_strategy='cos', final_div_factor=50)
def _ce_std(lg, yy, edges): return sum(torch.nn.functional.cross_entropy(lg[:, k], torch.bucketize(yy[:, k].contiguous(), edges), reduction='none') for k in range(2))
_wcl = torch.compile(wcorr_loss) if a.fast else wcorr_loss; _cel = torch.compile(_ce_std) if a.fast else _ce_std      # --fast 1: fused loss kernels (same math)
if a.fast: FASTSCAN[0] = True; print('fast: fused AdamW, compiled losses, Triton minGRU scan, no per-chunk sync', flush=True)

vadd = _va   # valid sequences used for training (true mask as weight)
if a.vrepsl:      # --vrepsl S,L: valid repeats per tick group (small ticks S times, large tick L times) instead of --vrep
    _vs = VUNIT[vadd] if len(vadd) else np.zeros(0); _ks, _kl = [int(v) for v in a.vrepsl.split(',')]
    pool = np.concatenate([fit] + [-1 - vadd[np.abs(_vs - 0.657) >= 0.03]] * _ks + [-1 - vadd[np.abs(_vs - 0.657) < 0.03]] * _kl)
else: pool = np.concatenate([fit] + [-1 - vadd] * a.vrep)      # --vrep: valid sequences repeated k times in the sampling pool (step count unchanged)
if a.validonly: pool = -1 - (np.arange(1873) if a.validonly == 'all' else sp['v1']); VPM = np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')     # 'all': every valid sequence (final fine-tune on the most recent period)                                             # negative ids = valid rows
def producer_win(q):      # --win: random windows; loss-free burn-in rows (and the warm-up when the window starts at row 0) get maskfloor + w = 0
    r = np.random.RandomState(a.seed); order = []
    WS = [int(v) for v in a.winset.split(',') if v] or [a.win]
    for bi in range(nb):
        win = WS[r.randint(len(WS))] if a.winmode == 'rand' else WS[min(len(WS) - 1, bi * len(WS) // nb)]; nw = max(1, int(round(a.wbs * a.win / win)))
        if len(order) < nw: order = list(r.permutation(pool))
        ids = order[:nw]; order = order[nw:]; st = r.randint(0, L - win + 1, len(ids)); st[r.rand(len(ids)) < 0.05] = 0
        xs, ys, ws, ts, us = [], [], [], [], []
        for i, s in zip(ids, st):
            src = (X, Y, W, T, UNIT, i) if i >= 0 else (VX, VY, VM, VT, VUNIT, -1 - i); j = src[5]; sl = slice(s, s + win)
            xs.append(np.asarray(src[0][j, sl])); ys.append(np.asarray(src[1][j, sl]))
            wj = np.asarray(src[2][j, sl]).astype(np.float32) if src[2] is not None else np.zeros(win, np.float32)
            wj[:max(a.burn if s > 0 else 0, WARM - s)] = -a.maskfloor; ws.append(wj)
            if src[3] is not None: ts.append(np.asarray(src[3][j, sl]))
            us.append(src[4][j])
        item = [torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ws)), torch.from_numpy(np.stack(ts)) if ts else None, None, None, len(ids),
                np.array(us, np.float32) if a.kdreg else None, None, None]
        q.put(item)
    q.put(None)
def producer(q):
    r = np.random.RandomState(a.seed); order = []; cur_ids = None; rsw = np.random.RandomState(a.seed + 777)
    for step_ in range(nb):
        if a.curric > 0 and step_ < a.curric * nb:      # --curric f: CURRICULUM - during the first f of the steps draw only from one tick group ('small' = non-large ticks; 'large' = large tick only)
            if cur_ids is None:
                isl = np.array([i >= 0 and abs(UNIT[i] - 0.657) < 0.03 for i in pool]); cur_ids = np.asarray(pool)[(~isl) if a.curmode == 'small' else isl]
            idx = np.sort(r.choice(cur_ids, a.bs, replace=False))
        else:
            if len(order) < a.bs: order = list(r.permutation(pool))
            idx = np.sort(order[:a.bs]); order = order[a.bs:]
        ti = idx[idx >= 0]; vi = np.sort(-1 - idx[idx < 0])
        xs = [np.asarray(X[ti])] if len(ti) else []; ys = [np.asarray(Y[ti])] if len(ti) else []; ws = ([np.asarray(W[ti]).astype(np.float32)] if len(ti) else []) if W is not None else None
        if ws is not None and a.seqw and len(ti):     # --seqw: per-sequence importance weights (domain adaptation); every use is maskfloor + w, so scale that sum
            sw = (SEQW[ti] ** a.seqwpow).astype(np.float32)[:, None]; ws[0] = (a.maskfloor + ws[0]) * sw - a.maskfloor
        if ws is not None and a.rw3 != 1.0 and len(ti): ws[0] = ws[0] * np.where(np.abs(UNIT[ti] - 0.657) < 0.03, a.rw3, 1.0)[:, None].astype(np.float32)     # up-weight large-tick sequences
        if len(vi):
            xs.append(np.asarray(VX[vi])); ys.append(np.asarray(VY[vi]))
            if ws is not None: ws.append(np.asarray(VM[vi]).astype(np.float32) if a.validonly in ('', 'true', 'all') else (np.asarray(VPM[vi]).astype(np.float32) if a.validonly == 'pred' else np.ones((len(vi), L), np.float32)))
        swp = []
        if SW2 is not None:
            for part, ids_ in enumerate((ti, vi)):
                if not len(ids_): continue
                pi = part if len(ti) else 0      # index of this part in xs/ys/ws
                ok_ = np.ones(len(ids_), bool) if not a.swap2reg else np.isin(np.argmin(np.abs((UNIT if part == 0 else VUNIT)[ids_][:, None] - UNITS[None]), 1), [int(v) for v in a.swap2reg.split(',')])      # --swap2reg 0,1,2: only these regimes are swapped
                draw = rsw.rand(len(ids_)) < a.swap2 * ((1.0 - step_ / nb) if a.swap2anneal else 1.0)      # --swap2anneal 1: swap share decays linearly to 0 (curriculum: last steps pure i0)
                sel = np.nonzero(draw & ok_)[0]
                if ws is not None and (draw & ~ok_).any(): ws[pi][np.nonzero(draw & ~ok_)[0]] = -a.maskfloor      # non-swapped regimes: same draw -> zero weight, so their exposure stays ~8 epochs as in the control
                if not len(sel): continue
                src = ids_[sel]; xx = xs[pi][sel]; aa = np.asarray(SW2['swa'][part][src])
                xs[pi][sel] = np.concatenate([xx[..., 52:104], xx[..., 0:52], xx[..., 104:109], aa, xx[..., 111:112]], -1)
                ys[pi][sel] = np.asarray(SW2['swy'][part][src]).astype(ys[pi].dtype)
                if ws is not None: ws[pi][sel] = np.asarray(SW2['swpm'][part][src]).astype(np.float32)
                swp.append((pi, sel, src, part))
        item = [torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))]
        item.append(torch.from_numpy(np.concatenate(ws)) if ws is not None else None)
        if a.fast and not a.graph and os.environ.get('CX_NOPIN', '0') != '1': item = [v.pin_memory() for v in item]      # never in graph mode: a cudaHostAlloc from this thread can invalidate a capture      # --fast: page-locked batches -> asynchronous host-to-GPU copies
        if T is not None:
            ts = [np.asarray(T[ti])] + ([np.asarray(VT[vi])] if len(vi) else [])
            for pi, sel, src, part in swp: ts[pi][sel] = np.asarray(SW2['swy'][part][src]).astype(ts[pi].dtype)      # teacher slot = pseudo-labels on swapped rows
            item.append(torch.from_numpy(np.concatenate(ts)))
        else: item.append(None)
        item.append(torch.from_numpy(np.asarray(TS[ti]).astype(np.float16)) if TS is not None and len(ti) and not len(vi) else None)
        if RB is not None and RBV is not None: item.append(torch.from_numpy(np.concatenate(([np.asarray(RB[ti])] if len(ti) else []) + ([np.asarray(RBV[vi])] if len(vi) else [])).astype(np.float32)))
        else: item.append(torch.from_numpy(np.asarray(RB[ti]).astype(np.float32)) if RB is not None and len(ti) and not len(vi) else None)
        item.append(len(ti))          # number of train sequences at the head of the batch (the rest are valid sequences)
        item.append(np.concatenate([UNIT[ti], VUNIT[vi]]).astype(np.float32) if (a.kdreg or QTD[0]) else None)      # per-sequence tick unit (for --kdreg)
        item.append(np.concatenate([LTC_T[ti], LTC_V[vi]]) if (a.kdc1 != 1.0 or a.dro > 0) else None)      # per-sequence large-tick sub-market (for --kdc1)
        item.append(torch.from_numpy(np.concatenate(([np.asarray(A4T[ti])] if len(ti) else []) + ([np.asarray(A4V[vi])] if len(vi) else []))) if a.aux4 > 0 else None)      # aux4 targets (B,L,4) int8
        item.append(torch.from_numpy(np.concatenate([np.concatenate(([np.asarray(AUXT[k][ti])] if len(ti) else []) + ([np.asarray(AUXV[k][vi])] if len(vi) else [])) for k in range(len(KDA))], -1)) if KDA else None)      # item[10]: aux teacher targets (B,L,2K)
        if a.tw > 0:      # --tw p: label-preserving market-speed augmentation: drop a share p of the rows WITHOUT an i0 quote change (targets only change at
            for j in range(item[0].shape[0]):      # quote-change rows, which are all kept), so the sequence looks like a slower / coarser feed; tail padded with zero weight
                if r.rand() >= a.twp: continue
                keep = (item[0][j, :, 110].float() < -5).numpy() | (r.rand(L) >= a.tw); keep[:WARM + 1] = True
                ix = np.nonzero(keep)[0]; n = len(ix); ixt = torch.from_numpy(np.concatenate([ix, np.full(L - n, ix[-1])]))
                for k in (0, 1, 3, 4, 5, 9):
                    if len(item) > k and isinstance(item[k], torch.Tensor): item[k][j] = item[k][j][ixt]
                if item[2] is not None: item[2][j] = item[2][j][ixt]; item[2][j, n:] = -a.maskfloor      # maskfloor + w = 0 on padded rows (all losses)
        if WM is not None: item.append(torch.from_numpy(np.concatenate(([np.asarray(WM[ti]).astype(np.float32)] if len(ti) else []) + ([np.asarray(VWM[vi]).astype(np.float32)] if len(vi) else []))))      # ALWAYS the last element (mirror hook)
        q.put(item)
    q.put(None)
q = queue.Queue(6); threading.Thread(target=producer_win if a.win else producer, args=(q,), daemon=True).start()

import common
for j, nm in enumerate([v for v in a.aug.split(',') if v]):
    ck_ = torch.load(f'runs/{nm}.pt', weights_only=False); m_ = Net(ck_['dscale'], **ck_['cfg']).to(dev); m_.load_state_dict(ck_['sd']); m_.eval()
    common.AUG.append((m_, [[111, 103], [102, 101], [100, 99]][j]))
if a.laghack: common.LAGHACK[0] = a.laghack; common.LAGHACK[1] = VY
if a.look:      # 'k:lo-hi,lo-hi' information probe (non-causal, diagnostic only)
    k_, gs_ = a.look.split(':'); common.LOOK[0] = int(k_); common.LOOK[1] = sum([list(range(int(g.split('-')[0]), int(g.split('-')[1]))) for g in gs_.split(',')], [])
def evaluate(mdl=None):
    mdl = model if mdl is None else mdl
    out = {}
    for k in ('v1', 'v2'):
        idx = sp[k]; P = predict(mdl, VX, idx, bs=int(os.environ.get('CX_EVAL_BS', '64')), ridx=(np.argmin(np.abs(VUNIT[idx][:, None] - UNITS[None]), 1) if a.tick else None), amp=bool(a.amp)); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])
        if a.shift: y = np.concatenate([np.zeros_like(y[:, :a.shift]), y[:, :-a.shift]], 1); m = np.concatenate([np.zeros_like(m[:, :a.shift]), m[:, :-a.shift]], 1)
        out[k] = score(y, P, m)[0]; out[k + '_t'] = [round(v, 4) for v in score(y, P, m)[1]]; out[k + '_all'] = score(y, P)[0]
    if os.environ.get('CX_EVAL_BS'): torch.cuda.empty_cache()      # CX_EVAL_BS=16: small eval batches + release the cached blocks (3 jobs per GPU ran out of memory at eval time)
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
MIR = None
if a.mirror == 'exact':      # 11-10: exact bid/ask mirror through the decoders (cx/mirror.py: decode -> swap sides -> re-encode); needs the regime of each sequence
    from mirror import MirrorT; MIR = MirrorT().to(dev)
elif a.mirror: MIR = torch.load(a.mirror)
if MIR is not None and a.mirror != 'exact': MIR = (MIR['M'].to(dev), MIR['bias'].to(dev))
MREG = None; VSC = None
if a.vscale > 1.0:
    from mirror import MirrorT; VSC = MIR if a.mirror == 'exact' else MirrorT().to(dev)
if a.mirreg: MREG = torch.zeros(4, dtype=torch.bool, device=dev); MREG[[int(v) for v in a.mirreg.split(',')]] = True
GS = None
if a.graph:     # --graph 1: whole-step CUDA graphs (forward + losses + backward + grad clipping captured once per chunk type, replayed);
    # the optimizer and LR/momentum schedule stay eager (unchanged). Removes the per-kernel CPU launch cost that dominates on slower CPUs.
    _bad = [k for k, v in dict(gmom=a.gmom, seqcorr=a.seqcorr, nolabel=a.nolabel, i1aux=a.i1aux, fut=a.fut, hind=a.hind, occ=a.occ, aux=a.aux, ssl=a.ssl, td=a.td, sam=a.sam,
            ema=a.ema, tsoft=a.tsoft, kdext=a.kdext, kdyw=a.kdyw, kdcorr=a.kdcorr, kdanneal=a.kdanneal, hlg=a.hlg, joint=a.joint, cew=a.cew, swap=a.swap, mirror=(a.mirror if a.mirror != 'exact' else ''),      # the exact mirror only rewrites the batch tensors before the captured step
            laghack=a.laghack, mixup=a.mixup, smear=a.smear, kdaux=a.kdaux, shift=a.shift, win=a.win, aux4=a.aux4, auxfs=a.auxfs, tw=a.tw, reset=a.reset, evt=a.evt, dann=a.dann, aug=a.aug, gdiag=a.gdiag,
            odrop=a.odrop, innoise=a.innoise, jit=a.jit, fdrop=a.fdrop, rcond=a.rcond).items() if v] + [k for k, v in dict(vkd=a.vkd, lablarge=a.lablarge, kdc1=a.kdc1).items() if v != 1.0]
    assert not _bad and a.dist > 0 and L % a.chunk == 0, f'--graph does not support: {_bad}'
    _tmap = torch.utils._pytree.tree_map

    class GraphStep:
        def __init__(s): s.ok = False

        def _load(s, c, F):
            sl = slice(c * a.chunk, (c + 1) * a.chunk)
            s.sx.copy_(F['x'][:, sl]); s.sy.copy_(F['y'][:, sl]); s.syt.copy_(F['yt'][:, sl]); s.sw.copy_(F['w'][:, sl]); s.srw.copy_(F['rw'][:, sl].reshape(-1))
            if s.kd: s.stt.copy_(F['tt'][:, sl]); s.swk.copy_(F['wk'][:, sl].reshape(-1, 1))

        def _body(s, first):      # same losses as the eager loop for the supported recipes (label: wcorr + mse on yt, CE on y; student: + KD)
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):
                o, ns = model(s.sx, None if first else s.state)
            ns = detach(ns); o = o.float(); oa = o[..., 2:]; oo = o[..., :2].reshape(-1, 2)
            yy = s.sy.reshape(-1, 2); yt = s.syt.reshape(-1, 2); ww = s.sw.reshape(-1, 2)
            srw_ = s.srw
            hzl_ = None
            if a.hzt:      # --hzt 't1,t2' (11-10): hazard-mixture head (common.Net hz). Bucket h of a row = number of thresholds exceeded by its rows-to-next-i0-quote-change (observed only in training);
                # complete-data likelihood = CE(component h, y) + hzg * CE(gate, h); rows whose wait runs past the chunk end are used only when the last bucket is already certain. --hzm: weight of the marginal CE of the mixture.
                B_, C_ = s.sx.shape[:2]; nb2_ = 2 * a.nb; H_ = len(HZT) + 1; lgc_ = oa[..., nb2_:nb2_ + H_ * nb2_].reshape(B_, C_, H_, 2, a.nb); gl_ = oa[..., nb2_ + H_ * nb2_:]; oa = oa[..., :nb2_]
                evh_ = s.sx[..., 110] < -5; arh_ = torch.arange(C_, device=dev)[None].expand(B_, C_)
                nxh_ = torch.flip(torch.cummin(torch.flip(torch.where(evh_, arh_, torch.full_like(arh_, 10 * C_)), [1]), 1)[0], [1]); nxh_ = torch.cat([nxh_[:, 1:], torch.full_like(nxh_[:, :1], 10 * C_)], 1)
                tnh_ = nxh_ - arh_; hb_ = sum((tnh_ > th_).long() for th_ in HZT); known_ = ((nxh_ < 10 * C_) | (C_ - 1 - arh_ >= HZT[-1])).float().reshape(-1)
                lgh_ = torch.gather(lgc_, 2, hb_[..., None, None, None].expand(B_, C_, 1, 2, a.nb)).squeeze(2).reshape(-1, 2, a.nb)
                rhoh_ = torch.where(hb_ == H_ - 1, torch.full((), a.tdb, device=dev), torch.ones((), device=dev)).reshape(-1)      # --tdb beta with --hzt: label losses of the FAR bucket x beta (TDCb: the near-change expert gains +.019 in r3<20 when far rows weigh less); the gate keeps full weight
                hzl_ = ((rhoh_ * _cel(lgh_, yy, edges) + a.hzg * torch.nn.functional.cross_entropy(gl_.reshape(-1, H_), hb_.reshape(-1), reduction='none')) * s.srw * known_).sum() / s.srw.sum()
                if a.tdb != 1.0: ww = ww * rhoh_[:, None]; srw_ = s.srw * rhoh_
            if a.tdc > 0 or (a.tdb != 1.0 and not a.hzt):      # --tdc lam --tdm m --tdb beta (11-10; --tdb alone = only the label re-weighting, no TD term): within-wait TD consistency (semi-gradient m-step TD on the categorical head). Row t is pulled towards the model's OWN stop-grad distribution at row j = min(t+m, last row before the next i0 quote change, chunk end);
                # labels are constant inside a wait, so no correction is needed. Rows whose m-step lookahead does not reach the end of their wait keep only a fraction beta of the label (Monte-Carlo) losses.
                B_, C_ = s.sx.shape[:2]; ev_ = s.sx[..., 110] < -5; ar_ = torch.arange(C_, device=dev)[None].expand(B_, C_)
                nx_ = torch.flip(torch.cummin(torch.flip(torch.where(ev_, ar_, torch.full_like(ar_, 10 * C_)), [1]), 1)[0], [1]); nx_ = torch.cat([nx_[:, 1:], torch.full_like(nx_[:, :1], 10 * C_)], 1)
                j_ = torch.minimum(torch.minimum(ar_ + a.tdm, nx_ - 1), torch.full_like(ar_, C_ - 1)); wtd_ = ((nx_ - 1 - ar_ > a.tdm) if a.tdx else (j_ > ar_)).float().reshape(-1)      # --tdx 1: TD term only where the m-step lookahead does NOT reach the end of the wait (TDCa: pulling rows near a change towards the resolved prediction costs r3<20 -.0046, small ticks <5 rows -.0010; far from the change the term gains: small ticks >=20 rows +.0034)
                rho_ = torch.where(nx_ - 1 - ar_ <= a.tdm, torch.ones((), device=dev), torch.full((), a.tdb, device=dev)).reshape(-1)
                lq_ = torch.log_softmax(oa.reshape(B_, C_, 2, a.nb), -1); tq_ = torch.gather(lq_.detach().exp(), 1, j_[..., None, None].expand(-1, -1, 2, a.nb))
                td_ = -(tq_ * lq_).sum(-1).sum(-1).reshape(-1)
                ww = ww * rho_[:, None]; srw_ = s.srw * rho_
            loss = a.wcw * _wcl(oo, yt, ww) + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8)
            if a.tick in (5, 6):
                lg40 = oa.reshape(-1, 2, 40)
                ce_ = 0.5 * (_cel(lg40[..., :15], yt, edges15) + _cel(lg40[..., 15:], yy, edges))
                if a.tick == 6:
                    b15 = torch.bucketize(yt.contiguous(), edges15); c15 = lg40[..., :15].softmax(-1).cumsum(-1)[..., :-1]; t15 = (b15[..., None] <= torch.arange(14, device=dev)).float()
                    b25 = torch.bucketize(yy.contiguous(), edges); c25 = lg40[..., 15:].softmax(-1).cumsum(-1)[..., :-1]; t25 = (b25[..., None] <= torch.arange(24, device=dev)).float()
                    ce_ = ce_ + 0.25 * (((c15 - t15) ** 2).sum(-1).sum(-1) + ((c25 - t25) ** 2).sum(-1).sum(-1))
                loss = loss + a.dist * (ce_ * s.srw).sum() / s.srw.sum()
            else:
                lg_ = oa.reshape(-1, 2, a.nb)
                ce_ = _cel(lg_, yy, edges)
                if a.crps > 0:
                    b_ = torch.bucketize(yy.contiguous(), edges); c_ = lg_.softmax(-1).cumsum(-1)[..., :-1]; t_ = (b_[..., None] <= torch.arange(a.nb - 1, device=dev)).float()
                    ce_ = ce_ + a.crps * ((c_ - t_) ** 2).sum(-1).sum(-1)
                loss = loss + a.dist * ((a.hzm if hzl_ is not None else 1.0) * (ce_ * srw_).sum() / s.srw.sum() + (hzl_ if hzl_ is not None else 0.0))
                if a.tdc > 0: loss = loss + a.tdc * (td_ * s.srw * wtd_).sum() / s.srw.sum()
            if s.kd: loss = loss + a.kd * (s.swk * (oo - s.stt.reshape(-1, 2)) ** 2).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            return loss.detach(), ns

        def batch(s, x, y, w, M2, tch, rbl, kdr, yce=None):
            B, Lb = x.shape[:2]; m2 = (a.maskfloor + M2) if M2 is not None else torch.ones(B, Lb, device=dev)
            F = dict(x=x, y=(yce if yce is not None else y), w=w, yt=(y if rbl is None else a.rba * rbl.clamp(-CLIP, CLIP) + (1 - a.rba) * y), rw=m2 * (torch.arange(Lb, device=dev) >= WARM)[None].float())
            kd = tch is not None and a.kd > 0
            if kd: F['tt'] = tch.clamp(-CLIP, CLIP); F['wk'] = ((a.kdmf + M2) if (a.kdmf >= 0 and M2 is not None) else m2) * (kdr[:, None] if kdr is not None else 1.0)      # --kdmf: separate KD mask floor (graph path)
            tl = torch.zeros((), device=dev); c0 = 0
            if not s.ok:          # first batch: two real eager steps (first chunk, one continuing chunk) on a side stream, then capture both graphs
                s.kd = kd; z = lambda *sh: torch.zeros(*sh, device=dev); C = a.chunk
                s.sx = z(B, C, x.shape[2]); s.sy = z(B, C, 2); s.syt = z(B, C, 2); s.sw = z(B, C, 2); s.srw = z(B * C); s.stt = z(B, C, 2); s.swk = z(B * C, 1)
                s.params = list(model.parameters()); st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for c, first in ((0, True), (1, False)):
                        for p in s.params: p.grad = None
                        s._load(c, F); l, ns = s._body(first); opt.step(); sched.step(); _swalr(); tl += l
                        s.state = _tmap(lambda v: v.clone(), ns)
                torch.cuda.current_stream().wait_stream(st)
                s.g = {}; pool = torch.cuda.graph_pool_handle()
                for first in (True, False):
                    for p in s.params: p.grad = None
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, capture_error_mode='thread_local'):      # ignore CUDA calls of the producer thread
                        l, ns = s._body(first); _tmap(lambda d, v: d.copy_(v), s.state, ns)
                    s.g[first] = (g, l, [p.grad for p in s.params])
                s.ok = True; c0 = 2; print('graph: captured first-chunk and continuing-chunk steps', flush=True)
            assert kd == s.kd
            for c in range(c0, Lb // a.chunk):
                s._load(c, F); g, l, gr = s.g[c == 0]; g.replay()
                for p, gp in zip(s.params, gr): p.grad = gp
                opt.step(); sched.step(); _swalr(); tl += l
            return tl
    GS = GraphStep()
HZT = [int(v) for v in a.hzt.split(',')] if a.hzt else []
assert not (a.hzt and (GS is None or a.tick or a.tdc > 0)), '--hzt is implemented in the --graph 1 path for non-tick heads only'
assert not ((a.tdc > 0 or a.tdb != 1.0) and (GS is None or a.tick)), '--tdc is implemented in the --graph 1 path for non-tick heads only'
t0 = time.time(); step = 0; best = -1; hist = []
import copy
ema_model = copy.deepcopy(model) if a.ema > 0 else None
swa_model = None; swa_n = 0
SWA_PHASE = [False]
def _swalr():      # --swalr r: constant LR r during the SWA phase (proper SWA explores the flat region; with OneCycle annealing the average ~= final model)
    if a.swalr > 0 and SWA_PHASE[0]:
        for g_ in opt.param_groups: g_['lr'] = a.swalr      # --swa f: uniform average of the weights over the last (1-f) of the batches (SWA / SWAD, Izmailov 2018, Cha et al. 2021)
sam_params = [p for p in model.parameters() if p.requires_grad]; sam_e = None      # exponential moving average of the weights (evaluated and saved at the end)
for b in range(nb):
    item = q.get()
    x = item[0].to(dev, non_blocking=True).float(); y_raw = item[1].to(dev, non_blocking=True).float(); y = y_raw.clamp(-CLIP, CLIP)
    if a.smear > 0: y = (y + a.smear * torch.randn_like(y)).clamp(-CLIP, CLIP)          # --smear s: Breiman output smearing - Gaussian noise on the TRAINING targets only (label-level diversity)
    if a.yclip > 0: y = y.clamp(-a.yclip, a.yclip)          # 'clean' the big moves in the TRAINING targets only (evaluation uses the real ones)
    tch = item[3].to(dev).float() if item[3] is not None else None
    if a.tdkd > 0 and tch is not None:      # --tdkd m (11-10): TD distillation = Bellman backup of the teacher. KD target of row t = teacher's prediction at row min(t+m, last row before the next i0 quote change): labels are constant inside a wait, so no correction is needed
        ev_ = x[..., 110] < -5; ar_ = torch.arange(x.shape[1], device=dev)[None].expand(x.shape[0], -1)
        nx_ = torch.flip(torch.cummin(torch.flip(torch.where(ev_, ar_, torch.full_like(ar_, x.shape[1])), [1]), 1)[0], [1])
        nx_ = torch.cat([nx_[:, 1:], torch.full_like(nx_[:, :1], x.shape[1])], 1)            # first event strictly after t
        tch = torch.gather(tch, 1, torch.minimum(ar_ + a.tdkd, nx_ - 1).clamp(max=x.shape[1] - 1)[..., None].expand(-1, -1, 2))
    tsoft = item[4].to(dev).float() if len(item) > 4 and item[4] is not None else None
    rbl = item[5].to(dev).float() if len(item) > 5 and item[5] is not None else None
    ntr = item[6] if len(item) > 6 else x.shape[0]
    if a.period: model.pflag.copy_((torch.arange(model.pflag.shape[0], device=dev) >= ntr).float().view(-1, 1, 1))
    LF = torch.from_numpy(np.where(np.abs(np.asarray(item[7]) - 0.657) < 0.03, a.lablarge, 1.0).astype(np.float32)).to(dev) if (a.lablarge != 1.0 and len(item) > 7 and item[7] is not None) else None
    kdr = torch.from_numpy(KDREG[np.argmin(np.abs(item[7][:, None] - UNITS[None]), 1)]).to(dev) if (KDREG is not None and len(item) > 7 and item[7] is not None) else None
    if a.kdc1 != 1.0 and kdr is not None and len(item) > 8 and item[8] is not None: kdr = kdr * torch.from_numpy(np.where(item[8] == 1, a.kdc1, 1.0).astype(np.float32)).to(dev)      # --kdc1 m: extra KD multiplier for large-tick sub-market c1 (very active i1)
    y_i1 = None
    if a.i1aux > 0:        # auxiliary task: also predict the second instrument's (pseudo-)targets
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(a.amp)):
            y_i1 = torch.cat([LAB(x[:, c:c + 2500, 52:104]) for c in range(0, L, 2500)], 1).float().clamp(-CLIP, CLIP)
    swsel = None
    if LAB is not None and a.swap > 0:
        swsel = torch.rand(x.shape[0], device=dev) < a.swap
        if swsel.any():
            xs = x[swsel]
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(a.amp)):
                ps = torch.cat([LAB(xs[:, c:c + 2500, 52:104]) for c in range(0, L, 2500)], 1).float().clamp(-CLIP, CLIP)
            xn = torch.cat([xs[..., 52:104], xs[..., 0:52], torch.zeros_like(xs[..., 104:])], -1); xn[..., 111] = 4.0
            x[swsel] = xn; y[swsel] = ps
            if tch is not None: tch[swsel] = ps
    if MIR is not None:       # buy/sell mirror augmentation: transformed features, swapped targets
        sel = torch.rand(x.shape[0], device=dev) < a.pmirror
        if a.mirror == 'exact':
            rg_ = torch.from_numpy(np.argmin(np.abs(np.asarray(item[7])[:, None] - UNITS[None]), 1)).to(dev)
            if MREG is not None: sel = sel & MREG[rg_]      # --mirreg: mirror only the sequences of the listed regimes
            if a.mcond:
                if model.mir_f.shape[0] == sel.shape[0]: model.mir_f.copy_(sel.float()); model.mir_rg.copy_(rg_)
                else: model.mir_f = sel.float(); model.mir_rg = rg_.clone()
            if bool(sel.any()): x[sel] = MIR(x[sel], rg_[sel]).half().float(); y_raw[sel] = y_raw[sel].flip(-1)
            if WM is not None and bool(sel.any()) and item[2] is not None:      # mirrored copies are weighted by the selection rule applied to the mirrored sequence
                sc_ = sel.cpu(); w2_ = item[2].clone().float(); w2_[sc_] = torch.where(w2_[sc_] <= -a.maskfloor + 1e-6, w2_[sc_], item[-1][sc_]); item[2] = w2_
        else: x[sel] = x[sel] @ MIR[0].T + MIR[1]
        y[sel] = y[sel].flip(-1)
        if tch is not None: tch[sel] = tch[sel].flip(-1)
    if a.vscale > 1.0:        # 11-10 volume-scale augmentation (mirror.MirrorT.rescale): every book/traded volume of i0 and of i1 times an independent log-uniform factor in [1/R, R] per sequence (lot-size invariance; train -> valid depth drift)
        rgv_ = torch.from_numpy(np.argmin(np.abs(np.asarray(item[7])[:, None] - UNITS[None]), 1)).to(dev); selv = torch.rand(x.shape[0], device=dev) < a.pvscale
        if bool(selv.any()): cv_ = torch.exp((torch.rand(int(selv.sum()), 2, device=dev) * 2 - 1) * float(np.log(a.vscale))); x[selv] = VSC.rescale(x[selv], rgv_[selv], cv_).half().float()
    if common.AUG: x = common.augment(x)
    if common.LOOK[0]: x = common.look(x)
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
    if a.mixup > 0:      # --mixup alpha: LATENT MIXUP of whole sequences (C-Mixup-style pairing within the same tick regime), one lambda ~ Beta(a, a) per batch;
        lam = float(MIXR.beta(a.mixup, a.mixup)); u_ = np.round(np.asarray(item[7]), 2) if len(item) > 7 and item[7] is not None else np.zeros(x.shape[0]); perm = np.arange(x.shape[0])      # targets and mask weights mixed with the same lambda
        for g_ in np.unique(u_): ix_ = np.nonzero(u_ == g_)[0]; perm[ix_] = ix_[MIXR.permutation(len(ix_))]
        pt = torch.from_numpy(perm).to(dev); model.mix = (torch.full((1, 1, 1), lam, device=dev), pt); y = lam * y + (1 - lam) * y[pt]
        if item[2] is not None: item[2] = lam * item[2].float() + (1 - lam) * item[2].float()[torch.from_numpy(perm)]
    w = y.abs() ** a.wpow        # wpow > 1: emphasise big moves beyond the metric's own |y| weighting
    M2 = item[2].to(dev, non_blocking=True).float() if item[2] is not None else None      # mask weights moved to the GPU ONCE per batch (a per-chunk .to(dev) forced a host sync every chunk)
    if a.vfloor >= 0 and M2 is not None and ntr < x.shape[0]: M2 = M2.clone(); M2[ntr:] += (a.vfloor - a.maskfloor)      # --vfloor f: mask floor for the VALID rows in the training pool (train rows keep --maskfloor)
    if item[2] is not None: w = w * (a.maskfloor + M2)[..., None]
    w[:, :WARM] = 0
    if LF is not None: w = w * LF[:, None, None]      # --lablarge: label-loss weight of large-tick sequences
    if swsel is not None: w[swsel] = w[swsel] * a.swapw
    if a.qdw > 0:      # --qdw c: down-weight rows deep into quiet intervals, x (1 + rs/c)^-1/2 with rs = rows since the last i0 quote change (a6 sentinel); large-tick sequences only, renormalised per sequence
        ev = x[..., 110] < -5; ar = torch.arange(x.shape[1], device=dev)[None].expand(x.shape[0], -1)
        qw = (1 + (ar - torch.cummax(torch.where(ev, ar, torch.zeros_like(ar)), 1)[0]).float() / a.qdw) ** -0.5
        if len(item) > 7 and item[7] is not None: qw = torch.where(torch.from_numpy(np.abs(np.asarray(item[7]) - 0.657) < 0.03).to(dev)[:, None], qw, torch.ones_like(qw))
        qw = qw / qw.mean(1, keepdim=True); w = w * qw[..., None]
        if M2 is not None: M2 = (a.maskfloor + M2) * qw - a.maskfloor
    if QW_SPEC:      # FB: quiet-cell weights (rows since the last i0 quote change), env WL_QW=300:3,1000:5 -- label AND distillation weights
        ev_q = x[..., 110] < -5; ar_q = torch.arange(x.shape[1], device=dev)[None].expand(x.shape[0], -1); last_q = torch.cummax(torch.where(ev_q, ar_q, torch.full_like(ar_q, -1)), 1)[0]
        age_q = torch.where(last_q >= 0, ar_q - last_q, torch.full_like(ar_q, 99999)); qf = torch.ones(x.shape[0], x.shape[1], device=dev)
        for thr_q, val_q in QW_SPEC: qf = torch.where(age_q >= thr_q, torch.full_like(qf, val_q), qf)
        w = w * qf[..., None]
        if M2 is not None: M2 = (a.maskfloor + M2) * qf - a.maskfloor
    model.train(); state = None; tl = 0
    if a.rcond: model.reg_r = torch.from_numpy(np.argmin(np.abs(np.asarray(item[7])[:, None] - UNITS[None]), 1)).to(dev)
    if QTD[0] and getattr(model.feat, 'qtd', 0):      # exact volume decode (common.UnmixQ): regime index of each sequence, copied in place (CUDA-graph safe, like tick_r)
        rq_b = torch.from_numpy(np.argmin(np.abs(np.asarray(item[7])[:, None] - UNITS[None]), 1)).to(dev); um_ = model.feat.um
        if um_.reg_r is not None and um_.reg_r.shape == rq_b.shape: um_.reg_r.copy_(rq_b)
        else: um_.reg_r = rq_b
    yce = y
    if a.tick:
        tr_b = torch.from_numpy(np.argmin(np.abs(np.asarray(item[7])[:, None] - UNITS[None]), 1)).to(dev)
        if model.tick_r.shape == tr_b.shape: model.tick_r.copy_(tr_b)
        else: model.tick_r = tr_b
        if a.tick not in (3, 7):
            TU_ = torch.from_numpy(UNITS[tr_b.cpu().numpy()]).to(dev)
            yce = (y_raw if a.tick == 2 else y) / TU_[:, None, None]
    dro_c = None
    if a.dro > 0 and GS is None and len(item) > 8 and item[7] is not None:      # --dro eta: online GroupDRO (Sagawa 2020) over 5 cells (r0, r1, r2, r3 c1, r3 other): label-loss weights x q[cell], q <- q exp(eta * relative cell loss)
        u_ = np.argmin(np.abs(np.asarray(item[7])[:, None] - UNITS[None]), 1); c_ = np.where((u_ == 3) & (np.asarray(item[8]) == 1), 4, u_)
        dro_c = torch.from_numpy(c_).to(dev); w = w * torch.from_numpy(DROQ[c_].astype(np.float32)).to(dev)[:, None, None]; dro_l = torch.zeros(x.shape[0], device=dev); dro_n = torch.zeros(x.shape[0], device=dev)
    if GS is not None: tl = GS.batch(x, y, w, M2, tch, rbl, kdr, yce=yce); step += nch
    for c in range(0 if GS is not None else nch):
        sl = slice(c * a.chunk, min((c + 1) * a.chunk, x.shape[1]))      # variable-length windows (--winset): never past the batch length
        if a.reset and c > 0 and (c * a.chunk) % a.reset == 0: state = None       # --reset N: periodic zero-state reset in training (inference does the same)
        if a.sam > 0 and sam_e is not None:            # sharpness-aware step (stale-gradient variant): evaluate the gradient at w + e, e from the previous chunk
            with torch.no_grad():
                for p_, e_ in zip(sam_params, sam_e): p_.add_(e_)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(a.amp)):
            if ssl_head is None: o, state = model(x[:, sl], state)
            else:
                hcap = []; hk = model.rnn.register_forward_hook(lambda m_, i_, out_: hcap.append(out_[0]))
                o, state = model(x[:, sl], state); hk.remove()
        o = o.float(); state = detach(state); oa = o[..., 2:]; o = o[..., :2]
        yy = y[:, sl].reshape(-1, 2); ww = w[:, sl].reshape(-1, 2); oo = o.reshape(-1, 2)
        yt = yy if rbl is None else (a.rba * rbl[:, sl].reshape(-1, 2).clamp(-CLIP, CLIP) + (1 - a.rba) * yy)     # --rblab: Rao-Blackwellised targets (weights ww stay |y|-based)
        if a.gmom > 0:      # --gmom m: correlation loss centred on detached EMA (momentum m) of the GLOBAL weighted means (keeps between-sequence level in the objective)
            with torch.no_grad():
                sw_ = ww.sum(0) + 1e-8; my_b = (ww * yt).sum(0) / sw_; mp_b = (ww * oo.clamp(-CLIP, CLIP)).sum(0) / sw_
                GM['my'] = my_b if GM.get('my') is None else a.gmom * GM['my'] + (1 - a.gmom) * my_b
                GM['mp'] = mp_b if GM.get('mp') is None else a.gmom * GM['mp'] + (1 - a.gmom) * mp_b
            yc_, pc_ = yt - GM['my'], oo.clamp(-CLIP, CLIP) - GM['mp']
            cg = (ww * yc_ * pc_).sum(0) / torch.sqrt((ww * yc_ * yc_).sum(0) * (ww * pc_ * pc_).sum(0) + 1e-8)
            loss = a.wcw * (1 - cg).mean() + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8)
        else: loss = a.wcw * _wcl(oo, yt, ww) + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8)
        if dro_c is not None:
            with torch.no_grad(): w3_ = w[:, sl]; dro_l += (w3_ * (o - y[:, sl]) ** 2).sum((1, 2)); dro_n += (w3_ * y[:, sl] ** 2).sum((1, 2))      # dro_n = weighted label energy -> cell loss ~ 1 - R^2 (scale-free across tick sizes)
        if a.seqcorr > 0:      # --seqcorr w: + w * mean over sequences of (1 - weighted Pearson WITHIN each sequence chunk) (within-sequence ranking; skips chunks with ~no weight)
            Bq = o.shape[0]; o3 = oo.clamp(-CLIP, CLIP).view(Bq, -1, 2); y3 = yt.view(Bq, -1, 2); w3 = ww.view(Bq, -1, 2); s3 = w3.sum(1, keepdim=True) + 1e-8
            yc3 = y3 - (w3 * y3).sum(1, keepdim=True) / s3; pc3 = o3 - (w3 * o3).sum(1, keepdim=True) / s3
            c3 = (w3 * yc3 * pc3).sum(1) / torch.sqrt((w3 * yc3 * yc3).sum(1) * (w3 * pc3 * pc3).sum(1) + 1e-6); ok3 = (w3.sum(1) > 1.0).float()
            loss = loss + a.seqcorr * ((1 - c3) * ok3).sum() / (ok3.sum() + 1e-8)
        if a.nolabel: loss = loss * 0
        terms = [('label', loss)]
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
        if dann_head is not None and ntr < x.shape[0]:      # --dann w: the hidden state must not reveal the period (train rows 0..ntr-1, valid rows after)
            dl = dann_head(_GradRev.apply(model.last_o.float())).squeeze(-1); dom = torch.zeros_like(dl); dom[ntr:] = 1.0
            loss = loss + a.dann * torch.nn.functional.binary_cross_entropy_with_logits(dl, dom)
        if auxfs_head is not None:      # --auxfs w: |y|-weighted MSE on forward means of the clipped targets over the next k rows (within the chunk; rows without a full window skipped)
            yc = y[:, sl].clamp(-CLIP, CLIP).float(); cs = torch.cumsum(yc, 1); pf = auxfs_head(model.last_o.float()); lf = 0
            for j, hz in enumerate((10, 50, 200)):
                if yc.shape[1] <= hz: continue
                fm = (cs[:, hz:] - cs[:, :-hz]) / hz; wf = fm.abs() + 0.1
                lf = lf + (wf * (pf[:, :-hz, 2 * j:2 * j + 2] - fm) ** 2).sum() / wf.sum()
            loss = loss + a.auxfs * lf
        if aux4_head is not None and len(item) > 9 and item[9] is not None:      # --aux4 w: BCE on the directions of the next 4 i0 price changes (rows with a known future change only)
            a4 = item[9][:, sl].to(dev).float(); lg4 = aux4_head(model.last_o.float()); m4 = (a4 != 0).float()
            l4 = (torch.nn.functional.binary_cross_entropy_with_logits(lg4, (a4 > 0).float(), reduction='none') * m4).sum() / m4.sum().clamp_min(1)
            loss = loss + a.aux4 * l4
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
        if a.dist > 0 and not a.nolabel:      # --nolabel: no label term at all (pure SSL pretraining phase)
            lg = oa.reshape(-1, 2, a.nb) if not a.joint else None; rw = (a.maskfloor + M2)[:, sl].reshape(-1) if item[2] is not None else torch.ones_like(yy[:, 0])
            rw = rw * (torch.arange(sl.start, sl.stop, device=dev) >= WARM).repeat(x.shape[0])
            if LF is not None: rw = rw * LF.repeat_interleave(rw.shape[0] // x.shape[0])
            if a.cew > 0: rw = rw * (a.cew + yy.abs().sum(-1))        # big-move rows count more in the classification loss too
            if a.hlg > 0 and not a.joint:      # --hlg s: HL-Gauss soft bin targets (Farebrother et al. 2024): Gaussian of width s x (own bin width) integrated over the bin edges
                eext = torch.cat([edges.new_tensor([-10.0]), edges, edges.new_tensor([10.0])]); eclip = eext.clamp(-CLIP - 0.5, CLIP + 0.5)
                bidx = torch.bucketize(yy.contiguous(), edges); bw = (eclip[bidx + 1] - eclip[bidx]).clamp_min(0.05); sg = a.hlg * bw
                cdf = 0.5 * (1 + torch.erf((eext[None, None, :] - yy[..., None]) / (sg[..., None] * 1.41421356)))
                ptg = (cdf[..., 1:] - cdf[..., :-1]); ptg = ptg / ptg.sum(-1, keepdim=True).clamp_min(1e-8)
                ce = -(ptg * torch.log_softmax(lg, -1)).sum(-1).sum(-1)
            elif a.tick in (5, 6):
                y25_ = yce[:, sl].reshape(-1, 2)
                ce = 0.5 * (_cel(lg[..., :15], yy, edges15) + _cel(lg[..., 15:], y25_, edges))
                if a.tick == 6:
                    b15 = torch.bucketize(yy.contiguous(), edges15); c15 = lg[..., :15].softmax(-1).cumsum(-1)[..., :-1]; t15 = (b15[..., None] <= torch.arange(14, device=dev)).float()
                    b25 = torch.bucketize(y25_.contiguous(), edges); c25 = lg[..., 15:].softmax(-1).cumsum(-1)[..., :-1]; t25 = (b25[..., None] <= torch.arange(24, device=dev)).float()
                    ce = ce + 0.25 * (((c15 - t15) ** 2).sum(-1).sum(-1) + ((c25 - t25) ** 2).sum(-1).sum(-1))
            else:
                y_ce_ = yce[:, sl].reshape(-1, 2) if a.tick else yy
                ce = _cel(lg, y_ce_, edges) if not a.joint else torch.nn.functional.cross_entropy(oa.reshape(-1, 225), torch.bucketize(yy[:, 0].contiguous(), edges) * 15 + torch.bucketize(yy[:, 1].contiguous(), edges), reduction='none')
                if a.crps > 0 and not a.joint:
                    b_ = torch.bucketize(y_ce_.contiguous(), edges); c_ = lg.softmax(-1).cumsum(-1)[..., :-1]; t_ = (b_[..., None] <= torch.arange(a.nb - 1, device=dev)).float()
                    ce = ce + a.crps * ((c_ - t_) ** 2).sum(-1).sum(-1)
            t_ce = a.dist * (ce * rw).sum() / rw.sum(); terms.append(('ce', t_ce)); loss = loss + t_ce
            if tsoft is not None:      # --tsoft: soft distillation of the teacher's bin distribution (cross-entropy with soft targets)
                ps_ = tsoft[:, sl].reshape(-1, 2, a.nb); lq = torch.log_softmax(lg, -1)
                t_ts = a.tsw * ((-(ps_ * lq).sum(-1).sum(-1)) * rw).sum() / rw.sum(); terms.append(('tsoft', t_ts)); loss = loss + t_ts
        if ssl_head is not None:
            xc = x[:, sl]; hs = hcap[0].float(); pr = ssl_head(hs).view(*hs.shape[:2], 3, NF); ls = 0
            for j, hz in enumerate((1, 8, 64)):
                tg = ((xc[:, hz:] - xc[:, :-hz]) * dsc / hz ** 0.5).clamp(-5, 5)
                ls = ls + torch.nn.functional.smooth_l1_loss(pr[:, :-hz, j], tg)
            loss = loss + a.ssl * ls
        if a.aux > 0:      # 3-class move label: 0 none, 1 up (t0>0), 2 down (t1>0)
            cls = (yy[:, 0] > 0).long() + 2 * (yy[:, 1] > 0).long()
            rw = (a.maskfloor + M2)[:, sl].reshape(-1) if item[2] is not None else torch.ones_like(yy[:, 0])
            rw = rw * (torch.arange(sl.start, sl.stop, device=dev) >= WARM).repeat(x.shape[0])
            loss = loss + a.aux * (torch.nn.functional.cross_entropy(oa.reshape(-1, 3), cls, reduction='none') * rw).sum() / rw.sum()
        if td is not None:
            wk = (a.maskfloor + M2)[:, sl].reshape(-1, 1) if item[2] is not None else 1.0
            loss = loss + a.td * (wk * (oo - td[:, sl].reshape(-1, 2).clamp(-CLIP, CLIP)) ** 2).mean()
        if tch is not None and a.kd > 0:
            wk = ((a.kdmf if a.kdmf >= 0 else a.maskfloor) + M2)[:, sl].reshape(-1, 1) if item[2] is not None else 1.0      # --kdmf f: separate mask floor for the KD term (labels keep --maskfloor)
            kdw = a.kd * (max(0.0, 1.0 - step / total) if a.kdanneal else 1.0)      # --kdanneal: KD weight decays linearly to 0
            tt = tch[:, sl].reshape(-1, 2).clamp(-CLIP, CLIP)
            if a.kdext: tt = tt + a.kdext * (tt - yy.clamp(-CLIP, CLIP))      # --kdext: imitation weight > 1 (Das & Sanghavi 2023): extrapolate past the teacher, away from noisy labels
            if a.kdyw > 0:      # --kdyw c: metric-aligned KD weights (c + |y|) (kdws y) or (c + |teacher|) (kdws t), normalised to mean 1
                mg = (yy.abs().sum(-1, keepdim=True) if a.kdws == 'y' else tt.abs().sum(-1, keepdim=True)); mg = a.kdyw + mg; wk = wk * mg / mg.mean()
            if a.vkd != 1.0 and ntr < x.shape[0]:      # --vkd m: KD weight multiplier on VALID rows (0 = recent rows learn from labels only, not from the train-only teacher)
                mv = torch.ones(x.shape[0], device=dev); mv[ntr:] = a.vkd; wk = wk * mv.repeat_interleave(oo.shape[0] // x.shape[0])[:, None]
            if kdr is not None: wk = wk * kdr.repeat_interleave(oo.shape[0] // x.shape[0])[:, None]      # --kdreg a,b,c,d: KD multiplier per tick regime (units .125/.241/.469/.657)
            t_kd = kdw * (wk * (oo - tt) ** 2).mean(); terms.append(('kd', t_kd)); loss = loss + t_kd
            if AUXH is not None and len(item) > 10 and item[10] is not None:
                ta = item[10][:, sl].to(dev).float().clamp(-CLIP, CLIP).reshape(-1, 2 * len(KDA)); pa = AUXH(model.last_o.float()).reshape(-1, 2 * len(KDA))
                t_ax = a.kdauxw * kdw * (wk * (pa - ta) ** 2).mean(); terms.append(('kdaux', t_ax)); loss = loss + t_ax
            if a.kdcorr > 0:      # --kdcorr w: DIST-style relational KD = weighted Pearson between student and teacher readouts within the chunk
                t_kc = a.kdcorr * wcorr_loss(oo, tt, (wk if torch.is_tensor(wk) else torch.ones_like(oo[:, :1])).expand_as(oo)); terms.append(('kdcorr', t_kc)); loss = loss + t_kc
        if a.gdiag and step % a.gdiag == 0:          # gradient norm contributed by each loss term (shared parameters)
            prm = [p_ for p_ in model.parameters() if p_.requires_grad]; gd = {}
            for nm_, t_ in terms:
                gs = torch.autograd.grad(t_, prm, retain_graph=True, allow_unused=True); gd[nm_] = round(float(torch.sqrt(sum((g_.float() ** 2).sum() for g_ in gs if g_ is not None))), 5)
            print('GDIAG', step, json.dumps(gd), flush=True)
        opt.zero_grad(set_to_none=True); loss.backward()
        if a.sam > 0:
            with torch.no_grad():
                if sam_e is not None:
                    for p_, e_ in zip(sam_params, sam_e): p_.sub_(e_)
                gn = torch.sqrt(sum((p_.grad.float() ** 2).sum() for p_ in sam_params if p_.grad is not None)) + 1e-12
                sam_e = [(a.sam * p_.grad / gn) if p_.grad is not None else torch.zeros_like(p_) for p_ in sam_params]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); _swalr(); step += 1; tl += (loss.detach() if a.fast else loss.item())
        if ema_model is not None:
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()): pe.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
    if dro_c is not None:      # GroupDRO q update from this batch's per-cell weighted squared error (cells absent from the batch keep their weight)
        lc = torch.zeros(5, device=dev).index_add_(0, dro_c, dro_l); nc = torch.zeros(5, device=dev).index_add_(0, dro_c, dro_n); ok_ = (nc > 0).cpu().numpy()
        r_ = (lc / nc.clamp_min(1e-8)).cpu().numpy()
        if ok_.sum() > 1: DROQ[ok_] *= np.exp(a.dro * (r_[ok_] / r_[ok_].mean() - 1.0)); DROQ[:] = np.clip(DROQ / DROQ.mean(), 0.5, 2.0)      # bounded q (soft DRO)
        if step % 2000 < nch: print('DROQ', step, np.round(DROQ, 3).tolist(), flush=True)
    SWA_PHASE[0] = a.swa > 0 and b + 1 >= int(a.swa * nb)
    if a.swa > 0 and b >= int(a.swa * nb):
        with torch.no_grad():
            if swa_model is None: swa_model = Net(dscale, **model.cfg).to(dev); swa_model.load_state_dict(model.state_dict()); swa_n = 1
            else:
                swa_n += 1
                for ps_, p_ in zip(swa_model.parameters(), model.parameters()): ps_.add_((p_.detach() - ps_) / swa_n)
    if b % 20 == 0: print(f'b {b}/{nb} loss {float(tl) / nch:.4f} lr {sched.get_last_lr()[0]:.2e} t {time.time() - t0:.0f}s', flush=True)
    if (b + 1) % max(1, nb // (a.evals or int(max(4, a.epochs * 2)))) == 0 or b == nb - 1:
        if a.opt == 'sfadamw': opt.eval()
        e = evaluate(); e['b'] = b; e['t'] = time.time() - t0; hist.append(e); print('EVAL', json.dumps(e), flush=True)
        torch.save(dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist), f'runs/{a.name}_last.pt')
        if e['v1'] > best: best = e['v1']; torch.save(dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist), f'runs/{a.name}.pt')
        if a.opt == 'sfadamw': opt.train()
if ema_model is not None:
    e = evaluate(ema_model); print('EVAL_EMA', json.dumps(e), flush=True)
    torch.save(dict(sd=ema_model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist + [e]), f'runs/{a.name}_ema.pt')
if swa_model is not None:
    e = evaluate(swa_model); e['swa_n'] = swa_n; print('EVAL_SWA', json.dumps(e), flush=True)
    torch.save(dict(sd=swa_model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist + [e]), f'runs/{a.name}_swa.pt')
print('DONE best v1', best)
