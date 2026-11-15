"""Training script for WorldLOB8Net (Forensic-Hardened Frontend + Lean Spatial V5 + RGLRUv5/GatedDeltaV8/GLAv5).

Fixes over train_wlob5.py:
  1. Computes per-regime mirror-symmetric dscale (4, 112) over fit sequences.
  2. Zeros KD loss weight wk on warmup rows 0..98 (WARM=99) in BOTH GraphStep and fallback loop.
  3. Tracks best_key = 'oop_all' if addvalid == '' else 'v1', and saves {name}.pt strictly when
     e[best_key] >= best (never overwrites best checkpoint with a worse final eval!).
"""
import argparse, json, os, sys, time, threading, queue
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, NF, WARM, CLIP, EDGES, load, splits, score, wcorr_loss, detach, FASTSCAN
from agy_exp.models_v8 import WorldLOB8Net
from agy_exp.models_v2 import Z32_V2_EDGES


def _build_mirror_perm():
    mirp = np.arange(NF)
    for a, b in [(0, 11), (52, 63), (22, 33), (74, 85)]:
        for k in range(11):
            mirp[a + k], mirp[b + k] = b + k, a + k
    for a, b in [(44, 46), (48, 50), (96, 98), (100, 102)]:
        for k in range(2):
            mirp[a + k], mirp[b + k] = b + k, a + k
    return mirp


def compute_regime_dscale(X, fit, reg_all):
    """Per-regime Bid/Ask mirror-symmetric dscale (4, 112)."""
    mirp = _build_mirror_perm()
    g_sample = np.asarray(X[fit[:64]], dtype=np.float32)
    sd_glob = np.diff(g_sample, axis=1).reshape(-1, NF).std(0)
    sd_glob = 0.5 * (sd_glob + sd_glob[mirp])
    ds = np.zeros((4, NF), np.float32)
    for r in range(4):
        idx_r = fit[reg_all[fit] == r][:256]
        if len(idx_r) >= 4:
            xr = np.asarray(X[idx_r], dtype=np.float32)
            sd_r = np.diff(xr, axis=1).reshape(-1, NF).std(0)
            sd_r = 0.5 * (sd_r + sd_r[mirp])
        else:
            sd_r = sd_glob
        ds[r] = 1.0 / np.maximum(sd_r, 1e-3)
    return ds


def compute_global_dscale(X, fit):
    """Global 1D Bid/Ask mirror-symmetric dscale (112,) matching WorldLOB5."""
    mirp = _build_mirror_perm()
    g_sample = np.asarray(X[fit[:256]], dtype=np.float32)
    sd_glob = np.diff(g_sample, axis=1).reshape(-1, NF).std(0)
    sd_glob = 0.5 * (sd_glob + sd_glob[mirp])
    return (1.0 / np.maximum(sd_glob, 1e-3)).astype(np.float32)


@torch.no_grad()
def predict_wlob8(model, X, idx, bs=16, dev='cuda', chunk=2500, amp=True, mir=None, mirreg=(1, 2, 3)):
    """Causal chunked inference for WorldLOB8Net, with optional exact 2-view Bid/Ask mirror equivariance."""
    was_train = model.training
    model.eval()
    idx_arr = np.asarray(idx)
    ridx = common._ridx(len(X))[idx_arr]
    old_tr = model.tick_r
    out = np.zeros((len(idx_arr), L, 2), np.float32)
    mir_set = set(mirreg) if (mir is not None and mirreg) else set()

    for i in range(0, len(idx_arr), bs):
        x = torch.from_numpy(np.array(X[idx_arr[i:i + bs]], dtype=np.float32)).to(dev)
        rb_np = ridx[i:i + bs]
        rb = torch.from_numpy(rb_np).to(dev)
        model.tick_r = rb
        st = None
        ps = []
        for t in range(0, L, chunk):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(amp)):
                o, st = model(x[:, t:t + chunk], st)
            ps.append(o.float()[..., :2])
        p_fwd = torch.cat(ps, 1)

        if mir is not None and len(mir_set) > 0:
            msel_np = np.isin(rb_np, list(mir_set))
            if msel_np.any():
                msel = torch.from_numpy(msel_np).to(dev)
                xm = mir(x[msel], rb[msel]).half().float()
                model.tick_r = rb[msel]
                st_m = None
                ps_m = []
                for t in range(0, L, chunk):
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(amp)):
                        om, st_m = model(xm[:, t:t + chunk], st_m)
                    ps_m.append(om.float()[..., :2])
                p_mir = torch.cat(ps_m, 1).flip(-1)
                p_fwd[msel] = 0.5 * (p_fwd[msel] + p_mir)

        out[i:i + bs] = p_fwd.cpu().numpy()

    model.tick_r = old_tr
    if was_train:
        model.train()
    return out


def calc_exact_spread(x, tr_b, pq, wb, wa):
    """Exact integer spread_t in ticks on i0 (B, T) for ZHEAD-32 target alignment."""
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        T_ = x.shape[1]
        xc = torch.where(torch.isfinite(x[..., :22]), x[..., :22], torch.zeros_like(x[..., :22])).double()
        tab = pq[tr_b][:, None, :].expand(-1, T_, -1)
        def _gk(z):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            g0 = torch.gather(tab, 2, j)
            return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)
        b1 = _gk(xc[..., :11]) @ wb
        a1 = _gk(xc[..., 11:22]) @ wa
        return (-0.5 * (b1 + a1)).round().clamp(1.0, 16.0).float()


def calc_horizon_buckets(x, hzt):
    """Exact future wait-to-next-i0-quote-change buckets (B, L) and certainty mask (B, L) across full sequence."""
    B_, L_ = x.shape[:2]
    dev = x.device
    ev_ = x[..., 110] < -5.0
    ar_ = torch.arange(L_, device=dev)[None].expand(B_, L_)
    nx_ = torch.flip(torch.cummin(torch.flip(torch.where(ev_, ar_, torch.full_like(ar_, 10 * L_)), [1]), 1)[0], [1])
    nx_ = torch.cat([nx_[:, 1:], torch.full_like(nx_[:, :1], 10 * L_)], 1)
    tn_ = nx_ - ar_
    hb_ = sum((tn_ > th_).long() for th_ in hzt)
    kn_ = ((nx_ < 10 * L_) | (L_ - 1 - ar_ >= hzt[-1])).float()
    return hb_, kn_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--outdir', default='/dev/shm/agy_runs')
    ap.add_argument('--hid', type=int, default=192)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--cell', default='rglru-H192-k4-c1536-g80')
    ap.add_argument('--s_hid', type=int, default=48)
    ap.add_argument('--rk_hid', type=int, default=8)
    ap.add_argument('--inst_hid', type=int, default=128)
    ap.add_argument('--um_var', type=int, default=3)
    ap.add_argument('--fe_ver', type=int, default=8, choices=[5, 8])
    ap.add_argument('--odrop', type=float, default=0.04)
    ap.add_argument('--hz', type=int, default=0)
    ap.add_argument('--hzt', default='4,16,64,256')
    ap.add_argument('--hzg', type=float, default=1.0)
    ap.add_argument('--hzm', type=float, default=0.5)
    ap.add_argument('--tdb', type=float, default=1.0)
    ap.add_argument('--ema', type=float, default=0.995)
    ap.add_argument('--epochs', type=float, default=7.0)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.015)
    ap.add_argument('--mse', type=float, default=0.1)
    ap.add_argument('--wcw', type=float, default=1.0)
    ap.add_argument('--dist', type=float, default=1.0)
    ap.add_argument('--maskw', default='data/train_pm.npy')
    ap.add_argument('--maskfloor', type=float, default=0.1)
    ap.add_argument('--addvalid', default='v1')
    ap.add_argument('--vrep', type=int, default=3)
    ap.add_argument('--validonly', default='')
    ap.add_argument('--subset', default='')
    ap.add_argument('--nseq', type=int, default=0)
    ap.add_argument('--teacher', default='')
    ap.add_argument('--kd', type=float, default=0.0)
    ap.add_argument('--kdreg', default='')
    ap.add_argument('--mirror', default='')
    ap.add_argument('--pmirror', type=float, default=0.5)
    ap.add_argument('--mirreg', default='')
    ap.add_argument('--init', default='')
    ap.add_argument('--seed', type=int, default=96)
    ap.add_argument('--evals', type=int, default=4)
    ap.add_argument('--save_all_evals', type=int, default=0)
    ap.add_argument('--save_last', type=int, default=0)
    ap.add_argument('--amp', type=int, default=1)
    ap.add_argument('--fast', type=int, default=1)
    ap.add_argument('--graph', type=int, default=1)
    ap.add_argument('--max_batches', type=int, default=0)
    a = ap.parse_args()

    HZT = [int(v) for v in a.hzt.split(',') if v]
    if HZT:
        a.hz = len(HZT) + 1
    else:
        assert a.hz == 0, "Specify --hzt (e.g. --hzt 4,16,64,256) when using --hz > 0"

    if a.graph:
        a.fast = 1
    os.makedirs(a.outdir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = 'cuda'

    if a.fast:
        FASTSCAN[0] = True

    X, Y = load('train')
    VX, VY = load('valid')
    VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    sp = splits()
    fit = sp['fit']
    if a.nseq:
        fit = fit[:a.nseq]
    if a.subset:
        fit = np.sort(np.load(a.subset))
        print('subset', a.subset, len(fit), flush=True)

    UNIT = np.load(D + 'train_unit.npy')
    VUNIT = np.load(D + 'valid_unit.npy')
    UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    _r = np.argmin(np.abs(UNIT[:, None] - UNITS[None]), 1)
    vr_all = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)
    KDREG = np.array([float(v) for v in a.kdreg.split(',')], np.float32) if a.kdreg else None

    W = np.load(a.maskw, mmap_mode='r') if a.maskw else None
    T_arr = np.load(a.teacher, mmap_mode='r') if a.teacher else None
    VT_arr = np.load(a.teacher.replace('train_', 'valid_'), mmap_mode='r') if a.teacher else None

    if a.init:
        ck_init = torch.load(a.init, map_location='cpu', weights_only=False)
        dscale = np.asarray(ck_init['dscale'], dtype=np.float32)
        fe_ver = int(ck_init['cfg'].get('fe_ver', a.fe_ver))
    else:
        fe_ver = a.fe_ver
        dscale = compute_global_dscale(X, fit) if fe_ver == 5 else compute_regime_dscale(X, fit, _r)

    torch.manual_seed(a.seed)
    model = WorldLOB8Net(
        dscale, hid=a.hid, layers=a.layers, cell=a.cell,
        s_hid=a.s_hid, rk_hid=a.rk_hid, inst_hid=a.inst_hid,
        um_var=a.um_var, odrop=a.odrop, hz=a.hz, fe_ver=fe_ver
    ).to(dev)
    model.tick_r = torch.zeros(a.bs, dtype=torch.long, device=dev)
    if a.odrop > 0.0:
        model.omask = torch.ones(a.bs, 1, a.hid, dtype=torch.float32, device=dev)

    edges15 = torch.tensor(EDGES, device=dev, dtype=torch.float32)
    edges32 = torch.tensor(Z32_V2_EDGES, device=dev, dtype=torch.float32)

    if a.init:
        sd_init = {k: v.to(dev) for k, v in ck_init['sd'].items()}
        model.load_state_dict(sd_init, strict=False)
        del ck_init, sd_init
    else:
        mir_set = set(int(v) for v in a.mirreg.split(',')) if (a.mirror and a.mirreg) else (set(range(4)) if a.mirror else set())
        for r_ in range(4):
            sel_ = fit[_r[fit] == r_][:400]
            ys_ = torch.from_numpy(np.array(Y[sel_][:, WARM:], dtype=np.float32)).to(dev).reshape(-1, 2).clamp(-CLIP, CLIP)
            for k in range(2):
                bk = torch.bucketize(ys_[:, k].contiguous(), edges15)
                cnt = torch.bincount(bk, minlength=15).float().clamp_min(1.0)
                m1 = torch.bincount(bk, weights=(ys_[:, k].abs() * ys_[:, k]).double(), minlength=15).float() / cnt
                m0 = torch.bincount(bk, weights=ys_[:, k].abs().double(), minlength=15).float() / cnt
                model.m1r[r_, k] = m1
                model.m0r[r_, k] = torch.where(m0 > 0, m0, torch.full_like(m0, 1e-3))
            if r_ in mir_set:
                m1_sym = 0.5 * (model.m1r[r_, 0] + model.m1r[r_, 1])
                m0_sym = 0.5 * (model.m0r[r_, 0] + model.m0r[r_, 1])
                model.m1r[r_, 0] = m1_sym
                model.m1r[r_, 1] = m1_sym
                model.m0r[r_, 0] = m0_sym
                model.m0r[r_, 1] = m0_sym

    dq_sp = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location=dev, weights_only=False)
    sp_pq = dq_sp['q'].double()
    sp_wb = (dq_sp['A0'][1] / dq_sp['nw']).double()
    sp_wa = (dq_sp['A1'][1] / dq_sp['nw']).double()

    _va = {'': np.zeros(0, int), 'v1': sp['v1'], 'v2': sp['v2'], 'all': np.arange(1873)}[a.addvalid]
    nb_steps = int((len(fit) + len(_va)) / a.bs * a.epochs) if not a.validonly else int((1873 if a.validonly == 'all' else 936) / a.bs * a.epochs)
    if a.max_batches > 0:
        nb_steps = min(nb_steps, a.max_batches)
    nch = L // a.chunk
    total = nb_steps * nch

    decay_ids = model.weight_decay_param_ids()
    decay_params = [p for p in model.parameters() if p.requires_grad and id(p) in decay_ids]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and id(p) not in decay_ids]

    print(
        a, 'params:', sum(p.numel() for p in model.parameters()),
        f'(decay={sum(p.numel() for p in decay_params)}, nodecay={sum(p.numel() for p in nodecay_params)})',
        'nb_steps:', nb_steps, flush=True
    )

    opt = torch.optim.AdamW(
        [{'params': decay_params, 'weight_decay': a.wd},
         {'params': nodecay_params, 'weight_decay': 0.0}],
        lr=a.lr, betas=(0.9, 0.999), fused=bool(a.fast)
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05, anneal_strategy='cos', final_div_factor=50)

    ema_params = [p.detach().clone().float() for p in model.parameters()] if a.ema > 0 else None

    def _ce_std(lg, yy, ed):
        return sum(torch.nn.functional.cross_entropy(lg[:, k], torch.bucketize(yy[:, k].contiguous(), ed), reduction='none') for k in range(2))

    _wcl = wcorr_loss
    _cel = _ce_std

    pool = np.concatenate([fit] + [-1 - _va] * a.vrep)
    if a.validonly:
        pool = -1 - (np.arange(1873) if a.validonly == 'all' else sp['v1'])

    def producer(q_out):
        r = np.random.RandomState(a.seed)
        order = []
        for _ in range(nb_steps):
            if len(order) < a.bs:
                order = list(r.permutation(pool))
            idx = np.sort(order[:a.bs])
            order = order[a.bs:]
            ti = idx[idx >= 0]
            vi = np.sort(-1 - idx[idx < 0])
            xs = [np.array(X[ti], dtype=np.float32)] if len(ti) else []
            ys = [np.array(Y[ti], dtype=np.float32)] if len(ti) else []
            ws = ([np.array(W[ti], dtype=np.float32)] if len(ti) else []) if W is not None else None
            if len(vi):
                xs.append(np.array(VX[vi], dtype=np.float32))
                ys.append(np.array(VY[vi], dtype=np.float32))
                if ws is not None:
                    ws.append(np.array(VM[vi], dtype=np.float32))
            item = [torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))]
            item.append(torch.from_numpy(np.concatenate(ws)) if ws is not None else None)
            if T_arr is not None:
                ts = ([np.array(T_arr[ti], dtype=np.float32)] if len(ti) else []) + ([np.array(VT_arr[vi], dtype=np.float32)] if len(vi) else [])
                item.append(torch.from_numpy(np.concatenate(ts)))
            else:
                item.append(None)
            us = np.concatenate(([UNIT[ti]] if len(ti) else []) + ([VUNIT[vi]] if len(vi) else [])).astype(np.float32)
            item.append(us)
            q_out.put(item)
        q_out.put(None)

    q = queue.Queue(6)
    threading.Thread(target=producer, args=(q,), daemon=True).start()

    MIR = None
    MREG = None
    if a.mirror == 'exact':
        from mirror import MirrorT
        MIR = MirrorT().to(dev)
        if a.mirreg:
            MREG = torch.zeros(4, dtype=torch.bool, device=dev)
            MREG[[int(v) for v in a.mirreg.split(',')]] = True

    @torch.no_grad()
    def evaluate_with_ema():
        backup = None
        if ema_params is not None:
            backup = [p.detach().clone() for p in model.parameters()]
            for p, ep in zip(model.parameters(), ema_params):
                p.copy_(ep.to(p.dtype))
        out = {}
        ebs = int(os.environ.get('CX_EVAL_BS', '16'))
        P_all = {}
        for k in ('v1', 'v2'):
            idx = sp[k]
            P = predict_wlob8(model, VX, idx, bs=ebs, dev=dev, amp=bool(a.amp))
            P_all[k] = P
            y_ = np.asarray(VY[idx])
            m_ = np.asarray(VM[idx])
            out[k] = round(float(score(y_, P, m_)[0]), 5)
            out[k + '_t'] = [round(v, 4) for v in score(y_, P, m_)[1]]
            out[k + '_all'] = round(float(score(y_, P)[0]), 5)
            if k == 'v2':
                rk_v2 = vr_all[idx]
                out['v2_r'] = [round(float(score(y_[rk_v2 == r_], P[rk_v2 == r_], m_[rk_v2 == r_])[0]), 5) for r_ in range(4)]
        if a.addvalid == '':
            P_full = np.zeros((1873, L, 2), np.float32)
            P_full[sp['v1']] = P_all['v1']
            P_full[sp['v2']] = P_all['v2']
            y_full = np.asarray(VY[:], dtype=np.float32)
            m_full = np.asarray(VM[:], dtype=np.float32)
            out['oop_all'] = round(float(score(y_full, P_full, m_full)[0]), 5)
            out['oop_r'] = [round(float(score(y_full[vr_all == r_], P_full[vr_all == r_], m_full[vr_all == r_])[0]), 5) for r_ in range(4)]
        ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if backup is not None:
            for p, bp in zip(model.parameters(), backup):
                p.copy_(bp)
        torch.cuda.empty_cache()
        return out, ema_sd

    _tmap = torch.utils._pytree.tree_map
    nb_tot = WorldLOB8Net.NB_TOT
    nb2 = 2 * nb_tot

    class GraphStep:
        def __init__(s):
            s.ok = False

        def _load(s, c, F):
            sl = slice(c * a.chunk, (c + 1) * a.chunk)
            s.sx.copy_(F['x'][:, sl])
            s.syz.copy_(F['yz'][:, sl])
            s.syt.copy_(F['yt'][:, sl])
            s.sw.copy_(F['w'][:, sl])
            s.srw.copy_(F['rw'][:, sl].reshape(-1))
            if a.hz > 0:
                s.shb.copy_(F['hb'][:, sl])
                s.skn.copy_(F['kn'][:, sl].reshape(-1))
            if s.kd:
                s.stt.copy_(F['tt'][:, sl])
                s.swk.copy_(F['wk'][:, sl].reshape(-1, 1))

        def _body(s, first):
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):
                o, ns = model(s.sx, None if first else s.state)
            ns = detach(ns)
            o = o.float()
            oo = o[..., :2].reshape(-1, 2)
            yz = s.syz.reshape(-1, 2)
            yt = s.syt.reshape(-1, 2)
            ww = s.sw.reshape(-1, 2)
            srw_ = s.srw

            if a.hz > 0:
                B_, C_ = s.sx.shape[:2]
                H_ = a.hz
                oa = o[..., 2:2 + nb2].reshape(-1, 2, nb_tot)
                lgc_ = o[..., 2 + nb2:2 + nb2 + H_ * nb2].reshape(B_, C_, H_, 2, nb_tot)
                gl_ = o[..., 2 + nb2 + H_ * nb2:]
                lgh_ = torch.gather(lgc_, 2, s.shb[..., None, None, None].expand(B_, C_, 1, 2, nb_tot)).squeeze(2).reshape(-1, 2, nb_tot)
                rhoh_ = torch.where(s.shb == H_ - 1, torch.full((), a.tdb, device=dev), torch.ones((), device=dev)).reshape(-1)
                ce_comp = 0.5 * (_cel(lgh_[..., :15], yt, edges15) + _cel(lgh_[..., 15:], yz, edges32))
                ce_gate = torch.nn.functional.cross_entropy(gl_.reshape(-1, H_), s.shb.reshape(-1), reduction='none')
                hzl_ = ((rhoh_ * ce_comp + a.hzg * ce_gate) * s.srw * s.skn).sum() / s.srw.sum()
                if a.tdb != 1.0:
                    ww = ww * rhoh_[:, None]
                    srw_ = s.srw * rhoh_
                ce_marg = 0.5 * (_cel(oa[..., :15], yt, edges15) + _cel(oa[..., 15:], yz, edges32))
                loss_dist = a.dist * (a.hzm * (ce_marg * srw_).sum() / s.srw.sum() + hzl_)
            else:
                oa = o[..., 2:2 + nb2].reshape(-1, 2, nb_tot)
                ce_ = 0.5 * (_cel(oa[..., :15], yt, edges15) + _cel(oa[..., 15:], yz, edges32))
                loss_dist = a.dist * (ce_ * srw_).sum() / s.srw.sum()

            loss = a.wcw * _wcl(oo, yt, ww) + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8) + loss_dist
            if s.kd:
                loss = loss + a.kd * (s.swk * (oo - s.stt.reshape(-1, 2)) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            return loss.detach(), ns

        def batch(s, x, y, w, M2, tch, kdr, yz, hb=None, kn=None):
            B, Lb = x.shape[:2]
            m2 = (a.maskfloor + M2) if M2 is not None else torch.ones(B, Lb, device=dev)
            warm_m = (torch.arange(Lb, device=dev) >= WARM)[None].float()
            F = dict(x=x, yz=yz, w=w, yt=y, rw=m2 * warm_m)
            if a.hz > 0:
                F['hb'] = hb
                F['kn'] = kn
            kd = tch is not None and a.kd > 0
            if kd:
                F['tt'] = tch.clamp(-CLIP, CLIP)
                F['wk'] = m2 * (kdr[:, None] if kdr is not None else 1.0) * warm_m
            tl = torch.zeros((), device=dev)
            c0 = 0
            if not s.ok:
                s.kd = kd
                z = lambda *sh: torch.zeros(*sh, device=dev)
                C = a.chunk
                s.sx = z(B, C, x.shape[2])
                s.syz = z(B, C, 2)
                s.syt = z(B, C, 2)
                s.sw = z(B, C, 2)
                s.srw = z(B * C)
                s.stt = z(B, C, 2)
                s.swk = z(B * C, 1)
                if a.hz > 0:
                    s.shb = torch.zeros(B, C, dtype=torch.long, device=dev)
                    s.skn = z(B * C)
                s.params = list(model.parameters())
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for c, first in ((0, True), (1, False)):
                        for p in s.params:
                            p.grad = None
                        s._load(c, F)
                        l, ns = s._body(first)
                        opt.step()
                        sched.step()
                        tl += l
                        s.state = _tmap(lambda v: v.clone() if v is not None else None, ns)
                torch.cuda.current_stream().wait_stream(st)
                s.g = {}
                gpool = torch.cuda.graph_pool_handle()
                for first in (True, False):
                    for p in s.params:
                        p.grad = None
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=gpool, capture_error_mode='thread_local'):
                        l, ns = s._body(first)
                        _tmap(lambda d, v: d.copy_(v) if d is not None else None, s.state, ns)
                    s.g[first] = (g, l, [p.grad for p in s.params])
                s.ok = True
                c0 = 2
                print('graph: captured first-chunk and continuing-chunk steps', flush=True)
            for c in range(c0, Lb // a.chunk):
                s._load(c, F)
                g, l, gr = s.g[c == 0]
                g.replay()
                for p, gp in zip(s.params, gr):
                    p.grad = gp
                opt.step()
                sched.step()
                tl += l
            return tl

    GS = GraphStep() if a.graph else None
    t0 = time.time()
    best = -1.0
    hist = []
    drop_rng = torch.Generator(device=dev)
    drop_rng.manual_seed(a.seed + 1337)

    for b in range(nb_steps):
        item = q.get()
        x = item[0].to(dev, non_blocking=True).float()
        y_raw = item[1].to(dev, non_blocking=True).float()
        y = y_raw.clamp(-CLIP, CLIP)
        M2 = item[2].to(dev, non_blocking=True).float() if item[2] is not None else None
        tch = item[3].to(dev, non_blocking=True).float() if item[3] is not None else None
        us = item[4]
        rg_np = np.argmin(np.abs(us[:, None] - UNITS[None]), 1)
        tr_b = torch.from_numpy(rg_np).to(dev)
        kdr = torch.from_numpy(KDREG[rg_np]).to(dev) if KDREG is not None else None

        if MIR is not None:
            sel = torch.rand(x.shape[0], device=dev, generator=drop_rng) < a.pmirror
            if MREG is not None:
                sel = sel & MREG[tr_b]
            if bool(sel.any()):
                x[sel] = MIR(x[sel], tr_b[sel]).half().float()
                y_raw[sel] = y_raw[sel].flip(-1)
                y[sel] = y[sel].flip(-1)
                if tch is not None:
                    tch[sel] = tch[sel].flip(-1)

        w = y.abs()
        if M2 is not None:
            w = w * (a.maskfloor + M2)[..., None]
        w[:, :WARM] = 0

        model.train()
        model.tick_r.copy_(tr_b)
        if a.odrop > 0.0 and model.omask is not None:
            keep = 1.0 - a.odrop
            model.omask.copy_((torch.rand(x.shape[0], 1, a.hid, device=dev, generator=drop_rng) < keep).float() / keep)

        tu = torch.from_numpy(UNITS[rg_np]).to(dev)[:, None, None]
        sp_cur = calc_exact_spread(x, tr_b, sp_pq, sp_wb, sp_wa)
        yz = y_raw / tu + sp_cur[..., None]
        hb, kn = calc_horizon_buckets(x, HZT) if a.hz > 0 else (None, None)

        if GS is not None:
            tl = GS.batch(x, y, w, M2, tch, kdr, yz, hb=hb, kn=kn)
        else:
            state = None
            tl = 0.0
            m2 = (a.maskfloor + M2) if M2 is not None else torch.ones(x.shape[0], L, device=dev)
            warm_m = (torch.arange(L, device=dev) >= WARM)[None].float()
            rw_all = m2 * warm_m
            for c in range(nch):
                sl = slice(c * a.chunk, (c + 1) * a.chunk)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(a.amp)):
                    o, state = model(x[:, sl], state)
                state = detach(state)
                o = o.float()
                oo = o[..., :2].reshape(-1, 2)
                yzc = yz[:, sl].reshape(-1, 2)
                yt = y[:, sl].reshape(-1, 2)
                ww = w[:, sl].reshape(-1, 2)
                srw = rw_all[:, sl].reshape(-1)
                srw_ = srw
                if a.hz > 0:
                    B_, C_ = x.shape[0], a.chunk
                    H_ = a.hz
                    oa = o[..., 2:2 + nb2].reshape(-1, 2, nb_tot)
                    lgc_ = o[..., 2 + nb2:2 + nb2 + H_ * nb2].reshape(B_, C_, H_, 2, nb_tot)
                    gl_ = o[..., 2 + nb2 + H_ * nb2:]
                    shb = hb[:, sl]
                    skn = kn[:, sl].reshape(-1)
                    lgh_ = torch.gather(lgc_, 2, shb[..., None, None, None].expand(B_, C_, 1, 2, nb_tot)).squeeze(2).reshape(-1, 2, nb_tot)
                    rhoh_ = torch.where(shb == H_ - 1, torch.full((), a.tdb, device=dev), torch.ones((), device=dev)).reshape(-1)
                    ce_comp = 0.5 * (_cel(lgh_[..., :15], yt, edges15) + _cel(lgh_[..., 15:], yzc, edges32))
                    ce_gate = torch.nn.functional.cross_entropy(gl_.reshape(-1, H_), shb.reshape(-1), reduction='none')
                    hzl_ = ((rhoh_ * ce_comp + a.hzg * ce_gate) * srw * skn).sum() / srw.sum()
                    if a.tdb != 1.0:
                        ww = ww * rhoh_[:, None]
                        srw_ = srw * rhoh_
                    ce_marg = 0.5 * (_cel(oa[..., :15], yt, edges15) + _cel(oa[..., 15:], yzc, edges32))
                    loss_dist = a.dist * (a.hzm * (ce_marg * srw_).sum() / srw.sum() + hzl_)
                else:
                    oa = o[..., 2:2 + nb2].reshape(-1, 2, nb_tot)
                    ce_ = 0.5 * (_cel(oa[..., :15], yt, edges15) + _cel(oa[..., 15:], yzc, edges32))
                    loss_dist = a.dist * (ce_ * srw_).sum() / srw.sum()

                loss = a.wcw * _wcl(oo, yt, ww) + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8) + loss_dist
                if tch is not None and a.kd > 0:
                    wk = (m2 * (kdr[:, None] if kdr is not None else 1.0) * warm_m)[:, sl].reshape(-1, 1)
                    loss = loss + a.kd * (wk * (oo - tch[:, sl].clamp(-CLIP, CLIP).reshape(-1, 2)) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tl += float(loss.detach())

        if ema_params is not None:
            with torch.no_grad():
                dec = a.ema if a.init else min(a.ema, (1.0 + b) / (10.0 + b))
                torch._foreach_mul_(ema_params, dec)
                torch._foreach_add_(ema_params, [p.detach().float() for p in model.parameters()], alpha=1.0 - dec)

        if b % 25 == 0:
            vram = torch.cuda.max_memory_reserved() / 1e9
            print(f'b {b}/{nb_steps} loss {float(tl) / nch:.4f} lr {sched.get_last_lr()[0]:.2e} vram {vram:.2f}G t {time.time() - t0:.1f}s', flush=True)
        if a.evals > 0 and ((b + 1) % max(1, nb_steps // a.evals) == 0 or b == nb_steps - 1):
            e, ema_sd = evaluate_with_ema()
            e['b'] = b
            e['t'] = round(time.time() - t0, 1)
            hist.append(e)
            print('EVAL', json.dumps(e), flush=True)
            ckpt = dict(sd=ema_sd, cfg=model.cfg, dscale=dscale, hist=hist)
            ev_i = len(hist)
            if a.save_all_evals and ev_i >= 2 and b < nb_steps - 2:
                qp = os.path.join(a.outdir, f'{a.name}_ev{ev_i}.pt')
                torch.save(ckpt, qp + '.tmp')
                os.replace(qp + '.tmp', qp)
            best_key = 'oop_all' if (a.addvalid == '' and 'oop_all' in e) else 'v1'
            if e[best_key] >= best:
                best = e[best_key]
                tmp_p = os.path.join(a.outdir, f'{a.name}.pt.tmp')
                fin_p = os.path.join(a.outdir, f'{a.name}.pt')
                torch.save(ckpt, tmp_p)
                os.replace(tmp_p, fin_p)
            if a.save_last and b == nb_steps - 1:
                lp = os.path.join(a.outdir, f'{a.name}_last.pt')
                torch.save(ckpt, lp + '.tmp')
                os.replace(lp + '.tmp', lp)

    print(f'DONE best {best_key if hist else "score"} {best}', flush=True)


if __name__ == '__main__':
    main()
