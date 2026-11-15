"""Training script for WorldLOBNet (leaves /workspace/cx/common.py and /workspace/cx/train.py untouched).
Matches train.py / job_inp.sh batch sampling, splits, losses, OneCycleLR, and GraphStep 1-to-1 for exact paired seed evaluation.
"""
import argparse, json, os, sys, time, threading, queue
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, NF, WARM, CLIP, load, splits, score, wcorr_loss, detach, FASTSCAN
from agy_exp.models import WorldLOBNet, Z32_EDGES


@torch.no_grad()
def predict_wlob(model, X, idx, bs=16, dev='cuda', chunk=2500, amp=True):
    model.eval()
    ridx = common._ridx(len(X))[np.asarray(idx)]
    old_tr = model.tick_r
    out = np.zeros((len(idx), L, 2), np.float32)
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(np.asarray(X[idx[i:i + bs]])).to(dev).float()
        model.tick_r = torch.from_numpy(ridx[i:i + bs]).to(dev)
        st = None
        ps = []
        for t in range(0, L, chunk):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(amp)):
                o, st = model(x[:, t:t + chunk], st)
            ps.append(o.float()[..., :2])
        out[i:i + bs] = torch.cat(ps, 1).cpu().numpy()
    model.tick_r = old_tr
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--outdir', default='runs')
    ap.add_argument('--hid', type=int, default=192)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--cell', default='mingru-H192-k4')
    ap.add_argument('--nb', type=int, default=32)
    ap.add_argument('--hskip', type=int, default=1)
    ap.add_argument('--drop', type=float, default=0.0)
    ap.add_argument('--epochs', type=float, default=8.0)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-2)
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
    ap.add_argument('--amp', type=int, default=1)
    ap.add_argument('--fast', type=int, default=1)
    ap.add_argument('--graph', type=int, default=1)
    ap.add_argument('--max_batches', type=int, default=0)
    a = ap.parse_args()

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
    KDREG = np.array([float(v) for v in a.kdreg.split(',')], np.float32) if a.kdreg else None

    W = np.load(a.maskw, mmap_mode='r') if a.maskw else None
    T_arr = np.load(a.teacher, mmap_mode='r') if a.teacher else None
    VT_arr = np.load(a.teacher.replace('train_', 'valid_'), mmap_mode='r') if a.teacher else None

    s_sample = np.asarray(X[fit[:64]]).astype(np.float32)
    dstd = np.diff(s_sample, axis=1).reshape(-1, NF).std(0)
    dscale = 1.0 / np.maximum(dstd, 1e-3)

    torch.manual_seed(a.seed)
    model = WorldLOBNet(dscale, hid=a.hid, layers=a.layers, cell=a.cell, nb=a.nb, hskip=a.hskip, drop=a.drop).to(dev)
    model.tick_r = torch.zeros(a.bs, dtype=torch.long, device=dev)
    if a.init:
        sd_init = torch.load(a.init, map_location=dev, weights_only=False)['sd']
        model.load_state_dict(sd_init, strict=False)

    dq_sp = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location=dev, weights_only=False)
    sp_pq = dq_sp['q'].double()
    sp_wb = (dq_sp['A0'][1] / dq_sp['nw']).double()
    sp_wa = (dq_sp['A1'][1] / dq_sp['nw']).double()
    edges = torch.tensor(Z32_EDGES, device=dev, dtype=torch.float32)

    _va = {'': np.zeros(0, int), 'v1': sp['v1'], 'v2': sp['v2'], 'all': np.arange(1873)}[a.addvalid]
    nb_steps = int((len(fit) + len(_va)) / a.bs * a.epochs) if not a.validonly else int((1873 if a.validonly == 'all' else 936) / a.bs * a.epochs)
    if a.max_batches > 0:
        nb_steps = min(nb_steps, a.max_batches)
    nch = L // a.chunk
    total = nb_steps * nch

    print(a, 'params:', sum(p.numel() for p in model.parameters()), 'nb_steps:', nb_steps, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999), fused=bool(a.fast))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05, anneal_strategy='cos', final_div_factor=50)

    def _ce_std(lg, yy, ed):
        return sum(torch.nn.functional.cross_entropy(lg[:, k], torch.bucketize(yy[:, k].contiguous(), ed), reduction='none') for k in range(2))

    # Do not use torch.compile on main/s2 to avoid /tmp torchinductor cache writes on full root disks; math is tiny & inside CUDA graph!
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
            xs = [np.asarray(X[ti])] if len(ti) else []
            ys = [np.asarray(Y[ti])] if len(ti) else []
            ws = ([np.asarray(W[ti]).astype(np.float32)] if len(ti) else []) if W is not None else None
            if len(vi):
                xs.append(np.asarray(VX[vi]))
                ys.append(np.asarray(VY[vi]))
                if ws is not None:
                    ws.append(np.asarray(VM[vi]).astype(np.float32))
            item = [torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))]
            item.append(torch.from_numpy(np.concatenate(ws)) if ws is not None else None)
            if T_arr is not None:
                ts = ([np.asarray(T_arr[ti])] if len(ti) else []) + ([np.asarray(VT_arr[vi])] if len(vi) else [])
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

    def evaluate():
        out = {}
        ebs = int(os.environ.get('CX_EVAL_BS', '16'))
        for k in ('v1', 'v2'):
            idx = sp[k]
            P = predict_wlob(model, VX, idx, bs=ebs, dev=dev, amp=bool(a.amp))
            y = np.asarray(VY[idx])
            m = np.asarray(VM[idx])
            out[k] = score(y, P, m)[0]
            out[k + '_t'] = [round(v, 4) for v in score(y, P, m)[1]]
            out[k + '_all'] = score(y, P)[0]
        torch.cuda.empty_cache()
        return out

    _tmap = torch.utils._pytree.tree_map

    class GraphStep:
        def __init__(s):
            s.ok = False

        def _load(s, c, F):
            sl = slice(c * a.chunk, (c + 1) * a.chunk)
            s.sx.copy_(F['x'][:, sl])
            s.sy.copy_(F['y'][:, sl])
            s.syt.copy_(F['yt'][:, sl])
            s.sw.copy_(F['w'][:, sl])
            s.srw.copy_(F['rw'][:, sl].reshape(-1))
            if s.kd:
                s.stt.copy_(F['tt'][:, sl])
                s.swk.copy_(F['wk'][:, sl].reshape(-1, 1))

        def _body(s, first):
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):
                o, ns = model(s.sx, None if first else s.state)
            ns = detach(ns)
            o = o.float()
            oa = o[..., 2:]
            oo = o[..., :2].reshape(-1, 2)
            yy = s.sy.reshape(-1, 2)
            yt = s.syt.reshape(-1, 2)
            ww = s.sw.reshape(-1, 2)
            loss = a.wcw * _wcl(oo, yt, ww) + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8)
            lg_ = oa.reshape(-1, 2, a.nb)
            ce_ = _cel(lg_, yy, edges)
            loss = loss + a.dist * (ce_ * s.srw).sum() / s.srw.sum()
            if s.kd:
                loss = loss + a.kd * (s.swk * (oo - s.stt.reshape(-1, 2)) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            return loss.detach(), ns

        def batch(s, x, y, w, M2, tch, kdr, yce):
            B, Lb = x.shape[:2]
            m2 = (a.maskfloor + M2) if M2 is not None else torch.ones(B, Lb, device=dev)
            F = dict(
                x=x, y=yce, w=w, yt=y,
                rw=m2 * (torch.arange(Lb, device=dev) >= WARM)[None].float()
            )
            kd = tch is not None and a.kd > 0
            if kd:
                F['tt'] = tch.clamp(-CLIP, CLIP)
                F['wk'] = m2 * (kdr[:, None] if kdr is not None else 1.0)
            tl = torch.zeros((), device=dev)
            c0 = 0
            if not s.ok:
                s.kd = kd
                z = lambda *sh: torch.zeros(*sh, device=dev)
                C = a.chunk
                s.sx = z(B, C, x.shape[2])
                s.sy = z(B, C, 2)
                s.syt = z(B, C, 2)
                s.sw = z(B, C, 2)
                s.srw = z(B * C)
                s.stt = z(B, C, 2)
                s.swk = z(B * C, 1)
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
                        s.state = _tmap(lambda v: v.clone(), ns)
                torch.cuda.current_stream().wait_stream(st)
                s.g = {}
                gpool = torch.cuda.graph_pool_handle()
                for first in (True, False):
                    for p in s.params:
                        p.grad = None
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=gpool, capture_error_mode='thread_local'):
                        l, ns = s._body(first)
                        _tmap(lambda d, v: d.copy_(v), s.state, ns)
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
            sel = torch.rand(x.shape[0], device=dev) < a.pmirror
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
        tu = torch.from_numpy(UNITS[rg_np]).to(dev)[:, None, None]
        sp_cur = calc_exact_spread(x, tr_b, sp_pq, sp_wb, sp_wa)
        yce = y_raw / tu + sp_cur[..., None]

        if GS is not None:
            tl = GS.batch(x, y, w, M2, tch, kdr, yce)
        else:
            state = None
            tl = 0.0
            m2 = (a.maskfloor + M2) if M2 is not None else torch.ones(x.shape[0], L, device=dev)
            rw_all = m2 * (torch.arange(L, device=dev) >= WARM)[None].float()
            for c in range(nch):
                sl = slice(c * a.chunk, (c + 1) * a.chunk)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(a.amp)):
                    o, state = model(x[:, sl], state)
                state = detach(state)
                o = o.float()
                oo = o[..., :2].reshape(-1, 2)
                oa = o[..., 2:].reshape(-1, 2, a.nb)
                yy = yce[:, sl].reshape(-1, 2)
                yt = y[:, sl].reshape(-1, 2)
                ww = w[:, sl].reshape(-1, 2)
                srw = rw_all[:, sl].reshape(-1)
                loss = a.wcw * _wcl(oo, yt, ww) + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8)
                loss = loss + a.dist * (_cel(oa, yy, edges) * srw).sum() / srw.sum()
                if tch is not None and a.kd > 0:
                    wk = (m2 * (kdr[:, None] if kdr is not None else 1.0))[:, sl].reshape(-1, 1)
                    loss = loss + a.kd * (wk * (oo - tch[:, sl].clamp(-CLIP, CLIP).reshape(-1, 2)) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tl += float(loss.detach())

        if b % 20 == 0:
            vram = torch.cuda.max_memory_reserved() / 1e9
            print(f'b {b}/{nb_steps} loss {float(tl) / nch:.4f} lr {sched.get_last_lr()[0]:.2e} vram {vram:.2f}G t {time.time() - t0:.1f}s', flush=True)
        if a.evals > 0 and ((b + 1) % max(1, nb_steps // a.evals) == 0 or b == nb_steps - 1):
            e = evaluate()
            e['b'] = b
            e['t'] = round(time.time() - t0, 1)
            hist.append(e)
            print('EVAL', json.dumps(e), flush=True)
            ckpt = dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist)
            torch.save(ckpt, os.path.join(a.outdir, f'{a.name}_last.pt'))
            if e['v1'] > best:
                best = e['v1']
                torch.save(ckpt, os.path.join(a.outdir, f'{a.name}.pt'))

    print('DONE best v1', best, flush=True)


if __name__ == '__main__':
    main()
