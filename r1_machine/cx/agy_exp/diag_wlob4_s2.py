"""Fast 90-second forensic diagnostic on s2 GPU for WorldLOB4 design:
1. Inspects RGLRUv3 gate distribution (kf -> tau) and hidden-state |h_t| drift across real quiet stretches
   (age 0..20, 20..100, 100..300, 300..1000, >=1000) AND synthetic 5,000-row book freeze on PW3AF_s96 & PW3BF_s300.
2. Fine-grained Out-of-Period (solo-train -> valid, 1873 seqs) breakdown of WLOB3HZST vs QD across:
   - quote age buckets: [0..20, 20..100, 100..300, 300..1000, >=1000]
   - future wait (tonext) buckets: [0..4, 5..16, 17..64, 65..256, >256]
3. Tests whether linear predictive signal exists in our proposed WorldLOB4 new physical features on residuals (Y - P_WL3):
   - Self-normalized unabsorbed i1 move Z_lead = S_e1 / sqrt(Q_e1 + 4), D_lead = tanh(S_e1 / 8)
   - Long-horizon tau=2048 cointegration flow (EMA_2048(e1 - e0), EMA_2048(ofi1), EMA_2048(ofi0))
   - Quote-event-clocked swing state (N_ev = 2, 8, 32 quote moves of e0, e1, spread, trade sweep)
"""
import math
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, WARM, CLIP, load, splits, score, FASTSCAN
from agy_exp.models_v3 import WorldLOB3Net

FASTSCAN[0] = True
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)


def load_wlob3(path, dev='cuda'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    cfg.pop('arch', None)
    m = WorldLOB3Net(ck['dscale'], **cfg).to(dev)
    m.load_state_dict(ck['sd'])
    m.eval()
    return m


@torch.no_grad()
def inspect_gates_and_freeze(dev='cuda'):
    print('=== [1] GATE TAU DISTRIBUTION & 5000-ROW FREEZE DRIFT ===', flush=True)
    VX, _ = load('valid')
    vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    for nm, reg_test in [('PW3AF_s96', 0), ('PW3AF_s96', 2), ('PW3BF_s300', 3), ('WLOB3HZST_s300', 3)]:
        p = f'/dev/shm/agy_r2/{nm}.pt'
        m = load_wlob3(p, dev)
        for li, cell in enumerate(m.rnn.cells):
            b_kf = cell.lin.bias[:cell.H].detach().cpu().numpy()
            taus = 1.0 + np.exp(np.clip(b_kf, -20, 15))
            q = np.percentile(taus, [10, 50, 75, 90, 99, 100])
            print(f'  {nm} L{li} bias-tau percentiles [10,50,75,90,99,max]: {[round(float(x),1) for x in q]}')

        sel = np.flatnonzero(vreg == reg_test)[:8]
        x = torch.from_numpy(np.asarray(VX[sel])).to(dev).float()
        # Synthetic freeze: from t=2000..7000, hold i0 & i1 book fixed, set a6 (col 110) > -5 (no quote change), dx=0
        x_frz = x.clone()
        frozen_row = x_frz[:, 2000:2001, :].clone()
        frozen_row[..., 110] = 0.0   # no quote change sentinel
        frozen_row[..., 48:52] = -5.199  # no i0 trade
        frozen_row[..., 100:104] = -5.199  # no i1 trade
        x_frz[:, 2001:7001, :] = frozen_row.expand(-1, 5000, -1)

        m.tick_r = torch.full((len(sel),), reg_test, dtype=torch.long, device=dev)
        side_f, pairs, glob_f, spr, _ = m.wfe(x_frz[:, :7500], m.tick_r, None)
        f_sp = m.spatial(side_f, pairs, glob_f)
        cur = m.rnn.inp(f_sp)
        h_stats = []
        for li in range(m.rnn.layers):
            u = m.rnn.n1[li](cur)
            c0 = torch.zeros(len(sel), m.rnn.K - 1, m.rnn.d, device=dev, dtype=u.dtype)
            u, _ = m.rnn._conv(li, u, c0)
            cell = m.rnn.cells[li]
            kf, ki, hx, gz = torch.nn.functional.linear(u.float(), cell.lin.weight.float(), cell.lin.bias.float()).chunk(4, dim=-1)
            kf_c = kf.clamp(-20.0, 11.0)
            a = torch.sigmoid(kf_c)
            oma2 = (torch.sigmoid(-kf_c) * (1.0 + a)).clamp_min(1e-7)
            b = torch.sqrt(oma2) * (torch.sigmoid(ki) * torch.tanh(hx))
            from agy_exp.models_v3 import _fast_linscan_v3
            h = _fast_linscan_v3(a, b, torch.zeros(len(sel), cell.H, device=dev))
            yg = h * torch.nn.functional.silu(gz)
            cur = cur + cell.out(yg)
            cur = cur + m.rnn.mlps[li](m.rnn.n2[li](cur))
            # Check |h| at t=1999 (pre-freeze), t=2300 (+300), t=3000 (+1000), t=7000 (+5000)
            pts = [1999, 2300, 3000, 7000]
            mx = [round(float(h[:, t].abs().max().item()), 3) for t in pts]
            rms = [round(float(h[:, t].pow(2).mean().sqrt().item()), 3) for t in pts]
            h_stats.append((li, mx, rms))
        out, _ = m(x_frz[:, :7500], None)
        p_frz = out[..., :2]
        p_rms = [round(float(p_frz[:, t].pow(2).mean().sqrt().item()), 4) for t in [1999, 2300, 3000, 7000]]
        print(f'  {nm} (r{reg_test}) 5000-row freeze pred_rms@[0,300,1k,5k]={p_rms}')
        for li, mx, rms in h_stats:
            print(f'    L{li} h_max={mx} | h_rms={rms}', flush=True)


@torch.no_grad()
def diag_out_of_period_and_features(dev='cuda'):
    print('\n=== [2] OUT-OF-PERIOD (SOLO-TRAIN -> VALID) AGE x WAIT BREAKDOWN ===', flush=True)
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:])
    yv = np.asarray(VY[:])
    vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    N = len(VX)

    # Exact quote age & future wait (tonext) from col 110 sentinel (< -5.0)
    ages = np.zeros((N, L), np.int32)
    tonext = np.zeros((N, L), np.int32)
    for i in range(0, N, 128):
        x110 = np.asarray(VX[i:i+128, :, 110], np.float32)
        ev = (x110 < -5.0)
        B_ = len(x110)
        idx = np.broadcast_to(np.arange(L, dtype=np.int32)[None, :], (B_, L))
        last_ev = np.maximum.accumulate(np.where(ev, idx, 0), axis=1)
        ages[i:i+128] = idx - last_ev
        nxt = np.minimum.accumulate(np.where(ev[:, ::-1], idx[:, ::-1], 10 * L), axis=1)[:, ::-1]
        nxt_sh = np.concatenate([nxt[:, 1:], np.full((B_, 1), 10 * L, dtype=np.int32)], axis=1)
        tonext[i:i+128] = np.minimum(nxt_sh - idx, 10000)

    # Predict 3-seed WLOB3HZST (1-view, as in C student!) and 3-seed QD
    p_wl3 = np.zeros((N, L, 2), np.float32)
    for s in (300, 400, 500):
        m = load_wlob3(f'/dev/shm/agy_r2/WLOB3HZST_s{s}.pt', dev)
        for i in range(0, N, 24):
            xb = torch.from_numpy(np.asarray(VX[i:i+24])).to(dev).float()
            m.tick_r = torch.from_numpy(vreg[i:i+24]).to(dev)
            st = None
            ps = []
            for t in range(0, L, 2500):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o, st = m(xb[:, t:t+2500], st)
                ps.append(o[..., :2].float())
            p_wl3[i:i+24] += (1.0 / 3.0) * torch.cat(ps, 1).cpu().numpy()

    p_qd = np.zeros((N, L, 2), np.float32)
    for s in (300, 400, 500):
        ck = torch.load(f'/dev/shm/agy_r2/QD_s{s}.pt', map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg'])
        qtd_ = cfg.get('qtd', 1)
        mq = common.Net(ck['dscale'], **{**cfg, 'qtd': qtd_}).to(dev)
        mq.load_state_dict(ck['sd'])
        mq.eval()
        for i in range(0, N, 32):
            xb = torch.from_numpy(np.asarray(VX[i:i+32])).to(dev).float()
            rt = torch.from_numpy(vreg[i:i+32]).to(dev)
            if getattr(mq.feat, 'qtd', 0):
                mq.feat.um.reg_r = rt
            if getattr(mq, 'tick', 0):
                mq.tick_r = rt
            st = None
            ps = []
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o, st = common.Net.forward(mq, xb[:, t:t+5000], st)
                ps.append(o[..., :2].float())
            p_qd[i:i+32] += (1.0 / 3.0) * torch.cat(ps, 1).cpu().numpy()

    for r in range(4):
        sr = (vreg == r)
        print(f'\n--- Regime r{r} (n={int(sr.sum())}) ---')
        for lbl, lo, hi in [('age 0..20', 0, 20), ('age 20..100', 20, 100), ('age 100..300', 100, 300), ('age 300..1000', 300, 1000), ('age >=1000', 1000, 99999)]:
            msk = VM[sr] & (ages[sr] >= lo) & (ages[sr] < hi)
            if msk[:, WARM:].sum() < 50:
                continue
            s_q = score(yv[sr], p_qd[sr], msk)[0]
            s_w = score(yv[sr], p_wl3[sr], msk)[0]
            s_b = score(yv[sr], 0.5 * p_qd[sr] + 0.5 * p_wl3[sr], msk)[0]
            w_sh = np.abs(np.clip(yv[sr][:, WARM:][msk[:, WARM:]], -CLIP, CLIP)).sum() / np.abs(np.clip(yv[sr][:, WARM:][VM[sr][:, WARM:]], -CLIP, CLIP)).sum()
            print(f'  {lbl:<14s} (w={100*w_sh:5.1f}%): QD={s_q:.4f}  WL3={s_w:.4f} ({s_w-s_q:+.4f})  50/50={s_b:.4f} ({s_b-max(s_q,s_w):+.4f})')

        for lbl, lo, hi in [('wait 0..4', 0, 5), ('wait 5..16', 5, 17), ('wait 17..64', 17, 65), ('wait 65..256', 65, 257), ('wait >256', 257, 99999)]:
            msk = VM[sr] & (tonext[sr] >= lo) & (tonext[sr] < hi)
            if msk[:, WARM:].sum() < 50:
                continue
            s_q = score(yv[sr], p_qd[sr], msk)[0]
            s_w = score(yv[sr], p_wl3[sr], msk)[0]
            w_sh = np.abs(np.clip(yv[sr][:, WARM:][msk[:, WARM:]], -CLIP, CLIP)).sum() / np.abs(np.clip(yv[sr][:, WARM:][VM[sr][:, WARM:]], -CLIP, CLIP)).sum()
            print(f'  {lbl:<14s} (w={100*w_sh:5.1f}%): QD={s_q:.4f}  WL3={s_w:.4f} ({s_w-s_q:+.4f})')

    # [3] Check exact residual correlation on r0/r1/r2 quiet stretches (age >= 100) for Z_lead & tau=2048 e1-e0!
    print('\n=== [3] RESIDUAL SIGNAL OF Z_LEAD & TAU=2048 FLOW ON QUIET CELLS (age>=100) ===', flush=True)
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location=dev, weights_only=False)
    pq = dq['q'].double()
    pA0 = (dq['A0'] / dq['nw']).double()
    from agy_exp.models_v3 import _fast_linscan_v3
    for r in range(4):
        sr_idx = np.flatnonzero(vreg == r)
        zs, ds, f2048, ev_sw, res_d, wt_d = [], [], [], [], [], []
        for ii in range(0, len(sr_idx), 32):
            sub = sr_idx[ii:ii+32]
            xb = torch.from_numpy(np.asarray(VX[sub])).to(dev)
            xc = torch.where(torch.isfinite(xb), xb, torch.zeros_like(xb)).double()
            B_, T_, _ = xc.shape
            pt = pq[r][None, None, :].expand(B_, T_, -1)
            def gk(z):
                pc = torch.special.ndtr(z) * 99.0
                j = pc.floor().clamp(0, 98).long()
                g0 = torch.gather(pt, 2, j)
                return g0 + (pc - j) * (torch.gather(pt, 2, j + 1) - g0)
            e0 = (gk(xc[..., 0:11]) @ pA0[0]).round().float()
            e1 = (gk(xc[..., 52:63]) @ pA0[0]).round().float()
            e0[:, 0] = 0.0
            e1[:, 0] = 0.0
            ev_q0 = (xb[..., 110].float() < -5.0).float()
            # Self-normalized unabsorbed i1 move since last i0 quote change
            a_u = (1.0 - ev_q0)[..., None].expand(B_, T_, 2) * 0.9995
            b_u = torch.stack([(1.0 - ev_q0) * e1, (1.0 - ev_q0) * (e1 * e1)], dim=-1)
            sq = _fast_linscan_v3(a_u, b_u, torch.zeros(B_, 2, device=dev))
            z_lead = (sq[..., 0] / torch.sqrt(sq[..., 1].clamp_min(0.0) + 4.0)).cpu().numpy()
            d_lead = torch.tanh(sq[..., 0] / 8.0).cpu().numpy()
            # tau=2048 e1 - e0
            a_2k = torch.full((B_, T_, 1), 2047.0 / 2048.0, device=dev)
            b_2k = ((e1 - e0) / math.sqrt(2048.0))[..., None]
            f_2k = _fast_linscan_v3(a_2k, b_2k, torch.zeros(B_, 1, device=dev)).squeeze(-1).cpu().numpy()
            # Event-clocked swing of i0 (last 8 quote changes)
            a_ev = (1.0 - ev_q0 / 8.0)[..., None]
            b_ev = (ev_q0 * e0 / 8.0)[..., None]
            sw8 = _fast_linscan_v3(a_ev, b_ev, torch.zeros(B_, 1, device=dev)).squeeze(-1).cpu().numpy()

            m_q = VM[sub] & (ages[sub] >= 100)
            m_q[:, :WARM] = False
            if m_q.any():
                # directional target y0 - y1 vs WL3 prediction (p0 - p1)
                ydir = np.clip(yv[sub][..., 0], -CLIP, CLIP) - np.clip(yv[sub][..., 1], -CLIP, CLIP)
                pdir = p_wl3[sub][..., 0] - p_wl3[sub][..., 1]
                w_ = np.abs(np.clip(yv[sub][..., 0], -CLIP, CLIP)) + np.abs(np.clip(yv[sub][..., 1], -CLIP, CLIP))
                zs.append(z_lead[m_q])
                ds.append(d_lead[m_q])
                f2048.append(f_2k[m_q])
                ev_sw.append(sw8[m_q])
                res_d.append((ydir - pdir)[m_q])
                wt_d.append(w_[m_q])
        if res_d:
            Z = np.concatenate(zs)
            D_ = np.concatenate(ds)
            F2 = np.concatenate(f2048)
            SW = np.concatenate(ev_sw)
            R = np.concatenate(res_d)
            W = np.concatenate(wt_d)
            def wc(u, v, w):
                um = (w * u).sum() / w.sum(); vm = (w * v).sum() / w.sum()
                return float((w * (u - um) * (v - vm)).sum() / np.sqrt((w * (u - um)**2).sum() * (w * (v - vm)**2).sum() + 1e-30))
            print(f'  r{r} (age>=100, n_rows={len(R)}): wcorr(res_WL3, Z_lead)={wc(Z,R,W):+.4f}  D_lead={wc(D_,R,W):+.4f}  flow2048={wc(F2,R,W):+.4f}  ev_swing8={wc(SW,R,W):+.4f}', flush=True)


if __name__ == '__main__':
    t0 = time.time()
    inspect_gates_and_freeze()
    diag_out_of_period_and_features()
    print(f'\nDIAG DONE in {time.time()-t0:.1f}s', flush=True)
