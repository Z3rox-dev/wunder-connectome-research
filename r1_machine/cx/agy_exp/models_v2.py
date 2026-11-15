"""WorldLOB v2: Bug-Fixed Exact Canonical LOB + Zero-Barcode Physics + Dual-Grid (15+32) Readout.

Fixes all three Wave-1 forensic issues while preserving exact row-by-row causality & CUDA-graph continuity:
  1. Bug A fixed: UnmixQ('/workspace/cx/runs/qtd_v4_sym.pt', variant=3) -> 0.0% saturation across r0..r3,
     Bid/Ask-symmetric rank-ordered sources, and smooth pnl_*.pt slot-4 levels for calm rows (sm >= 20).
  2. Bug B fixed: Exact trade side assignment X1 (buy ask) vs X2 (sell bid), signed zero-mean tr_diff,
     side-accurate touch depletion tr_hit_b / tr_hit_a, and walk-the-book sweep_b / sweep_a indicators.
  3. Bug C fixed: Eliminates slow sequence-barcode EMAs (tau=256..1024), static raw log-volumes, uncentered
     world_mem sum, input LayerNorm barcode amplification, and spatial highway skip (hskip=0). Replaces
     with instantaneous scale-free book-shape & L1-L3 cascade thinness + zero-mean differential World-Frame
     price-tape memory + event-reset stale-quote accumulators (reset at every i0 quote change).
  4. Dual-Grid Readout (47 bins/target = 15 y-space EDGES w/ per-regime empirical-Bayes m1r/m0r + 32
     full-range ZHEAD spread-equivariant tick barriers covering z in [-28, +30]).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import NF, CLIP, EDGES, UnmixQ, MinGRUNet


# Expanded ZHEAD-32 v2 grid: covers full negative even-integer support down to z=-28 (no r0 truncation!)
# and exact integer ticks 0..16 + wide-spread positive tail 18..30 (11 neg + 21 non-neg = 32 bins).
Z32_V2_GRID = (
    [-28.0, -22.0, -18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0]
    + [float(k) for k in range(0, 17)]
    + [18.0, 20.0, 24.0, 30.0]
)
Z32_V2_EDGES = (
    [-25.0, -20.0, -17.0, -15.0, -13.0, -11.0, -9.0, -7.0, -5.0, -3.0, -1.0]
    + [k + 0.5 for k in range(0, 16)]
    + [17.0, 19.0, 22.0, 27.0]
)
assert len(Z32_V2_GRID) == 32 and len(Z32_V2_EDGES) == 31


def _fast_linscan(a, b, h0):
    """Causal linear recurrence h_t = a_t * h_{t-1} + b_t; fused Triton kernel on GPU, exact fallback on CPU."""
    if b.is_cuda and common.FASTSCAN[0]:
        import linscan
        return linscan.linrec(a.float().contiguous(), b.float().contiguous(), h0.float().contiguous())
    B, T, H = b.shape
    af = a.float()
    bf = b.float()
    if (af <= 1e-8).any():
        # Exact sequential scan on CPU when exact zero resets (e.g., stale-quote reset) occur
        out = torch.empty(B, T, H, device=b.device, dtype=torch.float32)
        h = h0.float()
        for t in range(T):
            h = af[:, t] * h + bf[:, t]
            out[:, t] = h
        return out
    log_a = torch.log(af.clamp_min(1e-12))
    return common._signed_scan(log_a, bf, h0.float())


class WorldLOB2Frontend(nn.Module):
    """Zero-barcode, period-shift-invariant World-Frame LOB Frontend."""
    W_RING = 64
    OFFSETS = [-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12]  # 19 half-tick taps
    N_STALE = 7  # event-reset accumulators since last i0 quote change

    def __init__(self, dscale, um_var=3, stale2=None):
        super().__init__()
        self.um_var = um_var
        import os as _os
        self.stale2 = int(_os.environ.get('WLOB_STALE2', '0')) if stale2 is None else int(stale2)  # 1 = also keep UNDECAYED copies of the 7 event-reset accumulators (exact age / i1 catch-up in long quiet stretches)
        if self.stale2: self.N_STALE = 14
        self.register_buffer('dscale', torch.as_tensor(dscale, dtype=torch.float32))
        self.um = UnmixQ(f='/workspace/cx/runs/qtd_v4_sym.pt', variant=um_var)  # 176 dims, 0% saturation

        dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
        dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
        dd = torch.load('/workspace/cx/runs/qdp.pt', map_location='cpu', weights_only=False)

        L = torch.exp(dv['L'].double())
        cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(L, 1)], 1)

        self.register_buffer('pq', dq['q'].double(), persistent=False)
        self.register_buffer('pA0', (dq['A0'] / dq['nw']).double(), persistent=False)
        self.register_buffer('pA1', (dq['A1'] / dq['nw']).double(), persistent=False)
        self.register_buffer('tG', dq['dvG'].double(), persistent=False)
        self.register_buffer('tQ', dq['dvQ'].double(), persistent=False)
        self.register_buffer('dG', dd['q'].double(), persistent=False)
        self.register_buffer('dQ', dd['Q'].double(), persistent=False)

        # qtd_v4_sym['A'] is already ordered as [echo, rank 1..10] with exact signs!
        self.register_buffer('v_sl', L, persistent=False)
        self.register_buffer('v_cum', cum[:, :-1].contiguous(), persistent=False)
        self.register_buffer('vA', dv['A'].double(), persistent=False)
        self.register_buffer('c0', torch.as_tensor(dv['c0']).double(), persistent=False)

        self.register_buffer('grid_d', torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0], dtype=torch.float64), persistent=False)
        self.register_buffer('ring_off', torch.tensor(self.OFFSETS, dtype=torch.long), persistent=False)

        # Indices into base [x(112), dx(112), um(176)] per (ik, side) -> 88 dims each
        for ik, (px0, vo0, ub0) in enumerate(((0, 22, 0), (52, 74, 2))):
            for sd in (0, 1):
                px = px0 + 11 * sd
                vo = vo0 + 11 * sd
                ub = ub0 + sd
                idx = (
                    list(range(px, px + 11))
                    + list(range(112 + px, 112 + px + 11))
                    + list(range(vo, vo + 11))
                    + list(range(112 + vo, 112 + vo + 11))
                    + list(range(224 + 44 * ub, 224 + 44 * ub + 44))
                )
                self.register_buffer(f'gidx_{ik}_{sd}', torch.tensor(idx, dtype=torch.long), persistent=False)

        self.register_buffer('tr_raw_0', torch.tensor(list(range(44, 52)) + list(range(156, 164)), dtype=torch.long), persistent=False)
        self.register_buffer('tr_raw_1', torch.tensor(list(range(96, 104)) + list(range(208, 216)), dtype=torch.long), persistent=False)
        self.register_buffer('ex_idx', torch.tensor(list(range(104, 112)) + list(range(216, 224)), dtype=torch.long), persistent=False)

        # Per-side canonical features: 10 (pgap) + 10 (lrel) + 3 (qsh L1-3) + 1 (echo) + 1 (tail) + 10 (df_phys) + 10 (new) + 8 (fcum) = 53
        self.side_dim = 88 + 53  # 141 per side
        # Per-instrument paired features:
        # 25 (spr, asym, limb_rk[10], p_imb[8], ofi_1, ofi_w, micro, l2_vac_imb[2]) + 16 (tr_feat) + 16 (tr_raw) [+ 19 world_diff on i0]
        self.pair_dim_0 = 25 + 16 + len(self.OFFSETS) + 16  # 76
        self.pair_dim_1 = 25 + 16 + 16                      # 57
        # Global cross-instrument & clock features: 16 (a0..a7 x,dx) + 7 (event-reset stale_acc) + 1 (e1 - e0) = 24
        self.global_dim = 16 + self.N_STALE + 1             # 24

    def forward(self, x, reg_r, feat_state=None):
        B, T, _ = x.shape
        dev = x.device
        if feat_state is None:
            prev_x = x[:, 0]
            stale_h0 = torch.zeros(B, self.N_STALE, device=dev, dtype=torch.float32)
            m_prev = torch.zeros(B, 1, device=dev, dtype=torch.float32)
            world_h0 = torch.zeros(B, 2 * self.W_RING, device=dev, dtype=torch.float32)
            is_first = (torch.arange(T, device=dev)[None, :] == 0).expand(B, T)
        else:
            prev_x, stale_h0, m_prev, world_h0 = feat_state
            is_first = torch.zeros(B, T, device=dev, dtype=torch.bool)

        x_clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        prev_clean = torch.where(torch.isfinite(prev_x), prev_x, torch.zeros_like(prev_x))
        xp = torch.cat([prev_clean[:, None, :], x_clean[:, :-1, :]], dim=1)

        dx = ((x_clean - xp) * self.dscale).clamp(-5.0, 5.0)
        self.um.reg_r = reg_r
        um_f = self.um(x_clean, prev_clean)
        base = torch.cat([x_clean, dx, um_f.float()], dim=-1)  # (B, T, 400)

        with torch.autocast('cuda', enabled=False):
            xd = x_clean.double()
            xpd = xp.double()
            pt = self.pq[reg_r][:, None, :].expand(-1, T, -1)
            v_sl = self.v_sl[reg_r][:, None, :].expand(-1, T, -1)
            v_cum = self.v_cum[reg_r][:, None, :].expand(-1, T, -1)
            c0 = self.c0[reg_r][:, None, None]
            dt_tab = self.dG[reg_r][:, None, :].expand(-1, T, -1)
            tt_tab = self.tG[reg_r][:, None, :].expand(-1, T, -1)

            def gk(z, tab):
                pc = torch.special.ndtr(z) * 99.0
                j = pc.floor().clamp(0, 98).long()
                g0 = torch.gather(tab, 2, j)
                return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)

            def gq(z):
                pc = torch.special.ndtr(z) * 99.0
                j = pc.floor().clamp(0, 98).long()
                return torch.gather(v_cum, 2, j) + (pc - j) * torch.gather(v_sl, 2, j)

            books = []
            for ik, lo in enumerate((0, 52)):
                mb = gk(xd[..., lo:lo + 11], pt) @ self.pA0.T
                ma = gk(xd[..., lo + 11:lo + 22], pt) @ self.pA1.T
                mb_p = gk(xpd[..., lo:lo + 11], pt) @ self.pA0.T
                ma_p = gk(xpd[..., lo + 11:lo + 22], pt) @ self.pA1.T

                e_raw = mb[..., 0].round()
                e = torch.where(is_first, torch.zeros_like(e_raw), e_raw)  # (B, T) exact integer half-ticks
                db = (-mb[..., 1:]).round().clamp(1.0, 256.0)
                da = (-ma[..., 1:]).round().clamp(1.0, 256.0)
                db_p = (-mb_p[..., 1:]).round().clamp(1.0, 256.0)
                da_p = (-ma_p[..., 1:]).round().clamp(1.0, 256.0)

                nb_all = (gq(xd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_all = (gq(xd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]
                nb_p = (gq(xpd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_p = (gq(xpd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]

                pcb_now = torch.special.ndtr(xd[..., lo + 22:lo + 33]) * 99.0
                pca_now = torch.special.ndtr(xd[..., lo + 33:lo + 44]) * 99.0
                tail_b = ((pcb_now < 1.0) | (pcb_now > 98.0)).any(-1, keepdim=True).float()
                tail_a = ((pca_now < 1.0) | (pca_now > 98.0)).any(-1, keepdim=True).float()

                eb = (torch.asinh(nb_all[..., :1]) / 2.0).clamp(-6.0, 6.0).float()
                ea = (torch.asinh(na_all[..., :1]) / 2.0).clamp(-6.0, 6.0).float()
                vb = nb_all[..., 1:].clamp_min(0.0)
                va = na_all[..., 1:].clamp_min(0.0)
                vb_prev_r = nb_p[..., 1:].clamp_min(0.0)
                va_prev_r = na_p[..., 1:].clamp_min(0.0)

                # Exact 1-step World-Frame physical-price matching:
                db_sh = db_p + e[..., None]
                da_sh = da_p - e[..., None]
                mb_mat = (db[..., :, None] == db_sh[..., None, :])
                ma_mat = (da[..., :, None] == da_sh[..., None, :])
                vb_m = (mb_mat.double() * vb_prev_r[..., None, :]).sum(-1)
                va_m = (ma_mat.double() * va_prev_r[..., None, :]).sum(-1)
                by_b = (db > db_sh[..., -1:]) | is_first[..., None]
                by_a = (da > da_sh[..., -1:]) | is_first[..., None]
                hb_any = mb_mat.any(-1)
                ha_any = ma_mat.any(-1)
                vb_phys_prev = torch.where(by_b & (~hb_any), vb, vb_m)
                va_phys_prev = torch.where(by_a & (~ha_any), va, va_m)

                df_b = (torch.log2((vb + 1.0) / (vb_phys_prev + 1.0)).clamp(-6.0, 6.0) / 3.0).float()
                df_a = (torch.log2((va + 1.0) / (va_phys_prev + 1.0)).clamp(-6.0, 6.0) / 3.0).float()
                new_b = ((~hb_any) & (~by_b)).float()
                new_a = ((~ha_any) & (~by_a)).float()

                wb = torch.exp(-0.25 * (db - 1.0))
                wa = torch.exp(-0.25 * (da - 1.0))
                dvb = vb - vb_phys_prev
                dva = va - va_phys_prev
                ofi_1 = torch.asinh((dvb[..., 0:1] - dva[..., 0:1]) / (vb[..., 0:1] + va[..., 0:1] + 2.0)).clamp(-5.0, 5.0).float()
                ofi_w = torch.asinh(((wb * dvb).sum(-1, keepdim=True) - (wa * dva).sum(-1, keepdim=True)) / ((wb * vb + wa * va).sum(-1, keepdim=True) + 4.0)).clamp(-5.0, 5.0).float()

                # Instantaneous scale-free book-shape & L1-L3 cascade vacuum ratios (zero sequence barcode!)
                lb = torch.log2(vb + 1.0).float()
                la = torch.log2(va + 1.0).float()
                book_mean = 0.05 * (lb.sum(-1, keepdim=True) + la.sum(-1, keepdim=True))
                lrel_b = ((lb - book_mean) / 3.0).clamp(-4.0, 4.0)
                lrel_a = ((la - book_mean) / 3.0).clamp(-4.0, 4.0)

                avg_lv_vol = 0.05 * (vb.sum(-1, keepdim=True) + va.sum(-1, keepdim=True)) + 1.0
                qsh_b = (vb[..., :3] / avg_lv_vol).clamp(0.0, 6.0).float() / 3.0
                qsh_a = (va[..., :3] / avg_lv_vol).clamp(0.0, 6.0).float() / 3.0
                limb_rk = ((lb - la).clamp(-8.0, 8.0) / 4.0)

                # Level-2/3 vacuum asymmetry behind Level 1 (predicts multi-tick runs -3 vs -1 and +k vs 0!)
                l23_imb = (torch.log2((vb[..., 1:3].sum(-1, keepdim=True) + 1.0) / (va[..., 1:3].sum(-1, keepdim=True) + 1.0)).clamp(-6.0, 6.0) / 3.0).float()
                gap2_imb = (((da[..., 1:2] - da[..., 0:1]) - (db[..., 1:2] - db[..., 0:1])).clamp(-8.0, 8.0) / 4.0).float()
                l2_vac = torch.cat([l23_imb, gap2_imb], dim=-1)  # (B, T, 2)

                # Physical half-tick cumulative depth & scale-free imbalance
                wt_b = (1.0 - (db[..., None] - self.grid_d[None, None, None, :]).clamp(0.0, 1.0))
                wt_a = (1.0 - (da[..., None] - self.grid_d[None, None, None, :]).clamp(0.0, 1.0))
                cb = (vb[..., None] * wt_b).sum(-2)
                ca = (va[..., None] * wt_a).sum(-2)
                p_imb = ((cb - ca) / (cb + ca + 2.0)).float()
                fcum_b = (2.0 * (cb / (vb.sum(-1, keepdim=True) + 1.0)).clamp(0.0, 1.0) - 1.0).float()
                fcum_a = (2.0 * (ca / (va.sum(-1, keepdim=True) + 1.0)).clamp(0.0, 1.0) - 1.0).float()

                spr = (0.5 * (db[..., 0:1] + da[..., 0:1])).clamp(1.0, 16.0).float()
                asym = (0.5 * (da[..., 0:1] - db[..., 0:1])).clamp(-8.0, 8.0).float()
                micro = ((vb[..., 0:1] - va[..., 0:1]) / (vb[..., 0:1] + va[..., 0:1] + 1.0)).float() * torch.log2(spr + 1.0)

                pgap_b = torch.cat([torch.log2(db[..., :1].clamp(1.0, 64.0)) - 1.0, torch.log2((db[..., 1:] - db[..., :-1]).clamp(1.0, 128.0) / 2.0)], dim=-1).float()
                pgap_a = torch.cat([torch.log2(da[..., :1].clamp(1.0, 64.0)) - 1.0, torch.log2((da[..., 1:] - da[..., :-1]).clamp(1.0, 128.0) / 2.0)], dim=-1).float()

                # Bug B fixed: exact decoded trades X1 (buy ask) & X2 (sell bid) + touch depletion + sweep-the-book
                dp_raw = (gk(xd[..., lo + 44:lo + 48], dt_tab) @ self.dQ).clamp(-24.0, 24.0)
                dp_tr = (dp_raw / 4.0).float()
                dv_raw = gk(xd[..., lo + 48:lo + 52], tt_tab) @ self.tQ
                x1_buy = dv_raw[..., 0:1].clamp_min(0.0)
                x2_sell = dv_raw[..., 2:3].clamp_min(0.0)
                dv_tr = (torch.asinh(dv_raw) / 2.0).clamp(-6.0, 6.0).float()
                tr_diff = (torch.asinh(x1_buy - x2_sell) / 2.0).clamp(-6.0, 6.0).float()
                tr_tot = (torch.asinh(x1_buy + x2_sell) / 2.0 - 1.0).clamp(-3.0, 5.0).float()
                tr_hit_b = torch.asinh(x2_sell / (vb[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                tr_hit_a = torch.asinh(x1_buy / (va[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                sweep_b = (F.relu(-dp_raw[..., 2:3] - db[..., 0:1]).clamp(0.0, 16.0) / 4.0).float()
                sweep_a = (F.relu(dp_raw[..., 0:1] - da[..., 0:1]).clamp(0.0, 16.0) / 4.0).float()
                has_tr = ((x1_buy + x2_sell) > 0.5).float()
                e_asinh = torch.asinh(e[..., None]).clamp(-4.0, 4.0).float()
                tr_feat = torch.cat([
                    dp_tr, dv_tr, tr_diff, tr_tot, tr_hit_b, tr_hit_a, sweep_b, sweep_a, has_tr, e_asinh
                ], dim=-1)  # 16 dims

                books.append(dict(
                    e=e.float(), db=db.long(), da=da.long(), lrel_b=lrel_b, lrel_a=lrel_a, qsh_b=qsh_b, qsh_a=qsh_a,
                    eb=eb, ea=ea, tail_b=tail_b, tail_a=tail_a, df_b=df_b, df_a=df_a, new_b=new_b, new_a=new_a,
                    limb_rk=limb_rk, p_imb=p_imb, l2_vac=l2_vac,
                    fcum_b=fcum_b, fcum_a=fcum_a, spr=spr, asym=asym, micro=micro,
                    ofi_1=ofi_1, ofi_w=ofi_w, pgap_b=pgap_b, pgap_a=pgap_a,
                    tr_feat=tr_feat, tr_diff=tr_diff
                ))

            b0, b1 = books[0], books[1]

            # Event-reset stale-quote accumulators (strictly reset to 0 on every i0 quote-change row a6 < -5!)
            ev_q0 = (x_clean[..., 110:111] < -5.0).float()
            a_st = ((1.0 - ev_q0) * 0.99).expand(B, T, 7)
            if self.stale2: a_st = torch.cat([a_st, (1.0 - ev_q0).expand(B, T, 7)], dim=-1)
            b_st = torch.cat([
                1.0 - ev_q0,                 # 0: rows elapsed since last i0 quote change
                b1['e'][..., None],          # 1: cumulative i1 mid move while i0 quote was resting
                b0['ofi_w'],                 # 2: cumulative i0 weighted OFI during current quote lifetime
                b1['ofi_w'],                 # 3: cumulative i1 weighted OFI while i0 quote was resting
                b0['tr_diff'],               # 4: cumulative i0 signed trade flow since last i0 quote change
                b1['tr_diff'],               # 5: cumulative i1 signed trade flow while i0 quote was resting
                b1['e'][..., None].abs(),    # 6: cumulative i1 path volatility while i0 quote was resting
            ], dim=-1)
            if self.stale2: b_st = torch.cat([b_st, b_st], dim=-1)
            st_raw = _fast_linscan(a_st, b_st, stale_h0)  # (B, T, 7 or 14)
            stale_next = st_raw[:, -1]
            def _sf(q):
                return torch.cat([
                    torch.log2(1.0 + q[..., 0:1].clamp_min(0.0)) / 4.0,
                    torch.asinh(q[..., 1:6] / 2.0).clamp(-5.0, 5.0),
                    torch.log2(1.0 + q[..., 6:7].clamp_min(0.0)) / 3.0,
                ], dim=-1)
            stale_feat = _sf(st_raw[..., :7]) if not self.stale2 else torch.cat([_sf(st_raw[..., :7]), _sf(st_raw[..., 7:])], dim=-1)  # (B, T, 7 or 14)

            # Zero-mean Differential Circular World-Frame Price-Tape Memory (W=64 half-ticks) for i0
            m0_seq = (m_prev[:, 0:1].long() + torch.cumsum(b0['e'].long(), dim=1)) & (self.W_RING - 1)
            m_next = m0_seq[:, -1:].float()

            pb_idx = (m0_seq[..., None] - b0['db']) & (self.W_RING - 1)
            pa_idx = (m0_seq[..., None] + b0['da']) & (self.W_RING - 1)
            vis_b = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            vis_a = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            val_b = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            val_a = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            ones10 = torch.ones_like(b0['lrel_b'], dtype=torch.float32)
            vis_b.scatter_add_(2, pb_idx, ones10)
            vis_a.scatter_add_(2, pa_idx, ones10)
            val_b.scatter_add_(2, pb_idx, torch.sigmoid(2.0 * b0['lrel_b']))
            val_a.scatter_add_(2, pa_idx, torch.sigmoid(2.0 * b0['lrel_a']))
            vis_b = vis_b.clamp(0.0, 1.0)
            vis_a = vis_a.clamp(0.0, 1.0)

            wa_decay = torch.cat([0.96 - 0.26 * vis_b, 0.96 - 0.26 * vis_a], dim=-1)  # 0.70 visible, 0.96 hidden
            wb_inp = torch.cat([0.30 * val_b, 0.30 * val_a], dim=-1)
            world_mem = _fast_linscan(wa_decay, wb_inp, world_h0)  # (B, T, 128)
            world_next = world_mem[:, -1]

            gather_idx = (m0_seq[..., None] + self.ring_off[None, None, :]) & (self.W_RING - 1)
            wmem_b = torch.gather(world_mem[..., :self.W_RING], 2, gather_idx)
            wmem_a = torch.gather(world_mem[..., self.W_RING:], 2, gather_idx)
            world_diff = wmem_b - wmem_a  # (B, T, 19): strictly zero-mean support minus resistance!

            # Assemble per-side and paired tensors
            side_feats = []
            for ik, bk in enumerate(books):
                g_b = base[..., getattr(self, f'gidx_{ik}_0')]
                g_a = base[..., getattr(self, f'gidx_{ik}_1')]
                sb = torch.cat([g_b, bk['pgap_b'], bk['lrel_b'], bk['qsh_b'], bk['eb'], bk['tail_b'], bk['df_b'], bk['new_b'], bk['fcum_b']], dim=-1)
                sa = torch.cat([g_a, bk['pgap_a'], bk['lrel_a'], bk['qsh_a'], bk['ea'], bk['tail_a'], bk['df_a'], bk['new_a'], bk['fcum_a']], dim=-1)
                side_feats.append((sb, sa))

            pair_0 = torch.cat([
                torch.log2(b0['spr']) - 1.0, b0['asym'] / 4.0,
                b0['limb_rk'], b0['p_imb'], b0['ofi_1'], b0['ofi_w'], b0['micro'], b0['l2_vac'],
                b0['tr_feat'], world_diff, base[..., self.tr_raw_0]
            ], dim=-1)  # 76 dims
            pair_1 = torch.cat([
                torch.log2(b1['spr']) - 1.0, b1['asym'] / 4.0,
                b1['limb_rk'], b1['p_imb'], b1['ofi_1'], b1['ofi_w'], b1['micro'], b1['l2_vac'],
                b1['tr_feat'], base[..., self.tr_raw_1]
            ], dim=-1)  # 57 dims

            e1_m_e0 = ((b1['e'] - b0['e'])[..., None] / 2.0).clamp(-4.0, 4.0)
            glob_feat = torch.cat([base[..., self.ex_idx], stale_feat, e1_m_e0], dim=-1)  # 24 dims

        new_feat_state = (x_clean[:, -1], stale_next, m_next, world_next)
        return side_feats, (pair_0, pair_1), glob_feat, b0['spr'].squeeze(-1), new_feat_state


class CrossBookSpatialEncoderV2(nn.Module):
    """Untied Bid/Ask projections + Paired Book GLU (no input LayerNorm barcode!) + Cross-Instrument Block."""
    def __init__(self, side_dim, pair_dim_0, pair_dim_1, global_dim, s_hid=48, inst_hid=128, out_dim=192):
        super().__init__()
        self.bid_enc = nn.Linear(side_dim, s_hid)
        self.ask_enc = nn.Linear(side_dim, s_hid)
        self.i0_Sc = nn.Parameter(torch.ones(2, side_dim))
        self.i1_Sc = nn.Parameter(torch.ones(2, side_dim))

        in_0 = 2 * s_hid + pair_dim_0
        in_1 = 2 * s_hid + pair_dim_1
        self.book0 = nn.Sequential(nn.Linear(in_0, 2 * inst_hid), nn.GLU(-1))
        self.book1 = nn.Sequential(nn.Linear(in_1, 2 * inst_hid), nn.GLU(-1))

        cross_in = 2 * inst_hid + global_dim
        self.cross_proj = nn.Linear(cross_in, out_dim)
        self.cross_norm = nn.LayerNorm(out_dim)
        self.cross_glu = nn.Sequential(nn.Linear(out_dim, 2 * out_dim), nn.GLU(-1))

    def forward(self, side_feats, pairs, glob_feat):
        (sb0, sa0), (sb1, sa1) = side_feats
        p0, p1 = pairs
        dt = sb0.dtype
        eb0 = F.gelu(self.bid_enc(sb0 * self.i0_Sc[0].to(dt)))
        ea0 = F.gelu(self.ask_enc(sa0 * self.i0_Sc[1].to(dt)))
        eb1 = F.gelu(self.bid_enc(sb1 * self.i1_Sc[0].to(dt)))
        ea1 = F.gelu(self.ask_enc(sa1 * self.i1_Sc[1].to(dt)))

        u0 = self.book0(torch.cat([eb0, ea0, p0.to(dt)], dim=-1))
        u1 = self.book1(torch.cat([eb1, ea1, p1.to(dt)], dim=-1))
        z = self.cross_proj(torch.cat([u0, u1, glob_feat.to(dt)], dim=-1))
        z = z + self.cross_glu(self.cross_norm(z))
        return z


class RGLRULayer(nn.Module):
    """Griffin-style Real-Gated Signed Linear Recurrence on fused Triton linscan.linrec."""
    def __init__(self, d, H, cmax=768.0):
        super().__init__()
        self.H = H
        self.lin = nn.Linear(d, 4 * H)
        self.out = nn.Linear(H, d)
        with torch.no_grad():
            taus = torch.exp(torch.linspace(math.log(1.5), math.log(cmax), H))
            self.lin.bias[:H].copy_(torch.log(taus - 1.0))
            self.lin.bias[H:2 * H].fill_(0.0)

    def forward(self, u, h0=None):
        B, T, _ = u.shape
        kf, ki, hx, gz = self.lin(u.float()).chunk(4, dim=-1)
        a = torch.sigmoid(kf)
        inp_g = torch.sigmoid(ki)
        cand = torch.tanh(hx)
        b = torch.sqrt((1.0 - a * a).clamp_min(1e-6)) * (inp_g * cand)
        h0_use = torch.zeros(B, self.H, device=u.device, dtype=torch.float32) if h0 is None else h0.float()
        h = _fast_linscan(a, b, h0_use)
        y = (h * F.silu(gz)).to(u.dtype)
        return self.out(y), h[:, -1]


class RGLRUNet(nn.Module):
    """Multi-layer Pre-Norm Conv(K) + RGLRULayer + GLU-MLP backbone with exact chunk state continuity."""
    def __init__(self, inp, d=192, layers=3, spec='rglru-H192-k4'):
        super().__init__()
        opts = {s[0]: int(s[1:]) for s in spec.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
        H = opts.get('H', 192)
        K = opts.get('k', 4)
        cmax = float(opts.get('c', 768))
        self.K = K
        self.d = d
        self.layers = layers
        self.inp = nn.Linear(inp, d)
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cells = nn.ModuleList([RGLRULayer(d, H, cmax=cmax) for _ in range(layers)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        if K > 0:
            w = torch.zeros(layers, d, K)
            w[..., -1] = 1.0
            self.cw = nn.Parameter(w)
            self.cb = nn.Parameter(torch.zeros(layers, d))

    def _conv(self, i, u, cache):
        K = self.K
        full = torch.cat([cache.to(u.dtype), u], dim=1)
        out = self.cb[i].to(u.dtype)
        for j in range(K):
            out = out + full[:, j:j + u.shape[1]] * self.cw[i, :, j].to(u.dtype)
        return out, full[:, -(K - 1):]

    def forward(self, f, state=None):
        B, T, _ = f.shape
        x = self.inp(f)
        new_st = []
        for i in range(self.layers):
            h_prev, c_prev = (None, None) if state is None else state[i]
            u = self.n1[i](x)
            if self.K > 0:
                if c_prev is None:
                    c_prev = torch.zeros(B, self.K - 1, self.d, device=x.device, dtype=u.dtype)
                u, c_next = self._conv(i, u, c_prev)
            else:
                c_next = None
            y, h_next = self.cells[i](u, h_prev)
            x = x + y
            x = x + self.mlps[i](self.n2[i](x))
            new_st.append((h_next, c_next))
        return x, tuple(new_st)


class WorldLOB2Net(nn.Module):
    """WorldLOB v2 with Dual-Grid (15 y-space EDGES + 32 spread-equivariant ZHEAD = 47 bins/target) Readout."""
    NB_Y = 15
    NB_Z = 32
    NB_TOT = 47

    def __init__(self, dscale, hid=192, layers=3, cell='rglru-H192-k4', s_hid=48, inst_hid=128, um_var=3, odrop=0.06, stale2=None):
        super().__init__()
        self.cfg = dict(
            arch='wlob2', hid=hid, layers=layers, cell=cell,
            s_hid=s_hid, inst_hid=inst_hid, um_var=um_var, odrop=odrop
        )
        self.dist = self.NB_TOT
        self.odrop = odrop
        self.wfe = WorldLOB2Frontend(dscale, um_var=um_var, stale2=stale2)
        if self.wfe.stale2: self.cfg['stale2'] = self.wfe.stale2  # recorded only when on: old checkpoints / packers see the old cfg
        self.spatial = CrossBookSpatialEncoderV2(
            self.wfe.side_dim, self.wfe.pair_dim_0, self.wfe.pair_dim_1, self.wfe.global_dim,
            s_hid=s_hid, inst_hid=inst_hid, out_dim=hid
        )
        if cell.startswith('rglru'):
            self.rnn = RGLRUNet(hid, hid, layers, cell)
        else:
            self.rnn = MinGRUNet(hid, hid, layers, cell)

        self.head_norm = nn.LayerNorm(hid)
        self.head = nn.Linear(hid, 2 * self.NB_TOT)

        # Persistent empirical-Bayes y-space readout tables (populated from fit in train_wlob2.py)
        self.register_buffer('m1r', torch.zeros(4, 2, self.NB_Y, dtype=torch.float32))
        self.register_buffer('m0r', torch.ones(4, 2, self.NB_Y, dtype=torch.float32))
        self.register_buffer('w15', torch.tensor([0.55, 0.45, 0.35, 0.40], dtype=torch.float32))
        self.register_buffer('z_units', torch.tensor([0.125, 0.241, 0.469, 0.657], dtype=torch.float32), persistent=False)
        self.register_buffer('z_grid', torch.tensor(Z32_V2_GRID, dtype=torch.float32), persistent=False)

        self.tick_r = None
        self.omask = None  # optional sequence-locked dropout mask buffer (B, 1, hid) for CUDA-graph mode

    def forward(self, x, state=None):
        rnn_h, feat_st = state if state is not None else (None, None)
        tr_z = self.tick_r
        assert tr_z is not None, "WorldLOB2Net requires model.tick_r (B,) regime indices"

        side_feats, pairs, glob_feat, spr_i0, new_feat_st = self.wfe(x, tr_z, feat_st)
        f_sp = self.spatial(side_feats, pairs, glob_feat)
        o, new_rnn_h = self.rnn(f_sp, rnn_h)

        if self.training and self.odrop > 0.0:
            if self.omask is not None:
                o = o * self.omask.to(o.dtype)
            else:
                keep = 1.0 - self.odrop
                o = o * (torch.rand(o.shape[0], 1, o.shape[2], device=o.device) < keep).to(o.dtype) / keep

        lg = self.head(self.head_norm(o)).float().view(x.shape[0], x.shape[1], 2, self.NB_TOT)
        lg_y = lg[..., :self.NB_Y]
        lg_z = lg[..., self.NB_Y:]

        pr_y = lg_y.softmax(-1)
        m1_ = self.m1r[tr_z][:, None]
        m0_ = self.m0r[tr_z][:, None]
        p_y = (pr_y * m1_).sum(-1) / ((pr_y * m0_).sum(-1) + 1e-4)

        pr_z = lg_z.softmax(-1)
        u_ = self.z_units[tr_z][:, None, None, None]
        yk_ = (u_ * (self.z_grid[None, None, None, :] - spr_i0[..., None, None].float())).clamp(-CLIP, CLIP)
        p_z = (pr_z * (yk_.abs() * yk_)).sum(-1) / ((pr_z * yk_.abs()).sum(-1) + 1e-4)

        w15_ = self.w15[tr_z][:, None, None]
        p = w15_ * p_y + (1.0 - w15_) * p_z

        out = torch.cat([p, lg.flatten(2)], dim=-1)
        return out, (new_rnn_h, new_feat_st)
