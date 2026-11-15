"""World-Frame Canonical LOB + Untied Cross-Book Spatial Encoder + State-Gated Sequence Architecture.

All decoding uses the exact generative inverse maps (runs/qpx_v2.pt, runs/qtd_v4.pt, runs/qdp.pt)
and maintains strict row-by-row causality and exact chunk-to-chunk state continuity (CUDA-graph safe).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import NF, CLIP, UnmixQ, MinGRUNet


Z32_GRID = [-20.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0] + [float(k) for k in range(1, 23)] + [28.0]
Z32_EDGES = [-17.0, -13.0, -11.0, -9.0, -7.0, -5.0, -3.0, -1.0] + [k + 0.5 for k in range(0, 22)] + [25.0]


def _fast_linscan(a, b, h0):
    """Causal linear recurrence h_t = a_t * h_{t-1} + b_t; fused Triton kernel on GPU, exact fallback on CPU."""
    if b.is_cuda and common.FASTSCAN[0]:
        import linscan
        return linscan.linrec(a.float().contiguous(), b.float().contiguous(), h0.float().contiguous())
    # Exact log-space / block fallback for CPU verification or non-fast mode
    log_a = torch.log(a.float().clamp_min(1e-12))
    return common._signed_scan(log_a, b.float(), h0.float())


class WorldLOBFrontend(nn.Module):
    """Computes:
      1. Base [x(112), dx(112), unmixq_v4(176)] grouped with UNTIED Bid vs Ask coordinates
      2. Exact canonical rank-ordered book (d_1..10, V_1..10, spread, touch thinness, gaps)
      3. Exact 1-step World-Frame physical-price queue delta dV_phys (artifact-free multi-level OFI)
      4. Persistent Circular World-Frame Price-Tape Memory (W=64 half-ticks around M_t via Triton linscan)
      5. Sequence-adaptive scale-free depth normalization + Multi-horizon i0/i1 cointegrated lead-lag basis
      6. Exact decoded trades (qdp.pt + dvG/dvQ) and trade-to-touch queue impact
    """
    W_RING = 64
    OFFSETS = [-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12]  # 19 half-tick taps around M_t
    TAUS = [4.0, 16.0, 64.0, 256.0, 1024.0]
    N_STREAM = 12  # scalar physics streams scanned across 5 timescales -> 60 dims

    def __init__(self, dscale):
        super().__init__()
        self.register_buffer('dscale', torch.as_tensor(dscale, dtype=torch.float32))
        self.um = UnmixQ(variant=401)  # qtd_v4.pt exact tables (176 dims)

        dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
        dv = torch.load('/workspace/cx/runs/qtd_v4.pt', map_location='cpu', weights_only=False)
        dd = torch.load('/workspace/cx/runs/qdp.pt', map_location='cpu', weights_only=False)

        L = torch.exp(dv['L'].double())
        cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(L, 1)], 1)
        rk = torch.as_tensor(dv['rank']).long()   # (2, 10)
        sg = torch.as_tensor(dv['sign']).double() # (2, 11)
        ridx = torch.cat([torch.zeros(2, 1, dtype=torch.long), rk], 1)  # (2, 11)
        rsgn = torch.gather(sg, 1, ridx)
        rsgn[:, 0] = torch.tensor([1.0, -1.0], dtype=torch.float64)

        self.register_buffer('pq', dq['q'].double(), persistent=False)
        self.register_buffer('pA0', (dq['A0'] / dq['nw']).double(), persistent=False)
        self.register_buffer('pA1', (dq['A1'] / dq['nw']).double(), persistent=False)
        self.register_buffer('tG', dq['dvG'].double(), persistent=False)
        self.register_buffer('tQ', dq['dvQ'].double(), persistent=False)
        self.register_buffer('dG', dd['q'].double(), persistent=False)
        self.register_buffer('dQ', dd['Q'].double(), persistent=False)

        self.register_buffer('v_sl', L, persistent=False)
        self.register_buffer('v_cum', cum[:, :-1].contiguous(), persistent=False)
        self.register_buffer('vA', dv['A'].double(), persistent=False)
        self.register_buffer('c0', torch.as_tensor(dv['c0']).double(), persistent=False)
        self.register_buffer('ridx', ridx, persistent=False)
        self.register_buffer('rsgn', rsgn, persistent=False)

        self.register_buffer('grid_d', torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0], dtype=torch.float64), persistent=False)
        self.register_buffer('ring_off', torch.tensor(self.OFFSETS, dtype=torch.long), persistent=False)

        alphas = torch.tensor([1.0 / t for t in self.TAUS], dtype=torch.float32)  # (5,)
        decays = (1.0 - alphas).repeat_interleave(self.N_STREAM)                  # (60,)
        gains = alphas.repeat_interleave(self.N_STREAM)                           # (60,)
        self.register_buffer('scan_a', decays, persistent=False)
        self.register_buffer('scan_g', gains, persistent=False)
        self.register_buffer('tau_sqrt', torch.tensor([math.sqrt(t) for t in self.TAUS], dtype=torch.float32), persistent=False)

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

        # Per-side canonical features: 10 (loggap+d1) + 10 (lvol) + 10 (lvol_rel) + 2 (thin) + 1 (echo) + 1 (tail_whale) + 10 (df_phys) + 10 (new_in) + 8 (fcum) = 62
        self.side_dim = 88 + 62  # 150 per side
        # Per-instrument paired features: 2 (spread, asym) + 10 (limb_rk) + 8 (p_imb) + 3 (ofi1, ofiw, micro) + 14 (trades+impact) + (38 if i0 world_ring else 0)
        self.pair_dim_0 = 2 + 10 + 8 + 3 + 14 + 2 * len(self.OFFSETS)  # 37 + 38 = 75
        self.pair_dim_1 = 2 + 10 + 8 + 3 + 14                          # 37
        # Cross-instrument + clock features: 16 (a0..a7 x,dx) + 60 (multi-horizon streams) + 15 (i1-i0 lead-lag diffs across 5 taus for e, ofi, tr) = 91
        self.global_dim = 16 + 60 + 15

    def forward(self, x, reg_r, feat_state=None):
        B, T, _ = x.shape
        dev = x.device
        if feat_state is None:
            prev_x = x[:, 0]
            slow_h0 = torch.zeros(B, 5 * self.N_STREAM, device=dev, dtype=torch.float32)
            m_prev = torch.zeros(B, 2, device=dev, dtype=torch.float32)
            world_h0 = torch.zeros(B, 2 * self.W_RING, device=dev, dtype=torch.float32)
            is_first = (torch.arange(T, device=dev)[None, :] == 0).expand(B, T)
        else:
            prev_x, slow_h0, m_prev, world_h0 = feat_state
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

                nb_all = ((gq(xd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik])[..., self.ridx[0]] * self.rsgn[0]
                na_all = ((gq(xd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1])[..., self.ridx[1]] * self.rsgn[1]
                nb_p = ((gq(xpd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik])[..., self.ridx[0]] * self.rsgn[0]
                na_p = ((gq(xpd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1])[..., self.ridx[1]] * self.rsgn[1]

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

                lb = torch.log2(vb + 1.0).float()
                la = torch.log2(va + 1.0).float()
                mean_lvol = 0.05 * (lb.sum(-1, keepdim=True) + la.sum(-1, keepdim=True))  # (B, T, 1)

                thin_b = torch.rsqrt(vb[..., :2] + 1.0).float()
                thin_a = torch.rsqrt(va[..., :2] + 1.0).float()
                limb_rk = ((lb - la).clamp(-8.0, 8.0) / 4.0)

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

                # Exact decoded trades + touch impact
                dp_tr = ((gk(xd[..., lo + 44:lo + 48], dt_tab) @ self.dQ).clamp(-24.0, 24.0) / 4.0).float()
                dv_raw = gk(xd[..., lo + 48:lo + 52], tt_tab) @ self.tQ
                dv_tr = (torch.asinh(dv_raw) / 2.0).clamp(-6.0, 6.0).float()
                tr_diff = (torch.asinh(dv_raw[..., 0:1] - dv_raw[..., 2:3]) / 2.0).clamp(-6.0, 6.0).float()
                tr_hit_b = torch.asinh(dv_raw[..., 0:1] / (vb[..., 0:1] + 1.0)).clamp(-5.0, 5.0).float()
                tr_hit_a = torch.asinh(dv_raw[..., 0:1] / (va[..., 0:1] + 1.0)).clamp(-5.0, 5.0).float()
                has_tr = (x_clean[..., lo + 44:lo + 45] > -5.0).float()
                tr_feat = torch.cat([dp_tr, dv_tr, tr_diff, tr_hit_b, tr_hit_a, has_tr, torch.asinh(e[..., None]).clamp(-4.0, 4.0).float(), (e[..., None].clamp(-12.0, 12.0) / 4.0).float()], dim=-1)  # 14 dims

                books.append(dict(
                    e=e.float(), db=db.long(), da=da.long(), lb=lb, la=la, mean_lvol=mean_lvol,
                    eb=eb, ea=ea, tail_b=tail_b, tail_a=tail_a, df_b=df_b, df_a=df_a, new_b=new_b, new_a=new_a,
                    thin_b=thin_b, thin_a=thin_a, limb_rk=limb_rk, p_imb=p_imb,
                    fcum_b=fcum_b, fcum_a=fcum_a, spr=spr, asym=asym, micro=micro,
                    ofi_1=ofi_1, ofi_w=ofi_w, pgap_b=pgap_b, pgap_a=pgap_a,
                    tr_feat=tr_feat, tr_signed=dv_tr[..., 0:1]
                ))

            # Multi-horizon causal scan over 12 exact microstructure streams x 5 timescales (60 channels)
            b0, b1 = books[0], books[1]
            raw_streams = torch.cat([
                b0['e'][..., None] / 2.0,
                b1['e'][..., None] / 2.0,
                b0['e'][..., None].abs() / 2.0,
                b1['e'][..., None].abs() / 2.0,
                b0['ofi_w'],
                b1['ofi_w'],
                b0['tr_signed'],
                b1['tr_signed'],
                b0['mean_lvol'],
                b1['mean_lvol'],
                b0['limb_rk'][..., 0:1],
                torch.log2(b0['spr']),
            ], dim=-1)  # (B, T, 12)
            if feat_state is None:
                init_12 = torch.zeros(B, self.N_STREAM, device=dev, dtype=torch.float32)
                init_12[:, 8:] = raw_streams[:, 0, 8:]  # init intensive level baselines from row 0 (no warmup ramp!)
                slow_h0_use = init_12.repeat(1, len(self.TAUS))
            else:
                slow_h0_use = slow_h0
            scan_b = raw_streams.repeat(1, 1, len(self.TAUS)) * self.scan_g[None, None, :]
            scan_a = self.scan_a[None, None, :].expand(B, T, -1)
            slow_out = _fast_linscan(scan_a, scan_b, slow_h0_use)  # (B, T, 60)
            slow_next = slow_out[:, -1]

            # Extract tau=256 (index 3) sequence-local volume baseline for period-shift-invariant depth!
            lbase_0 = slow_out[..., 3 * self.N_STREAM + 8 : 3 * self.N_STREAM + 9]
            lbase_1 = slow_out[..., 3 * self.N_STREAM + 9 : 3 * self.N_STREAM + 10]
            b0['lrel_b'] = ((b0['lb'] - lbase_0) / 4.0).clamp(-4.0, 4.0)
            b0['lrel_a'] = ((b0['la'] - lbase_0) / 4.0).clamp(-4.0, 4.0)
            b1['lrel_b'] = ((b1['lb'] - lbase_1) / 4.0).clamp(-4.0, 4.0)
            b1['lrel_a'] = ((b1['la'] - lbase_1) / 4.0).clamp(-4.0, 4.0)

            # Circular World-Frame Price-Tape Memory (W=64 half-ticks) for i0
            m0_seq = (m_prev[:, 0:1].long() + torch.cumsum(b0['e'].long(), dim=1)) & (self.W_RING - 1)  # (B, T)
            m1_seq = (m_prev[:, 1:2].long() + torch.cumsum(b1['e'].long(), dim=1)) & (self.W_RING - 1)
            m_next = torch.stack([m0_seq[:, -1].float(), m1_seq[:, -1].float()], dim=-1)

            pb_idx = (m0_seq[..., None] - b0['db']) & (self.W_RING - 1)  # (B, T, 10)
            pa_idx = (m0_seq[..., None] + b0['da']) & (self.W_RING - 1)  # (B, T, 10)
            vis_b = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            vis_a = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            val_b = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            val_a = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            ones10 = torch.ones_like(b0['lb'], dtype=torch.float32)
            vis_b.scatter_add_(2, pb_idx, ones10)
            vis_a.scatter_add_(2, pa_idx, ones10)
            val_b.scatter_add_(2, pb_idx, (b0['lb'] / 8.0).clamp(0.0, 3.0))
            val_a.scatter_add_(2, pa_idx, (b0['la'] / 8.0).clamp(0.0, 3.0))
            vis_b = vis_b.clamp(0.0, 1.0)
            vis_a = vis_a.clamp(0.0, 1.0)

            wa_decay = torch.cat([0.985 - 0.185 * vis_b, 0.985 - 0.185 * vis_a], dim=-1)  # 0.80 when visible, 0.985 when hidden
            wb_inp = torch.cat([0.20 * val_b, 0.20 * val_a], dim=-1)
            world_mem = _fast_linscan(wa_decay, wb_inp, world_h0)  # (B, T, 128)
            world_next = world_mem[:, -1]

            gather_idx = (m0_seq[..., None] + self.ring_off[None, None, :]) & (self.W_RING - 1)  # (B, T, 19)
            wmem_b = torch.gather(world_mem[..., :self.W_RING], 2, gather_idx)
            wmem_a = torch.gather(world_mem[..., self.W_RING:], 2, gather_idx)
            world_win = torch.cat([wmem_b - wmem_a, wmem_b + wmem_a], dim=-1)  # (B, T, 38): net resting support/resistance + total depth around M_t!

            # Assemble per-side and paired tensors
            side_feats = []
            for ik, bk in enumerate(books):
                g_b = base[..., getattr(self, f'gidx_{ik}_0')]
                g_a = base[..., getattr(self, f'gidx_{ik}_1')]
                sb = torch.cat([g_b, bk['pgap_b'], bk['lb'] / 8.0, bk['lrel_b'], bk['thin_b'], bk['eb'], bk['tail_b'], bk['df_b'], bk['new_b'], bk['fcum_b']], dim=-1)
                sa = torch.cat([g_a, bk['pgap_a'], bk['la'] / 8.0, bk['lrel_a'], bk['thin_a'], bk['ea'], bk['tail_a'], bk['df_a'], bk['new_a'], bk['fcum_a']], dim=-1)
                side_feats.append((sb, sa))

            pair_0 = torch.cat([
                torch.log2(b0['spr']) - 1.0, b0['asym'] / 4.0,
                b0['limb_rk'], b0['p_imb'], b0['ofi_1'], b0['ofi_w'], b0['micro'],
                b0['tr_feat'], world_win, base[..., self.tr_raw_0]
            ], dim=-1)
            pair_1 = torch.cat([
                torch.log2(b1['spr']) - 1.0, b1['asym'] / 4.0,
                b1['limb_rk'], b1['p_imb'], b1['ofi_1'], b1['ofi_w'], b1['micro'],
                b1['tr_feat'], base[..., self.tr_raw_1]
            ], dim=-1)

            # Scale diffusive EMA streams by sqrt(tau) so Var(sqrt(tau) * EMA_tau(e)) is O(1) across all taus!
            sv = slow_out.view(B, T, len(self.TAUS), self.N_STREAM)
            tau_sqrt = self.tau_sqrt[None, None, :, None]
            slow_scaled = torch.cat([
                (sv[..., :2] * tau_sqrt).clamp(-6.0, 6.0),
                sv[..., 2:4],
                (sv[..., 4:8] * (0.5 * tau_sqrt)).clamp(-6.0, 6.0),
                sv[..., 8:],
            ], dim=-1).reshape(B, T, -1)
            lead_lag_scaled = torch.cat([
                ((sv[..., 1] - sv[..., 0]) * tau_sqrt.squeeze(-1)).clamp(-6.0, 6.0),
                ((sv[..., 5] - sv[..., 4]) * (0.5 * tau_sqrt.squeeze(-1))).clamp(-6.0, 6.0),
                ((sv[..., 7] - sv[..., 6]) * (0.5 * tau_sqrt.squeeze(-1))).clamp(-6.0, 6.0),
            ], dim=-1)

            glob_feat = torch.cat([base[..., self.ex_idx], slow_scaled, lead_lag_scaled], dim=-1)  # (B, T, 91)

        new_feat_state = (x_clean[:, -1], slow_next, m_next, world_next)
        return side_feats, (pair_0, pair_1), glob_feat, b0['spr'].squeeze(-1), new_feat_state


class CrossBookSpatialEncoder(nn.Module):
    """Untied Bid/Ask projections + Paired Book GLU per instrument + Cross-Instrument & Clock Interaction Block."""
    def __init__(self, side_dim, pair_dim_0, pair_dim_1, global_dim, s_hid=64, inst_hid=144, out_dim=192):
        super().__init__()
        # Untied Bid vs Ask encoders (fixes pA0 != pA1 and A_bid != A_ask!)
        self.bid_enc = nn.Linear(side_dim, s_hid)
        self.ask_enc = nn.Linear(side_dim, s_hid)
        self.i0_Sc = nn.Parameter(torch.ones(2, side_dim))
        self.i1_Sc = nn.Parameter(torch.ones(2, side_dim))

        in_0 = 2 * s_hid + pair_dim_0 + 16
        in_1 = 2 * s_hid + pair_dim_1 + 16
        self.book0 = nn.Sequential(nn.LayerNorm(in_0), nn.Linear(in_0, 2 * inst_hid), nn.GLU(-1))
        self.book1 = nn.Sequential(nn.LayerNorm(in_1), nn.Linear(in_1, 2 * inst_hid), nn.GLU(-1))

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
    """Griffin-style Real-Gated Signed Linear Recurrence on fused Triton linscan.linrec:
    Decouples forget gate a_t = sigmoid(kf) from input gate i_t = sigmoid(ki), uses variance-preserving
    sqrt(1 - a_t^2) scaling so signed zero-mean order-flow shocks keep O(1) variance up to tau=1024+,
    and applies a SiLU output selectivity gate.
    """
    def __init__(self, d, H, cmax=1024.0):
        super().__init__()
        self.H = H
        self.lin = nn.Linear(d, 4 * H)
        self.out = nn.Linear(H, d)
        with torch.no_grad():
            # Chrono bias init on kf: tau log-uniform in [1.5, cmax] -> sigmoid(kf) = 1 - 1/tau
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
    def __init__(self, inp, d=192, layers=3, spec='rglru-H256-k4'):
        super().__init__()
        opts = {s[0]: int(s[1:]) for s in spec.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
        H = opts.get('H', 256)
        K = opts.get('k', 4)
        cmax = float(opts.get('c', 1024))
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


class WorldLOBNet(nn.Module):
    """Complete WorldLOB Spatial-Temporal Model with ZHEAD-32 Spread-Equivariant Readout + Spatial Highway Skip."""
    def __init__(self, dscale, hid=192, layers=2, cell='mingru-H192-k4', nb=32, hskip=1, drop=0.0):
        super().__init__()
        self.cfg = dict(arch='wlob', hid=hid, layers=layers, cell=cell, nb=nb, hskip=hskip, drop=drop)
        self.dist = nb
        self.tick = 8
        self.hskip = hskip
        self.wfe = WorldLOBFrontend(dscale)
        self.spatial = CrossBookSpatialEncoder(
            self.wfe.side_dim, self.wfe.pair_dim_0, self.wfe.pair_dim_1, self.wfe.global_dim,
            s_hid=64, inst_hid=144, out_dim=hid
        )
        if cell.startswith('rglru'):
            self.rnn = RGLRUNet(hid, hid, layers, cell)
        else:
            self.rnn = MinGRUNet(hid, hid, layers, cell)
            if '-g1' in cell:
                with torch.no_grad():
                    for mod in self.rnn.modules():
                        if isinstance(mod, nn.GRU):
                            Hh = mod.hidden_size
                            mod.bias_ih_l0[Hh:2 * Hh] = torch.log(torch.empty(Hh).uniform_(1.0, 512.0))
                            mod.bias_hh_l0[Hh:2 * Hh] = 0.0

        head_in = hid + (hid if hskip else 0)
        self.head_norm = nn.LayerNorm(head_in)
        self.head = nn.Linear(head_in, 2 * nb)

        self.register_buffer('z_units', torch.tensor([0.125, 0.241, 0.469, 0.657], dtype=torch.float32), persistent=False)
        self.register_buffer('z_grid', torch.tensor(Z32_GRID, dtype=torch.float32), persistent=False)
        self.tick_r = None

    def forward(self, x, state=None):
        rnn_h, feat_st = state if state is not None else (None, None)
        tr_z = self.tick_r
        assert tr_z is not None, "WorldLOBNet requires model.tick_r (B,) regime indices"

        side_feats, pairs, glob_feat, spr_i0, new_feat_st = self.wfe(x, tr_z, feat_st)
        f_sp = self.spatial(side_feats, pairs, glob_feat)
        o, new_rnn_h = self.rnn(f_sp, rnn_h)

        h_out = torch.cat([o, f_sp.to(o.dtype)], dim=-1) if self.hskip else o
        lg = self.head(self.head_norm(h_out)).float().view(x.shape[0], x.shape[1], 2, self.dist)
        pr = lg.softmax(-1)

        u_ = self.z_units[tr_z][:, None, None, None]
        yk_ = (u_ * (self.z_grid[None, None, None, :] - spr_i0[..., None, None].float())).clamp(-CLIP, CLIP)
        p = (pr * (yk_.abs() * yk_)).sum(-1) / ((pr * yk_.abs()).sum(-1) + 1e-4)

        out = torch.cat([p, lg.flatten(2)], dim=-1)
        return out, (new_rnn_h, new_feat_st)
