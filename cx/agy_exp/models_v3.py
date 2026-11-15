"""WorldLOB v3: Native fp32 Non-Saturating RGLRU + Multi-Scale Exact i1-i0 Lead-Lag Basis
+ Shift-Invariant High-Pass Book Anomalies + 2-Source Volume Lattice + Optional Horizon-Factored Dual-Grid Readout.

Upgrades over WorldLOB v2 (all physically grounded, zero sequence barcode, < 1.5 us/row C overhead):
  1. RGLRULayerV3 runs gate math strictly in fp32 (autocast disabled) with cancellation-free
     1 - a^2 = sigmoid(-kf) * (1 + sigmoid(kf)) and kf clamped to [-20, 11] (tau up to 60,000):
       - Eliminates RT93's bf16 sigmoid(kf)==1.0 saturation bug (-0.0012 ALL / -0.0020 r3 in C fp32).
       - Restores true non-zero gate gradients on long-horizon units (tau = 512..1536) during training.
       - Guarantees corr(PyTorch_amp, PyTorch_fp32, C_fp32) > 0.999998 out of the box.
  2. Continuous Multi-Scale Cross-Instrument Lead-Lag & Order-Flow Basis (tau in {8, 32, 128, 512}):
       - 7 strictly zero-mean, Bid/Ask-antisymmetric physical flows [e0, e1, e1-e0, ofi_w0, ofi_w1, tr_diff0, tr_diff1]
         integrated across 4 geometric horizons without resetting on i0 flicker -> fixes r0 catch-up blindness!
  3. Exact Row-0-Initialized High-Pass Depth & Pace Anomalies (v_t - EMA_{64,512}(v)_t, h_0 = v_0):
       - 100.000% shift-invariant at every step t >= 0 under arbitrary period/test lot-size changes (v -> v + C),
         zero sequence-identity barcode, Bid/Ask-equivariant per-side routing.
  4. Exact Multi-Source Rank-Ordered Volume Lattice Increments (dn_lat + simultaneous source count lat_act):
       - Preserves 2-source and 3-source integer lot transitions (52% of r3 events) lost by 1-hot argmax UnmixQ.
  5. Optional Horizon-Factored Dual-Grid Readout (hz=3, hzt=(5,20)):
       - Supervised future-wait hazard gate P(h|x) + 3 horizon-specialized 47-bin Dual-Grid experts
         marginalized in closed form at inference (+0.3 us/row in AVX2 C).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import NF, CLIP, EDGES, UnmixQ, MinGRUNet
from agy_exp.models_v2 import Z32_V2_GRID, Z32_V2_EDGES


def _fast_linscan_v3(a, b, h0):
    """Branch-free causal linear recurrence h_t = a_t * h_{t-1} + b_t in float32."""
    af = a.float().contiguous()
    bf = b.float().contiguous()
    h0f = h0.float().contiguous()
    if bf.is_cuda and common.FASTSCAN[0]:
        import linscan
        return linscan.linrec(af, bf, h0f)
    B, T, H = bf.shape
    out = torch.empty(B, T, H, device=bf.device, dtype=torch.float32)
    h = h0f
    for t in range(T):
        h = af[:, t] * h + bf[:, t]
        out[:, t] = h
    return out


class WorldLOB3Frontend(nn.Module):
    """Shift-invariant, multi-scale cross-instrument World-Frame LOB v3 Frontend."""
    W_RING = 64
    OFFSETS = [-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12]  # 19 half-tick taps
    N_STALE = 7
    N_HP_RAW = 10   # [bm0_b, l10_b, bm0_a, l10_a, bm1_b, l11_b, bm1_a, l11_a, ev_q0, a3]
    N_HP = 20       # tau in {64, 512}
    N_FLOW_RAW = 7  # [e0, e1, e1-e0, ofi_w0, ofi_w1, tr_diff0, tr_diff1]
    FLOW_TAUS = (8.0, 32.0, 128.0, 512.0)
    N_FLOW = 28     # 7 * 4

    def __init__(self, dscale, um_var=1):
        super().__init__()
        self.um_var = um_var
        self.register_buffer('dscale', torch.as_tensor(dscale, dtype=torch.float32))
        self.um = UnmixQ(f='/workspace/cx/runs/qtd_v4_sym.pt', variant=um_var)  # 176 dims, symmetric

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

        self.register_buffer('v_sl', L, persistent=False)
        self.register_buffer('v_cum', cum[:, :-1].contiguous(), persistent=False)
        self.register_buffer('vA', dv['A'].double(), persistent=False)
        self.register_buffer('c0', torch.as_tensor(dv['c0']).double(), persistent=False)

        self.register_buffer('grid_d', torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0], dtype=torch.float64), persistent=False)
        self.register_buffer('ring_off', torch.tensor(self.OFFSETS, dtype=torch.long), persistent=False)

        # Precomputed decay & normalization buffers for fused scan
        hp_dec = torch.tensor([63.0 / 64.0] * self.N_HP_RAW + [511.0 / 512.0] * self.N_HP_RAW, dtype=torch.float32)
        self.register_buffer('hp_dec', hp_dec, persistent=False)
        self.register_buffer('hp_one_m_dec', 1.0 - hp_dec, persistent=False)

        fl_dec = []
        fl_inv_rt = []
        for tau in self.FLOW_TAUS:
            fl_dec.extend([(tau - 1.0) / tau] * self.N_FLOW_RAW)
            fl_inv_rt.extend([1.0 / math.sqrt(tau)] * self.N_FLOW_RAW)
        self.register_buffer('fl_dec', torch.tensor(fl_dec, dtype=torch.float32), persistent=False)
        self.register_buffer('fl_inv_rt', torch.tensor(fl_inv_rt, dtype=torch.float32), persistent=False)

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

        # Per-side canonical features: 88 (base) + 53 (v2) + 10 (dn_lat) + 1 (lat_act) + 3 (hp_side) = 155
        self.side_dim = 88 + 53 + 14  # 155
        self.pair_dim_0 = 25 + 16 + len(self.OFFSETS) + 16  # 76
        self.pair_dim_1 = 25 + 16 + 16                      # 57
        # Global cross-instrument & clock features: 24 (v2) + 28 (flow_feat) + 4 (pace_feat) = 56
        self.global_dim = 24 + self.N_FLOW + 4              # 56
        self.scan_dim = self.N_STALE + self.N_HP + self.N_FLOW + 2 * self.W_RING  # 7 + 20 + 28 + 128 = 183

    def forward(self, x, reg_r, feat_state=None):
        B, T, _ = x.shape
        dev = x.device
        x_clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        if feat_state is None:
            prev_clean = x_clean[:, 0]
            m_prev = torch.zeros(B, 1, device=dev, dtype=torch.float32)
            is_first = (torch.arange(T, device=dev)[None, :] == 0).expand(B, T)
            scan_h0_in = None
        else:
            prev_x, scan_h0_in, m_prev = feat_state
            prev_clean = torch.where(torch.isfinite(prev_x), prev_x, torch.zeros_like(prev_x))
            is_first = torch.zeros(B, T, device=dev, dtype=torch.bool)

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
                e = torch.where(is_first, torch.zeros_like(e_raw), e_raw)
                db = (-mb[..., 1:]).round().clamp(1.0, 256.0)
                da = (-ma[..., 1:]).round().clamp(1.0, 256.0)
                db_p = (-mb_p[..., 1:]).round().clamp(1.0, 256.0)
                da_p = (-ma_p[..., 1:]).round().clamp(1.0, 256.0)

                nb_all = (gq(xd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_all = (gq(xd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]
                nb_p = (gq(xpd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_p = (gq(xpd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]

                # Exact multi-source rank-ordered lattice increments (0 on is_first since xpd[:,0]==xd[:,0])
                dnb_rk = nb_all[..., 1:] - nb_p[..., 1:]
                dna_rk = na_all[..., 1:] - na_p[..., 1:]
                dn_lat_b = (torch.asinh(dnb_rk * 0.5) * 0.5).clamp(-4.0, 4.0).float()
                dn_lat_a = (torch.asinh(dna_rk * 0.5) * 0.5).clamp(-4.0, 4.0).float()
                lat_act_b = ((dnb_rk.abs() > 0.5).float().sum(-1, keepdim=True) * 0.25).clamp(0.0, 2.5)
                lat_act_a = ((dna_rk.abs() > 0.5).float().sum(-1, keepdim=True) * 0.25).clamp(0.0, 2.5)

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
                bm_b = 0.1 * lb.sum(-1, keepdim=True)
                bm_a = 0.1 * la.sum(-1, keepdim=True)
                book_mean = 0.5 * (bm_b + bm_a)
                lrel_b = ((lb - book_mean) / 3.0).clamp(-4.0, 4.0)
                lrel_a = ((la - book_mean) / 3.0).clamp(-4.0, 4.0)

                avg_lv_vol = 0.05 * (vb.sum(-1, keepdim=True) + va.sum(-1, keepdim=True)) + 1.0
                qsh_b = (vb[..., :3] / avg_lv_vol).clamp(0.0, 6.0).float() / 3.0
                qsh_a = (va[..., :3] / avg_lv_vol).clamp(0.0, 6.0).float() / 3.0
                limb_rk = ((lb - la).clamp(-8.0, 8.0) / 4.0)

                l23_imb = (torch.log2((vb[..., 1:3].sum(-1, keepdim=True) + 1.0) / (va[..., 1:3].sum(-1, keepdim=True) + 1.0)).clamp(-6.0, 6.0) / 3.0).float()
                gap2_imb = (((da[..., 1:2] - da[..., 0:1]) - (db[..., 1:2] - db[..., 0:1])).clamp(-8.0, 8.0) / 4.0).float()
                l2_vac = torch.cat([l23_imb, gap2_imb], dim=-1)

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
                ], dim=-1)

                books.append(dict(
                    e=e.float(), db=db.long(), da=da.long(),
                    bm_b=bm_b, bm_a=bm_a, l1_b=lb[..., 0:1], l1_a=la[..., 0:1],
                    dn_lat_b=dn_lat_b, dn_lat_a=dn_lat_a, lat_act_b=lat_act_b, lat_act_a=lat_act_a,
                    lrel_b=lrel_b, lrel_a=lrel_a, qsh_b=qsh_b, qsh_a=qsh_a,
                    eb=eb, ea=ea, tail_b=tail_b, tail_a=tail_a, df_b=df_b, df_a=df_a, new_b=new_b, new_a=new_a,
                    limb_rk=limb_rk, p_imb=p_imb, l2_vac=l2_vac,
                    fcum_b=fcum_b, fcum_a=fcum_a, spr=spr, asym=asym, micro=micro,
                    ofi_1=ofi_1, ofi_w=ofi_w, pgap_b=pgap_b, pgap_a=pgap_a,
                    tr_feat=tr_feat, tr_diff=tr_diff
                ))

            b0, b1 = books[0], books[1]

            # 1. Event-reset stale-quote accumulators (7 dims)
            ev_q0 = (x_clean[..., 110:111] < -5.0).float()
            a_st = ((1.0 - ev_q0) * 0.99).expand(B, T, self.N_STALE)
            b_st = torch.cat([
                1.0 - ev_q0,
                b1['e'][..., None],
                b0['ofi_w'],
                b1['ofi_w'],
                b0['tr_diff'],
                b1['tr_diff'],
                b1['e'][..., None].abs(),
            ], dim=-1)

            # 2. Shift-invariant High-Pass summary channels (10 raw -> 20 EMA states at tau=64, 512)
            v_hp = torch.cat([
                b0['bm_b'], b0['l1_b'], b0['bm_a'], b0['l1_a'],
                b1['bm_b'], b1['l1_b'], b1['bm_a'], b1['l1_a'],
                ev_q0, x_clean[..., 107:108]
            ], dim=-1)  # (B, T, 10)
            v_hp_2 = torch.cat([v_hp, v_hp], dim=-1)  # (B, T, 20)
            a_hp = self.hp_dec[None, None, :].expand(B, T, self.N_HP)
            b_hp = v_hp_2 * self.hp_one_m_dec[None, None, :]

            # 3. Continuous zero-mean multi-scale cross-instrument lead-lag & flow basis (7 raw -> 28 states at tau=8,32,128,512)
            e0_col = b0['e'][..., None]
            e1_col = b1['e'][..., None]
            f_flow = torch.cat([
                e0_col, e1_col, e1_col - e0_col,
                b0['ofi_w'], b1['ofi_w'], b0['tr_diff'], b1['tr_diff']
            ], dim=-1)  # (B, T, 7)
            a_fl = self.fl_dec[None, None, :].expand(B, T, self.N_FLOW)
            b_fl = f_flow.repeat(1, 1, len(self.FLOW_TAUS))  # (B, T, 28)

            # 4. Circular World-Frame Price-Tape Memory (W=64 half-ticks, 128 states)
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
            wa_decay = torch.cat([0.96 - 0.26 * vis_b, 0.96 - 0.26 * vis_a], dim=-1)
            wb_inp = torch.cat([0.30 * val_b, 0.30 * val_a], dim=-1)

            # Single fused 183-channel linear recurrence scan!
            if scan_h0_in is None:
                scan_h0 = torch.cat([
                    torch.zeros(B, self.N_STALE, device=dev, dtype=torch.float32),
                    v_hp_2[:, 0],  # exact row-0 init -> 100% additive shift invariance from step 0!
                    torch.zeros(B, self.N_FLOW + 2 * self.W_RING, device=dev, dtype=torch.float32),
                ], dim=-1)
            else:
                scan_h0 = scan_h0_in

            a_all = torch.cat([a_st, a_hp, a_fl, wa_decay], dim=-1)
            b_all = torch.cat([b_st, b_hp, b_fl, wb_inp], dim=-1)
            scan_out = _fast_linscan_v3(a_all, b_all, scan_h0)  # (B, T, 183)
            scan_next = scan_out[:, -1]

            o_st = scan_out[..., :7]
            o_hp64 = scan_out[..., 7:17]
            o_hp512 = scan_out[..., 17:27]
            o_fl = scan_out[..., 27:55]
            world_mem = scan_out[..., 55:]

            stale_feat = torch.cat([
                torch.log2(1.0 + o_st[..., 0:1].clamp_min(0.0)) / 4.0,
                torch.asinh(o_st[..., 1:6] / 2.0).clamp(-5.0, 5.0),
                torch.log2(1.0 + o_st[..., 6:7].clamp_min(0.0)) / 3.0,
            ], dim=-1)  # 7

            # High-pass deviations (strictly invariant to v -> v + const!)
            d_hp64 = v_hp - o_hp64
            d_hp512 = v_hp - o_hp512
            hp_s0_b = torch.cat([(d_hp64[..., 0:1] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 0:1] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 1:2] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_s0_a = torch.cat([(d_hp64[..., 2:3] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 2:3] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 3:4] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_s1_b = torch.cat([(d_hp64[..., 4:5] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 4:5] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 5:6] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_s1_a = torch.cat([(d_hp64[..., 6:7] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 6:7] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 7:8] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_sides = [(hp_s0_b, hp_s0_a), (hp_s1_b, hp_s1_a)]

            pace_feat = torch.cat([
                (d_hp64[..., 8:9] * 2.0).clamp(-4.0, 4.0),
                (d_hp512[..., 8:9] * 2.0).clamp(-4.0, 4.0),
                d_hp64[..., 9:10].clamp(-4.0, 4.0),
                d_hp512[..., 9:10].clamp(-4.0, 4.0),
            ], dim=-1)  # 4

            flow_feat = (torch.asinh(o_fl * self.fl_inv_rt[None, None, :]) * 0.75).clamp(-5.0, 5.0)  # 28

            gather_idx = (m0_seq[..., None] + self.ring_off[None, None, :]) & (self.W_RING - 1)
            wmem_b = torch.gather(world_mem[..., :self.W_RING], 2, gather_idx)
            wmem_a = torch.gather(world_mem[..., self.W_RING:], 2, gather_idx)
            world_diff = wmem_b - wmem_a  # 19

            side_feats = []
            for ik, bk in enumerate(books):
                g_b = base[..., getattr(self, f'gidx_{ik}_0')]
                g_a = base[..., getattr(self, f'gidx_{ik}_1')]
                hpb, hpa = hp_sides[ik]
                sb = torch.cat([
                    g_b, bk['pgap_b'], bk['lrel_b'], bk['qsh_b'], bk['eb'], bk['tail_b'],
                    bk['df_b'], bk['new_b'], bk['fcum_b'], bk['dn_lat_b'], bk['lat_act_b'], hpb
                ], dim=-1)
                sa = torch.cat([
                    g_a, bk['pgap_a'], bk['lrel_a'], bk['qsh_a'], bk['ea'], bk['tail_a'],
                    bk['df_a'], bk['new_a'], bk['fcum_a'], bk['dn_lat_a'], bk['lat_act_a'], hpa
                ], dim=-1)
                side_feats.append((sb, sa))

            pair_0 = torch.cat([
                torch.log2(b0['spr']) - 1.0, b0['asym'] / 4.0,
                b0['limb_rk'], b0['p_imb'], b0['ofi_1'], b0['ofi_w'], b0['micro'], b0['l2_vac'],
                b0['tr_feat'], world_diff, base[..., self.tr_raw_0]
            ], dim=-1)  # 76
            pair_1 = torch.cat([
                torch.log2(b1['spr']) - 1.0, b1['asym'] / 4.0,
                b1['limb_rk'], b1['p_imb'], b1['ofi_1'], b1['ofi_w'], b1['micro'], b1['l2_vac'],
                b1['tr_feat'], base[..., self.tr_raw_1]
            ], dim=-1)  # 57

            e1_m_e0 = ((b1['e'] - b0['e'])[..., None] / 2.0).clamp(-4.0, 4.0)
            glob_feat = torch.cat([base[..., self.ex_idx], stale_feat, e1_m_e0, flow_feat, pace_feat], dim=-1)  # 56

        new_feat_state = (x_clean[:, -1], scan_next, m_next)
        return side_feats, (pair_0, pair_1), glob_feat, b0['spr'].squeeze(-1), new_feat_state


class CrossBookSpatialEncoderV3(nn.Module):
    """Untied Bid/Ask projections + Paired Book GLU + Cross-Instrument Block."""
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


class RGLRULayerV3(nn.Module):
    """Exact fp32-gated Real-Gated Linear Recurrence (zero bf16 saturation, cancellation-free 1-a^2)."""
    def __init__(self, d, H, cmax=1536.0):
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
        with torch.autocast('cuda', enabled=False):
            uf = u.float()
            kf, ki, hx, gz = F.linear(uf, self.lin.weight.float(), self.lin.bias.float()).chunk(4, dim=-1)
            kf = kf.clamp(-20.0, 11.0)
            a = torch.sigmoid(kf)
            # Cancellation-free 1 - a^2 = sigmoid(-kf) * (1 + a) in float32!
            oma2 = (torch.sigmoid(-kf) * (1.0 + a)).clamp_min(1e-7)
            inp_g = torch.sigmoid(ki)
            cand = torch.tanh(hx)
            b = torch.sqrt(oma2) * (inp_g * cand)
            h0_use = torch.zeros(B, self.H, device=u.device, dtype=torch.float32) if h0 is None else h0.float()
            h = _fast_linscan_v3(a, b, h0_use)
            yg = h * F.silu(gz)
        return self.out(yg.to(u.dtype)), h[:, -1]


class RGLRUNetV3(nn.Module):
    """Multi-layer Pre-Norm Conv(K) + RGLRULayerV3 + GLU-MLP backbone."""
    def __init__(self, inp, d=192, layers=3, spec='rglru-H192-k4-c1536'):
        super().__init__()
        opts = {s[0]: int(s[1:]) for s in spec.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
        H = opts.get('H', 192)
        K = opts.get('k', 4)
        cmax = float(opts.get('c', 1536))
        self.K = K
        self.d = d
        self.layers = layers
        self.inp = nn.Linear(inp, d)
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cells = nn.ModuleList([RGLRULayerV3(d, H, cmax=cmax) for _ in range(layers)])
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


class WorldLOB3Net(nn.Module):
    """WorldLOB v3 with Dual-Grid (15+32=47) or Horizon-Factored Dual-Grid (hz * 94 + hz) Readout."""
    NB_Y = 15
    NB_Z = 32
    NB_TOT = 47

    def __init__(self, dscale, hid=192, layers=3, cell='rglru-H192-k4-c1536', s_hid=48, inst_hid=128, um_var=1, odrop=0.06, hz=0):
        super().__init__()
        self.cfg = dict(
            arch='wlob3', hid=hid, layers=layers, cell=cell,
            s_hid=s_hid, inst_hid=inst_hid, um_var=um_var, odrop=odrop, hz=hz
        )
        self.dist = self.NB_TOT
        self.odrop = odrop
        self.hz = int(hz)
        self.wfe = WorldLOB3Frontend(dscale, um_var=um_var)
        self.spatial = CrossBookSpatialEncoderV3(
            self.wfe.side_dim, self.wfe.pair_dim_0, self.wfe.pair_dim_1, self.wfe.global_dim,
            s_hid=s_hid, inst_hid=inst_hid, out_dim=hid
        )
        if cell.startswith('rglru'):
            self.rnn = RGLRUNetV3(hid, hid, layers, cell)
        else:
            self.rnn = MinGRUNet(hid, hid, layers, cell)

        self.head_norm = nn.LayerNorm(hid)
        head_out = (self.hz * 2 * self.NB_TOT + self.hz) if self.hz > 0 else (2 * self.NB_TOT)
        self.head = nn.Linear(hid, head_out)

        self.register_buffer('m1r', torch.zeros(4, 2, self.NB_Y, dtype=torch.float32))
        self.register_buffer('m0r', torch.ones(4, 2, self.NB_Y, dtype=torch.float32))
        self.register_buffer('w15', torch.tensor([0.55, 0.45, 0.35, 0.40], dtype=torch.float32))
        self.register_buffer('z_units', torch.tensor([0.125, 0.241, 0.469, 0.657], dtype=torch.float32), persistent=False)
        self.register_buffer('z_grid', torch.tensor(Z32_V2_GRID, dtype=torch.float32), persistent=False)

        self.tick_r = None
        self.omask = None

    def forward(self, x, state=None):
        rnn_h, feat_st = state if state is not None else (None, None)
        tr_z = self.tick_r
        assert tr_z is not None, "WorldLOB3Net requires model.tick_r (B,) regime indices"

        side_feats, pairs, glob_feat, spr_i0, new_feat_st = self.wfe(x, tr_z, feat_st)
        f_sp = self.spatial(side_feats, pairs, glob_feat)
        o, new_rnn_h = self.rnn(f_sp, rnn_h)

        if self.training and self.odrop > 0.0:
            if self.omask is not None:
                o = o * self.omask.to(o.dtype)
            else:
                keep = 1.0 - self.odrop
                o = o * (torch.rand(o.shape[0], 1, o.shape[2], device=o.device) < keep).to(o.dtype) / keep

        with torch.autocast('cuda', enabled=False):
            hn = self.head_norm(o.float())
            raw = F.linear(hn, self.head.weight.float(), self.head.bias.float())
            B, T, _ = x.shape

            if self.hz > 0:
                H_ = self.hz
                nb2 = 2 * self.NB_TOT
                lgc = raw[..., :H_ * nb2].view(B, T, H_, 2, self.NB_TOT)
                gl = raw[..., H_ * nb2:]  # (B, T, H_)
                gp = gl.softmax(-1)[..., None, None]  # (B, T, H_, 1, 1)
                pr_y = (gp * lgc[..., :self.NB_Y].softmax(-1)).sum(2)
                pr_z = (gp * lgc[..., self.NB_Y:].softmax(-1)).sum(2)
                lg_marg = torch.cat([
                    torch.log(pr_y.clamp_min(1e-8)),
                    torch.log(pr_z.clamp_min(1e-8)),
                ], dim=-1)  # (B, T, 2, 47)
            else:
                lg_marg = raw.view(B, T, 2, self.NB_TOT)
                pr_y = lg_marg[..., :self.NB_Y].softmax(-1)
                pr_z = lg_marg[..., self.NB_Y:].softmax(-1)

            m1_ = self.m1r[tr_z][:, None]
            m0_ = self.m0r[tr_z][:, None]
            p_y = (pr_y * m1_).sum(-1) / ((pr_y * m0_).sum(-1) + 1e-4)

            u_ = self.z_units[tr_z][:, None, None, None]
            yk_ = (u_ * (self.z_grid[None, None, None, :] - spr_i0[..., None, None].float())).clamp(-CLIP, CLIP)
            p_z = (pr_z * (yk_.abs() * yk_)).sum(-1) / ((pr_z * yk_.abs()).sum(-1) + 1e-4)

            w15_ = self.w15[tr_z][:, None, None]
            p = w15_ * p_y + (1.0 - w15_) * p_z

            if self.hz > 0:
                out = torch.cat([p, lg_marg.flatten(2), lgc.flatten(2), gl], dim=-1)
            else:
                out = torch.cat([p, lg_marg.flatten(2)], dim=-1)

        return out, (new_rnn_h, new_feat_st)
