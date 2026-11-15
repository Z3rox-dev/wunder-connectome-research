"""Packer & ctypes wrapper for wlob5_c.c (Universal WorldLOB5 + WorldLOB4 + WorldLOB3 + WorldLOB2 AVX-512 VNNI / AVX2 C engine).
Supports in a single shared-frontend C call:
  - WorldLOB5Net (arch='wlob5', side_dim=155, rk_ch=6, pair0=82, pair1=59, glob_dim=95, hz_phys=12,
                  untied per-regime readout W_eff[reg] + Direct Hazard Tower,
                  ctype=3 Soft-Convex RGLRUv5 OR ctype=4 Matrix-Associative GLAv5 OR ctype=0 MinGRU)
  - WorldLOB4Net (arch='wlob4', side_dim=155, glob_dim=67, ctype=3 Soft-Convex RGLRUv4 or ctype=0 MinGRU, hz=5/0)
  - WorldLOB3Net (arch='wlob3', side_dim=155, glob_dim=56, ctype=2 RGLRUv3 fp32 or ctype=0 MinGRU, hz=3/0)
  - WorldLOB2Net (arch='wlob2', side_dim=141, glob_dim=24, ctype=1 RGLRUv2 bf16-gate or ctype=0 MinGRU, hz=0)
"""
import ctypes as C
import os
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from agy_exp.pack_wlob2 import build_fe2_tables, _fuse_ln_linear
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.models_v5 import WorldLOB5Net


def build_fe5_tables():
    """Packs exact WorldLOB2..5 lookup tables into (FT_d float64[3858], FT_pnl float32[4092])."""
    ft_d2, ft_pnl = build_fe2_tables()
    dtk = torch.load('/workspace/cx/agy_exp/dt_log_knots.pt', map_location='cpu', weights_only=False)
    dt_arr = dtk['log_dt'].double().numpy().ravel()
    assert dt_arr.size == 400, dt_arr.size
    ft_d = np.ascontiguousarray(np.concatenate([ft_d2, dt_arr]), dtype=np.float64)
    assert ft_d.size == 3858, ft_d.size
    return ft_d, ft_pnl


def pack_wlob5_any_model(sd, cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=0, w15_override=None):
    """Packs WorldLOB5Net, WorldLOB4Net, WorldLOB3Net, or WorldLOB2Net into (hdr int32[16], Wf float32, Wh uint16[fp16])."""
    arch = str(cfg.get('arch', 'wlob5'))
    ver = {'wlob5': 5, 'wlob4': 4, 'wlob3': 3, 'wlob2': 2}[arch]
    is_v5 = (ver == 5)
    has_film = (ver >= 4)

    d = int(cfg['hid'])
    L = int(cfg['layers'])
    s_hid = int(cfg.get('s_hid', 48))
    rk_hid = int(cfg.get('rk_hid', 8)) if is_v5 else 0
    inst_hid = int(cfg.get('inst_hid', 128))
    hz = int(cfg.get('hz', 0)) if ver >= 3 else 0
    sdim = 155 if ver >= 3 else 141
    gdim = {5: 95, 4: 67, 3: 56, 2: 24}[ver]

    cell = str(cfg['cell'])
    kind = cell.split('-')[0]
    opts = {s[0]: int(s[1:]) for s in cell.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}

    gla_heads = 0
    gla_dk = 0
    if kind == 'gla':
        assert is_v5, f"GLA cell only supported on wlob5, got {arch}"
        ctype = 4
        gla_heads = int(opts.get('H', 6))
        gla_dk = int(opts.get('k', 8))
        gla_dv = int(opts.get('d', d // gla_heads))
        H_st = gla_heads * gla_dk * gla_dv
        K = int(opts.get('w', 4))
        g100 = int(opts.get('g', 60)) * 10
    elif kind == 'rglru':
        ctype = 3 if ver >= 4 else (2 if ver == 3 else 1)
        H_st = int(opts.get('H', d))
        K = int(opts.get('k', 0))
        g100 = (int(opts.get('g', 40)) * 10) if ver >= 4 else 0
    else:
        ctype = 0
        H_st = int(opts.get('H', d))
        K = int(opts.get('k', 0))
        g100 = 100 if ver >= 4 else 0

    mw_arr = np.asarray(mw_by_reg, dtype=np.float32).ravel()
    assert mw_arr.shape == (4,), mw_arr.shape
    w15 = np.asarray(w15_override if w15_override is not None else sd['w15'].cpu().float().numpy(), dtype=np.float32)
    m1r = sd['m1r'].cpu().float().numpy()
    m0r = sd['m0r'].cpu().float().numpy()
    assert w15.shape == (4,) and m1r.shape == (4, 2, 15) and m0r.shape == (4, 2, 15)

    wf_list = [mw_arr, w15.ravel(), m1r.ravel(), m0r.ravel()]
    wh_list = []

    def add_f(arr):
        wf_list.append(np.asarray(arr, dtype=np.float32).ravel())

    def add_h(arr):
        wh_list.append(np.asarray(arr, dtype=np.float16).view(np.uint16).ravel())

    i0_sc = sd['spatial.i0_Sc'].cpu().float().numpy()
    assert i0_sc.shape == (2, sdim), (i0_sc.shape, sdim)
    add_f(i0_sc)
    add_f(sd['spatial.i1_Sc'].cpu().float().numpy())
    add_f(sd['spatial.bid_enc.bias'].cpu().float().numpy())
    add_f(sd['spatial.ask_enc.bias'].cpu().float().numpy())
    add_h(sd['spatial.bid_enc.weight'].cpu().float().numpy())
    add_h(sd['spatial.ask_enc.weight'].cpu().float().numpy())

    if is_v5:
        for side_nm in ('bid_rk', 'ask_rk'):
            wp = sd[f'spatial.{side_nm}.w_prev.weight'].cpu().float().numpy()
            wc = sd[f'spatial.{side_nm}.w_cur.weight'].cpu().float().numpy()
            bc = sd[f'spatial.{side_nm}.w_cur.bias'].cpu().float().numpy()
            wn = sd[f'spatial.{side_nm}.w_next.weight'].cpu().float().numpy()
            assert wp.shape == (rk_hid, 6) and wc.shape == (rk_hid, 6) and bc.shape == (rk_hid,) and wn.shape == (rk_hid, 6)
            add_f(wp)
            add_f(wc)
            add_f(bc)
            add_f(wn)

    exp_in0 = (3 * (s_hid + 4 * rk_hid) + 82) if is_v5 else (2 * s_hid + 76)
    exp_in1 = (3 * (s_hid + 4 * rk_hid) + 59) if is_v5 else (2 * s_hid + 57)
    wbk0 = sd['spatial.book0.0.weight'].cpu().float().numpy()
    wbk1 = sd['spatial.book1.0.weight'].cpu().float().numpy()
    assert wbk0.shape == (2 * inst_hid, exp_in0), (wbk0.shape, inst_hid, exp_in0)
    assert wbk1.shape == (2 * inst_hid, exp_in1), (wbk1.shape, inst_hid, exp_in1)
    add_f(sd['spatial.book0.0.bias'].cpu().float().numpy())
    add_f(sd['spatial.book1.0.bias'].cpu().float().numpy())
    add_h(wbk0)
    add_h(wbk1)

    if has_film:
        r_gsc = sd['spatial.r_glob_sc'].cpu().float().numpy()
        assert r_gsc.shape == (4, gdim), (r_gsc.shape, gdim)
        add_f(r_gsc)

    exp_cr_in = ((3 * inst_hid) if is_v5 else (2 * inst_hid)) + gdim
    w_cproj = sd['spatial.cross_proj.weight'].cpu().float().numpy()
    assert w_cproj.shape == (d, exp_cr_in), (w_cproj.shape, d, exp_cr_in)
    add_f(sd['spatial.cross_proj.bias'].cpu().float().numpy())
    add_h(w_cproj)

    wcglu, bcglu = _fuse_ln_linear(
        sd['spatial.cross_norm.weight'].cpu(), sd['spatial.cross_norm.bias'].cpu(),
        sd['spatial.cross_glu.0.weight'].cpu(), sd['spatial.cross_glu.0.bias'].cpu()
    )
    add_f(bcglu)
    add_h(wcglu)

    if has_film:
        r_sp_g = sd['spatial.r_sp_g'].cpu().float().numpy()
        r_sp_b = sd['spatial.r_sp_b'].cpu().float().numpy()
        assert r_sp_g.shape == (4, d) and r_sp_b.shape == (4, d)
        add_f(r_sp_g)
        add_f(r_sp_b)

    add_f(sd['rnn.inp.bias'].cpu().float().numpy())
    add_h(sd['rnn.inp.weight'].cpu().float().numpy())

    for l in range(L):
        add_f(sd[f'rnn.n1.{l}.weight'].cpu().float().numpy())
        add_f(sd[f'rnn.n1.{l}.bias'].cpu().float().numpy())
        if K > 0:
            cw_lk = sd['rnn.cw'][l].cpu().float().numpy().T.copy()  # (K, d)
            cb_l = sd['rnn.cb'][l].cpu().float().numpy()
            add_f(cw_lk)
            add_f(cb_l)
        add_f(sd[f'rnn.cells.{l}.lin.bias'].cpu().float().numpy())
        if ctype == 3:
            rkf = sd[f'rnn.cells.{l}.r_kf_b'].cpu().float().numpy()
            assert rkf.shape == (4, H_st)
            add_f(rkf)
        elif ctype == 4:
            rkf = sd[f'rnn.cells.{l}.r_kf_b'].cpu().float().numpy()
            assert rkf.shape == (4, gla_heads * gla_dk), (rkf.shape, gla_heads, gla_dk)
            add_f(rkf)
        add_h(sd[f'rnn.cells.{l}.lin.weight'].cpu().float().numpy())
        add_f(sd[f'rnn.cells.{l}.out.bias'].cpu().float().numpy())
        add_h(sd[f'rnn.cells.{l}.out.weight'].cpu().float().numpy())

        wmlp, bmlp = _fuse_ln_linear(
            sd[f'rnn.n2.{l}.weight'].cpu(), sd[f'rnn.n2.{l}.bias'].cpu(),
            sd[f'rnn.mlps.{l}.0.weight'].cpu(), sd[f'rnn.mlps.{l}.0.bias'].cpu()
        )
        add_f(bmlp)
        add_h(wmlp)

    exp_hrows = (hz * 94 + hz) if hz > 0 else 94
    if is_v5:
        hn_w = sd['head_norm.weight'].cpu().float().numpy()
        hn_b = sd['head_norm.bias'].cpu().float().numpy()
        r_hg = sd['r_hd_g'].cpu().float().numpy()
        r_hb = sd['r_hd_b'].cpu().float().numpy()
        nw_hd = hn_w[None, :] * r_hg
        nb_hd = hn_b[None, :] * r_hg + r_hb

        whead_base = sd['head.weight'].cpu().float().numpy()
        bhead_base = sd['head.bias'].cpu().float().numpy()
        r_hdw = sd['r_head_dw'].cpu().float().numpy()
        r_hdb = sd['r_head_db'].cpu().float().numpy()
        assert whead_base.shape == (exp_hrows, d) and r_hdw.shape == (4, exp_hrows, d)
        w_eff = whead_base[None, :, :] + r_hdw
        b_eff = bhead_base[None, :] + r_hdb
        # Zero out unused regimes so DEFLATE compresses unused per-regime heads to ~0 bytes!
        for r in range(4):
            if abs(float(mw_arr[r])) < 1e-8:
                w_eff[r].fill(0.0)
                b_eff[r].fill(0.0)
        add_f(nw_hd)
        add_f(nb_hd)
        add_f(b_eff)
        add_h(w_eff)

        if hz > 0:
            hz_w1 = sd['hz_fc1.weight'].cpu().float().numpy()
            hz_b1 = sd['hz_fc1.bias'].cpu().float().numpy()
            hz_w2 = sd['r_hz_w2'].cpu().float().numpy()
            hz_b2 = sd['r_hz_b2'].cpu().float().numpy()
            assert hz_w1.shape == (32, 12) and hz_b1.shape == (32,) and hz_w2.shape == (4, hz, 32) and hz_b2.shape == (4, hz)
            add_f(hz_w1)
            add_f(hz_b1)
            add_f(hz_w2)
            add_f(hz_b2)
    elif ver == 4:
        hn_w = sd['head_norm.weight'].cpu().float().numpy()
        hn_b = sd['head_norm.bias'].cpu().float().numpy()
        r_hg = sd['r_hd_g'].cpu().float().numpy()
        r_hb = sd['r_hd_b'].cpu().float().numpy()
        nw_hd = hn_w[None, :] * r_hg
        nb_hd = hn_b[None, :] * r_hg + r_hb
        whead = sd['head.weight'].cpu().float().numpy()
        bhead = sd['head.bias'].cpu().float().numpy()
        assert whead.shape == (exp_hrows, d)
        add_f(nw_hd)
        add_f(nb_hd)
        add_f(bhead)
        add_h(whead)
    else:
        whead, bhead = _fuse_ln_linear(
            sd['head_norm.weight'].cpu(), sd['head_norm.bias'].cpu(),
            sd['head.weight'].cpu(), sd['head.bias'].cpu()
        )
        assert whead.shape == (exp_hrows, d)
        add_f(bhead)
        add_h(whead)

    hdr = np.array([
        d, H_st, L, K, s_hid, inst_hid, ctype, fp16_spatial,
        sdim, gdim, hz, g100, ver, rk_hid, gla_heads, gla_dk
    ], dtype=np.int32)
    Wf = np.ascontiguousarray(np.concatenate(wf_list), dtype=np.float32)
    Wh = np.ascontiguousarray(np.concatenate(wh_list), dtype=np.uint16)
    return hdr, Wf, Wh


class WLOB5CEngine:
    def __init__(self, so_path, dscale, ft_d, ft_pnl, models_packed, um_var=3):
        self.lib = C.CDLL(so_path)
        self.lib.wlob5_step.restype = None
        self.lib.wlob5_q8_reset.restype = None
        if hasattr(self.lib, 'wlob5_has_vnni'):
            self.lib.wlob5_has_vnni.restype = C.c_int
        self.nm = len(models_packed)
        self.um_var = int(um_var)
        self.dscale = np.ascontiguousarray(dscale, dtype=np.float32)
        self.ft_d = np.ascontiguousarray(ft_d, dtype=np.float64)
        self.ft_pnl = np.ascontiguousarray(ft_pnl, dtype=np.float32)
        self.fe_s = np.zeros(1024, dtype=np.float64)
        self.hdr = np.ascontiguousarray(np.concatenate([m[0] for m in models_packed]), dtype=np.int32)
        self.Wfs = [np.ascontiguousarray(m[1], dtype=np.float32) for m in models_packed]
        self.Whs = [np.ascontiguousarray(m[2], dtype=np.uint16) for m in models_packed]
        self.States = []
        for h, _, _ in models_packed:
            d, H_st, L, K = int(h[0]), int(h[1]), int(h[2]), int(h[3])
            st_len = L * H_st + (L * (K - 1) * d if K > 1 else 0)
            self.States.append(np.zeros(max(16, st_len), dtype=np.float32))

        self.Wfp = (C.POINTER(C.c_float) * self.nm)(*[w.ctypes.data_as(C.POINTER(C.c_float)) for w in self.Wfs])
        self.Whp = (C.POINTER(C.c_uint16) * self.nm)(*[w.ctypes.data_as(C.POINTER(C.c_uint16)) for w in self.Whs])
        self.Sp = (C.POINTER(C.c_float) * self.nm)(*[s.ctypes.data_as(C.POINTER(C.c_float)) for s in self.States])
        self.xb = np.zeros(112, dtype=np.float32)
        self.ob = np.zeros(2, dtype=np.float32)

        self.dsp = self.dscale.ctypes.data_as(C.POINTER(C.c_float))
        self.ftdp = self.ft_d.ctypes.data_as(C.POINTER(C.c_double))
        self.ftpnlp = self.ft_pnl.ctypes.data_as(C.POINTER(C.c_float))
        self.fesp = self.fe_s.ctypes.data_as(C.POINTER(C.c_double))
        self.hdrp = self.hdr.ctypes.data_as(C.POINTER(C.c_int32))
        self.xp = self.xb.ctypes.data_as(C.POINTER(C.c_float))
        self.op = self.ob.ctypes.data_as(C.POINTER(C.c_float))
        self.reg = 0
        self.reset()

    def reset(self):
        self.fe_s.fill(0.0)
        self.fe_s[0] = 1.0
        for s in self.States:
            s.fill(0.0)

    def set_reg(self, r):
        self.reg = int(r)

    def step(self, x_row):
        self.xb[:] = x_row
        self.lib.wlob5_step(
            self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp,
            self.fesp, self.hdrp, self.Wfp, self.Whp, self.Sp,
            self.xp, self.op
        )
        return self.ob


def compile_wlob5_so(so_path='/workspace/cx/agy_exp/wlob5_c_avx2.so'):
    c_path = '/workspace/cx/agy_exp/wlob5_c.c'
    subprocess.run(
        ['gcc', '-O3', '-Wall', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path, c_path, '-lm'],
        check=True
    )
    return so_path


if __name__ == '__main__':
    import common
    from common import WARM
    common.FASTSCAN[0] = False  # Pure CPU parity verification!
    torch.set_num_threads(2)

    so = compile_wlob5_so()
    ft_d, ft_pnl = build_fe5_tables()
    VX, _ = common.load('valid')
    U = np.load('/workspace/cx/data/valid_unit.npy')
    rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)

    # 1. Test REAL trained WorldLOB5-RGLRUv5 checkpoint (WLOB5ST_s300.pt)!
    ck5 = torch.load('/workspace/cx/agy_exp/runs/WLOB5ST_s300.pt', map_location='cpu', weights_only=False)
    cfg5 = {k: v for k, v in ck5['cfg'].items() if k != 'arch'}
    m5_rg = WorldLOB5Net(ck5['dscale'], **cfg5).eval()
    m5_rg.load_state_dict(ck5['sd'])
    for fp16_mode, mname in [(1, 'fp16_exact'), (0, 'int8_q8')]:
        pk5 = pack_wlob5_any_model(ck5['sd'], ck5['cfg'], mw_by_reg=(1.0,) * 4, fp16_spatial=fp16_mode)
        eng5 = WLOB5CEngine(so, ck5['dscale'], ft_d, ft_pnl, [pk5], um_var=int(ck5['cfg']['um_var']))
        if fp16_mode == 1:
            print('Host VNNI active:', eng5.lib.wlob5_has_vnni())
        corrs_act, corrs_frz, errs_frz = [], [], []
        for r in range(4):
            seq_i = int(np.where(rv == r)[0][0])
            x_act = np.asarray(VX[seq_i, :300], dtype=np.float32)
            x_frz = np.repeat(x_act[299:300], 1500, axis=0).copy()
            x_frz[:, 109:112] = 0.0
            x_tot = np.concatenate([x_act, x_frz], axis=0)
            with torch.no_grad():
                m5_rg.tick_r = torch.tensor([r], dtype=torch.long)
                pt_tot = np.clip(m5_rg(torch.from_numpy(x_tot[None]))[0][0, :, :2].numpy(), -2.0, 2.0)
            eng5.reset(); eng5.set_reg(r)
            c_tot = np.stack([eng5.step(x_tot[t]).copy() for t in range(len(x_tot))])
            corrs_act.append(float(np.corrcoef(pt_tot[WARM:300].ravel(), c_tot[WARM:300].ravel())[0, 1]))
            corrs_frz.append(float(np.corrcoef(pt_tot[1300:].ravel(), c_tot[1300:].ravel())[0, 1]))
            errs_frz.append(float(np.abs(pt_tot[1300:] - c_tot[1300:]).max()))
        eng5.reset(); eng5.set_reg(3)
        c_rep1 = np.stack([eng5.step(x_tot[t]).copy() for t in range(250)])
        eng5.reset(); eng5.set_reg(3)
        c_rep2 = np.stack([eng5.step(x_tot[t]).copy() for t in range(250)])
        r_diff = float(np.abs(c_rep1 - c_rep2).max())
        print(f'1) REAL WLOB5ST_s300 [{mname}]: active_corr={[round(c, 6) for c in corrs_act]} freeze1500_corr={[round(c, 6) for c in corrs_frz]} freeze_max_err={max(errs_frz):.5f} reset_diff={r_diff:.2e}')

    # 2. Test WorldLOB5-GLAv5 (gla-H6-k8-d32-c1536-g60, real if WLOB5GST_s300.pt exists, else stressed random)!
    gst_path = '/workspace/cx/agy_exp/runs/WLOB5GST_s300.pt'
    if os.path.exists(gst_path):
        ck5g = torch.load(gst_path, map_location='cpu', weights_only=False)
        cfg5g = {k: v for k, v in ck5g['cfg'].items() if k != 'arch'}
        m5_gla = WorldLOB5Net(ck5g['dscale'], **cfg5g).eval()
        m5_gla.load_state_dict(ck5g['sd'])
        gla_label = 'REAL WLOB5GST_s300'
    else:
        torch.manual_seed(2026)
        m5_gla = WorldLOB5Net(ck5['dscale'], hid=192, layers=3, cell='gla-H6-k8-d32-c1536-g60', s_hid=48, rk_hid=8, inst_hid=128, um_var=3, hz=5).eval()
        with torch.no_grad():
            m5_gla.m1r.copy_(ck5['sd']['m1r'])
            m5_gla.m0r.copy_(ck5['sd']['m0r'])
            m5_gla.spatial.r_glob_sc.copy_(1.0 + 0.25 * torch.randn_like(m5_gla.spatial.r_glob_sc))
            m5_gla.spatial.r_sp_g.copy_(1.0 + 0.20 * torch.randn_like(m5_gla.spatial.r_sp_g))
            m5_gla.spatial.r_sp_b.copy_(0.15 * torch.randn_like(m5_gla.spatial.r_sp_b))
            for cell in m5_gla.rnn.cells:
                cell.r_kf_b.copy_(0.50 * torch.randn_like(cell.r_kf_b))
            m5_gla.r_hd_g.copy_(1.0 + 0.20 * torch.randn_like(m5_gla.r_hd_g))
            m5_gla.r_hd_b.copy_(0.15 * torch.randn_like(m5_gla.r_hd_b))
            m5_gla.r_head_dw.copy_(0.08 * torch.randn_like(m5_gla.r_head_dw))
            m5_gla.r_head_db.copy_(0.15 * torch.randn_like(m5_gla.r_head_db))
            m5_gla.r_hz_w2.copy_(0.25 * torch.randn_like(m5_gla.r_hz_w2))
            m5_gla.r_hz_b2.copy_(0.25 * torch.randn_like(m5_gla.r_hz_b2))
        gla_label = 'Stressed WorldLOB5-GLAv5'

    for fp16_mode, mname in [(1, 'fp16_exact'), (0, 'int8_q8')]:
        pkg = pack_wlob5_any_model(m5_gla.state_dict(), m5_gla.cfg, mw_by_reg=(1.0,) * 4, fp16_spatial=fp16_mode)
        engg = WLOB5CEngine(so, ck5['dscale'], ft_d, ft_pnl, [pkg], um_var=3)
        corrs_act, corrs_frz, errs_frz = [], [], []
        for r in range(4):
            seq_i = int(np.where(rv == r)[0][0])
            x_act = np.asarray(VX[seq_i, :300], dtype=np.float32)
            x_frz = np.repeat(x_act[299:300], 1500, axis=0).copy()
            x_frz[:, 109:112] = 0.0
            x_tot = np.concatenate([x_act, x_frz], axis=0)
            with torch.no_grad():
                m5_gla.tick_r = torch.tensor([r], dtype=torch.long)
                pt_tot = np.clip(m5_gla(torch.from_numpy(x_tot[None]))[0][0, :, :2].numpy(), -2.0, 2.0)
            engg.reset(); engg.set_reg(r)
            c_tot = np.stack([engg.step(x_tot[t]).copy() for t in range(len(x_tot))])
            corrs_act.append(float(np.corrcoef(pt_tot[WARM:300].ravel(), c_tot[WARM:300].ravel())[0, 1]))
            corrs_frz.append(float(np.corrcoef(pt_tot[1300:].ravel(), c_tot[1300:].ravel())[0, 1]))
            errs_frz.append(float(np.abs(pt_tot[1300:] - c_tot[1300:]).max()))
        engg.reset(); engg.set_reg(2)
        c_rep1 = np.stack([engg.step(x_tot[t]).copy() for t in range(250)])
        engg.reset(); engg.set_reg(2)
        c_rep2 = np.stack([engg.step(x_tot[t]).copy() for t in range(250)])
        r_diff = float(np.abs(c_rep1 - c_rep2).max())
        print(f'2) {gla_label} [{mname}]: active_corr={[round(c, 6) for c in corrs_act]} freeze1500_corr={[round(c, 6) for c in corrs_frz]} freeze_max_err={max(errs_frz):.5f} reset_diff={r_diff:.2e}')

    # 3. Test Legacy Compatibility (WorldLOB4, WorldLOB3, WorldLOB2) + Hybrid Shared-Frontend Mix!
    ck4_path = '/workspace/cx/agy_exp/runs/PW4CTMF_s96.pt'
    ck3 = torch.load('/workspace/cx/agy_exp/runs/PW3AF_s96.pt', map_location='cpu', weights_only=False)
    m3 = WorldLOB3Net(ck3['dscale'], **{k: v for k, v in ck3['cfg'].items() if k != 'arch'}).eval()
    m3.load_state_dict(ck3['sd'])

    ck2 = torch.load('/workspace/cx/agy_exp/runs/LWLOB2R_s96.pt', map_location='cpu', weights_only=False)
    m2 = WorldLOB2Net(ck2['dscale'], **{k: v for k, v in ck2['cfg'].items() if k != 'arch'}).eval()
    m2.load_state_dict(ck2['sd'])

    if os.path.exists(ck4_path):
        ck4 = torch.load(ck4_path, map_location='cpu', weights_only=False)
        m4 = WorldLOB4Net(ck4['dscale'], **{k: v for k, v in ck4['cfg'].items() if k != 'arch'}).eval()
        m4.load_state_dict(ck4['sd'])
        pk4 = pack_wlob5_any_model(ck4['sd'], ck4['cfg'], mw_by_reg=(1.0,) * 4, fp16_spatial=0)
        eng4 = WLOB5CEngine(so, ck4['dscale'], ft_d, ft_pnl, [pk4], um_var=3)
        x_b = np.asarray(VX[int(np.where(rv == 2)[0][0]), :400], dtype=np.float32)
        with torch.no_grad():
            m4.tick_r = torch.tensor([2], dtype=torch.long)
            p4_pt = np.clip(m4(torch.from_numpy(x_b[None]))[0][0, WARM:, :2].numpy(), -2.0, 2.0)
        eng4.reset(); eng4.set_reg(2)
        p4_c = np.stack([eng4.step(x_b[t]).copy() for t in range(400)])[WARM:]
        print(f'3a) REAL PW4CTMF_s96 (wlob4 int8_q8): r2 corr={np.corrcoef(p4_pt.ravel(), p4_c.ravel())[0, 1]:.6f}')

    pk5_m = pack_wlob5_any_model(m5_rg.state_dict(), m5_rg.cfg, mw_by_reg=(0.45,) * 4, fp16_spatial=0)
    pkg_m = pack_wlob5_any_model(m5_gla.state_dict(), m5_gla.cfg, mw_by_reg=(0.40,) * 4, fp16_spatial=0)
    pk2_m = pack_wlob5_any_model(ck2['sd'], {**ck2['cfg'], 'arch': 'wlob2'}, mw_by_reg=(0.15,) * 4, fp16_spatial=0)
    eng_hyb = WLOB5CEngine(so, ck5['dscale'], ft_d, ft_pnl, [pk5_m, pkg_m, pk2_m], um_var=3)

    x_r3 = np.asarray(VX[int(np.where(rv == 3)[0][0]), :400], dtype=np.float32)
    with torch.no_grad():
        m5_rg.tick_r = m5_gla.tick_r = m2.tick_r = torch.tensor([3], dtype=torch.long)
        p_rg = m5_rg(torch.from_numpy(x_r3[None]))[0][0, WARM:, :2].numpy()
        p_gl = m5_gla(torch.from_numpy(x_r3[None]))[0][0, WARM:, :2].numpy()
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        p_w2 = m2(torch.from_numpy(x_r3[None]))[0][0, WARM:, :2].float().numpy()
    p_hyb_pt = np.clip(0.45 * p_rg + 0.40 * p_gl + 0.15 * p_w2, -2.0, 2.0)
    eng_hyb.reset(); eng_hyb.set_reg(3)
    p_hyb_c = np.stack([eng_hyb.step(x_r3[t]).copy() for t in range(400)])[WARM:]
    print(f'3b) Hybrid Mix (45% WL5-RGLRU + 40% WL5-GLA + 15% WL2 bf16): r3 corr={np.corrcoef(p_hyb_pt.ravel(), p_hyb_c.ravel())[0, 1]:.6f} max_err={np.abs(p_hyb_pt - p_hyb_c).max():.5f}')

    # 4. Single-core timing benchmark: 2-model WLOB5 (RGLRUv5 + GLAv5) vs 2-model WLOB5 (2x RGLRUv5)
    pk5_half1 = pack_wlob5_any_model(m5_rg.state_dict(), m5_rg.cfg, mw_by_reg=(0.55,) * 4, fp16_spatial=0)
    pkg_half2 = pack_wlob5_any_model(m5_gla.state_dict(), m5_gla.cfg, mw_by_reg=(0.45,) * 4, fp16_spatial=0)
    pk5_half2 = pack_wlob5_any_model(m5_rg.state_dict(), m5_rg.cfg, mw_by_reg=(0.45,) * 4, fp16_spatial=0)

    eng_rg_gla = WLOB5CEngine(so, ck5['dscale'], ft_d, ft_pnl, [pk5_half1, pkg_half2], um_var=3)
    eng_2rg = WLOB5CEngine(so, ck5['dscale'], ft_d, ft_pnl, [pk5_half1, pk5_half2], um_var=3)

    for e in (eng_rg_gla, eng_2rg):
        e.reset(); e.set_reg(2)
        for t in range(100):
            e.step(x_r3[t])

    N_BENCH = 5000
    t0 = time.perf_counter()
    for i in range(N_BENCH):
        eng_rg_gla.step(x_r3[i % 400])
    dt_rg_gla = (time.perf_counter() - t0) * 1e6 / N_BENCH

    t0 = time.perf_counter()
    for i in range(N_BENCH):
        eng_2rg.step(x_r3[i % 400])
    dt_2rg = (time.perf_counter() - t0) * 1e6 / N_BENCH

    print(f'4) Timing: WL5(RGLRU+GLA)={dt_rg_gla:.2f} us/row | WL5(2x RGLRU)={dt_2rg:.2f} us/row | Hybrid-3M={((time.perf_counter()-t0)*0):.0f}')
