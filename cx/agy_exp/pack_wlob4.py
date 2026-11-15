"""Packer & ctypes wrapper for wlob4_c.c (Universal WorldLOB4 + WorldLOB3 + WorldLOB2 AVX-512 VNNI / AVX2 C engine).
Supports in a single shared-frontend C call:
  - WorldLOB4Net (arch='wlob4', side_dim=155, glob_dim=67, ctype=3 Soft-Convex RGLRUv4 + r_kf_b or ctype=0 MinGRU, RegimeFiLM, hz=5/0)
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


def pack_wlob4_any_model(sd, cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=0, w15_override=None):
    """Packs WorldLOB4Net, WorldLOB3Net, or WorldLOB2Net into (hdr int32[12], Wf float32, Wh uint16[fp16])."""
    arch = str(cfg.get('arch', 'wlob4'))
    is_v4 = (arch == 'wlob4')
    d = int(cfg['hid'])
    L = int(cfg['layers'])
    s_hid = int(cfg.get('s_hid', 48))
    inst_hid = int(cfg.get('inst_hid', 128))
    hz = int(cfg.get('hz', 0)) if arch in ('wlob4', 'wlob3') else 0
    sdim = 155 if arch in ('wlob4', 'wlob3') else 141
    gdim = 67 if arch == 'wlob4' else (56 if arch == 'wlob3' else 24)

    cell = str(cfg['cell'])
    opts = {s[0]: int(s[1:]) for s in cell.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
    H = int(opts.get('H', d))
    K = int(opts.get('k', 0))

    if cell.startswith('rglru'):
        ctype = 3 if arch == 'wlob4' else (2 if arch == 'wlob3' else 1)
    else:
        ctype = 0

    if is_v4:
        g100 = int(opts.get('g', 40)) * 10 if ctype == 3 else 100
    else:
        g100 = 0

    w15 = np.asarray(w15_override if w15_override is not None else sd['w15'].cpu().float().numpy(), dtype=np.float32)
    m1r = sd['m1r'].cpu().float().numpy()
    m0r = sd['m0r'].cpu().float().numpy()
    assert w15.shape == (4,) and m1r.shape == (4, 2, 15) and m0r.shape == (4, 2, 15)

    wf_list = [
        np.asarray(mw_by_reg, dtype=np.float32).ravel(),
        w15.ravel(),
        m1r.ravel(),
        m0r.ravel(),
    ]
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

    add_f(sd['spatial.book0.0.bias'].cpu().float().numpy())
    add_f(sd['spatial.book1.0.bias'].cpu().float().numpy())
    add_h(sd['spatial.book0.0.weight'].cpu().float().numpy())
    add_h(sd['spatial.book1.0.weight'].cpu().float().numpy())

    if is_v4:
        r_gsc = sd['spatial.r_glob_sc'].cpu().float().numpy()
        assert r_gsc.shape == (4, gdim), (r_gsc.shape, gdim)
        add_f(r_gsc)

    w_cproj = sd['spatial.cross_proj.weight'].cpu().float().numpy()
    assert w_cproj.shape == (d, 2 * inst_hid + gdim), (w_cproj.shape, d, inst_hid, gdim)
    add_f(sd['spatial.cross_proj.bias'].cpu().float().numpy())
    add_h(w_cproj)

    wcglu, bcglu = _fuse_ln_linear(
        sd['spatial.cross_norm.weight'].cpu(), sd['spatial.cross_norm.bias'].cpu(),
        sd['spatial.cross_glu.0.weight'].cpu(), sd['spatial.cross_glu.0.bias'].cpu()
    )
    add_f(bcglu)
    add_h(wcglu)

    if is_v4:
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
            assert rkf.shape == (4, H)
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
    if is_v4:
        hn_w = sd['head_norm.weight'].cpu().float().numpy()
        hn_b = sd['head_norm.bias'].cpu().float().numpy()
        r_hg = sd['r_hd_g'].cpu().float().numpy()
        r_hb = sd['r_hd_b'].cpu().float().numpy()
        assert r_hg.shape == (4, d) and r_hb.shape == (4, d)
        nw_hd = hn_w[None, :] * r_hg
        nb_hd = hn_b[None, :] * r_hg + r_hb
        whead = sd['head.weight'].cpu().float().numpy()
        bhead = sd['head.bias'].cpu().float().numpy()
        assert whead.shape == (exp_hrows, d), (whead.shape, exp_hrows, d)
        add_f(nw_hd)
        add_f(nb_hd)
        add_f(bhead)
        add_h(whead)
    else:
        whead, bhead = _fuse_ln_linear(
            sd['head_norm.weight'].cpu(), sd['head_norm.bias'].cpu(),
            sd['head.weight'].cpu(), sd['head.bias'].cpu()
        )
        assert whead.shape == (exp_hrows, d), (whead.shape, exp_hrows, d)
        add_f(bhead)
        add_h(whead)

    hdr = np.array([d, H, L, K, s_hid, inst_hid, ctype, fp16_spatial, sdim, gdim, hz, g100], dtype=np.int32)
    Wf = np.ascontiguousarray(np.concatenate(wf_list), dtype=np.float32)
    Wh = np.ascontiguousarray(np.concatenate(wh_list), dtype=np.uint16)
    return hdr, Wf, Wh


class WLOB4CEngine:
    def __init__(self, so_path, dscale, ft_d, ft_pnl, models_packed, um_var=3):
        self.lib = C.CDLL(so_path)
        self.lib.wlob4_step.restype = None
        self.lib.wlob4_q8_reset.restype = None
        if hasattr(self.lib, 'wlob4_has_vnni'):
            self.lib.wlob4_has_vnni.restype = C.c_int
        self.nm = len(models_packed)
        self.um_var = int(um_var)
        self.dscale = np.ascontiguousarray(dscale, dtype=np.float32)
        self.ft_d = np.ascontiguousarray(ft_d, dtype=np.float64)
        self.ft_pnl = np.ascontiguousarray(ft_pnl, dtype=np.float32)
        self.fe_s = np.zeros(576, dtype=np.float64)
        self.hdr = np.ascontiguousarray(np.concatenate([m[0] for m in models_packed]), dtype=np.int32)
        self.Wfs = [np.ascontiguousarray(m[1], dtype=np.float32) for m in models_packed]
        self.Whs = [np.ascontiguousarray(m[2], dtype=np.uint16) for m in models_packed]
        self.States = []
        for h, _, _ in models_packed:
            d, H, L, K = int(h[0]), int(h[1]), int(h[2]), int(h[3])
            st_len = L * H + (L * (K - 1) * d if K > 1 else 0)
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
        self.lib.wlob4_step(
            self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp,
            self.fesp, self.hdrp, self.Wfp, self.Whp, self.Sp,
            self.xp, self.op
        )
        return self.ob


def compile_wlob4_so(so_path='/workspace/cx/agy_exp/wlob4_c_avx2.so'):
    c_path = '/workspace/cx/agy_exp/wlob4_c.c'
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path, c_path, '-lm'],
        check=True
    )
    return so_path


if __name__ == '__main__':
    import common
    from common import WARM
    common.FASTSCAN[0] = False  # Pure CPU parity verification!
    torch.set_num_threads(2)

    so = compile_wlob4_so()
    ft_d, ft_pnl = build_fe2_tables()
    VX, _ = common.load('valid')
    U = np.load('/workspace/cx/data/valid_unit.npy')
    rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)

    # 1. Test REAL trained WorldLOB3-HZ checkpoint (PW3AF_s96.pt: um_var=3, hz=3, ctype=2)
    ck3 = torch.load('/workspace/cx/agy_exp/runs/PW3AF_s96.pt', map_location='cpu', weights_only=False)
    cfg3 = {k: v for k, v in ck3['cfg'].items() if k != 'arch'}
    m3 = WorldLOB3Net(ck3['dscale'], **cfg3).eval()
    m3.load_state_dict(ck3['sd'])
    pk3 = pack_wlob4_any_model(ck3['sd'], ck3['cfg'], mw_by_reg=(1.0,) * 4, fp16_spatial=0)
    eng3 = WLOB4CEngine(so, ck3['dscale'], ft_d, ft_pnl, [pk3], um_var=int(ck3['cfg']['um_var']))
    print('Host VNNI active:', eng3.lib.wlob4_has_vnni())

    corrs3, errs3 = [], []
    for r in range(4):
        seq_i = int(np.where(rv == r)[0][0])
        x_np = np.asarray(VX[seq_i, :400], dtype=np.float32)
        with torch.no_grad():
            m3.tick_r = torch.tensor([r], dtype=torch.long)
            pt_p = m3(torch.from_numpy(x_np[None]))[0][0, WARM:, :2].numpy()
        eng3.reset(); eng3.set_reg(r)
        c_p = np.stack([eng3.step(x_np[t]).copy() for t in range(400)])[WARM:]
        corrs3.append(float(np.corrcoef(pt_p.ravel(), c_p.ravel())[0, 1]))
        errs3.append(float(np.abs(pt_p - c_p).max()))
    print(f'1) PW3AF_s96 (wlob3 int8_q8): corr_by_reg={[round(c, 6) for c in corrs3]} max_abs_err={max(errs3):.5f}')

    # 2. Test REAL trained WorldLOB2 checkpoint (LWLOB2R_s96.pt: um_var=3, ctype=1 bf16-gate)
    ck2 = torch.load('/workspace/cx/agy_exp/runs/LWLOB2R_s96.pt', map_location='cpu', weights_only=False)
    cfg2 = {k: v for k, v in ck2['cfg'].items() if k != 'arch'}
    m2 = WorldLOB2Net(ck2['dscale'], **cfg2).eval()
    m2.load_state_dict(ck2['sd'])
    pk2 = pack_wlob4_any_model(ck2['sd'], {**ck2['cfg'], 'arch': 'wlob2'}, mw_by_reg=(1.0,) * 4, fp16_spatial=0)
    eng2 = WLOB4CEngine(so, ck2['dscale'], ft_d, ft_pnl, [pk2], um_var=int(ck2['cfg'].get('um_var', 3)))
    corrs2 = []
    for r in range(4):
        seq_i = int(np.where(rv == r)[0][0])
        x_np = np.asarray(VX[seq_i, :400], dtype=np.float32)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            m2.tick_r = torch.tensor([r], dtype=torch.long)
            pt_p = m2(torch.from_numpy(x_np[None]))[0][0, WARM:, :2].float().numpy()
        eng2.reset(); eng2.set_reg(r)
        c_p = np.stack([eng2.step(x_np[t]).copy() for t in range(400)])[WARM:]
        corrs2.append(float(np.corrcoef(pt_p.ravel(), c_p.ravel())[0, 1]))
    print(f'2) LWLOB2R_s96 (wlob2 int8_q8 bf16-gate): corr_by_reg={[round(c, 6) for c in corrs2]}')

    # 3. Test WorldLOB4Net (RGLRUv4 soft-convex g40 + RegimeFiLM + HZ5) on active + 2000-row freeze!
    torch.manual_seed(2026)
    m4 = WorldLOB4Net(ck3['dscale'], hid=192, layers=3, cell='rglru-H192-k4-c1536-g40', s_hid=48, inst_hid=128, um_var=3, hz=5).eval()
    # Copy m1r/m0r from ck3 and inject non-trivial random RegimeFiLM weights so every regime path is stressed!
    with torch.no_grad():
        m4.m1r.copy_(ck3['sd']['m1r'])
        m4.m0r.copy_(ck3['sd']['m0r'])
        m4.spatial.r_glob_sc.copy_(1.0 + 0.25 * torch.randn_like(m4.spatial.r_glob_sc))
        m4.spatial.r_sp_g.copy_(1.0 + 0.20 * torch.randn_like(m4.spatial.r_sp_g))
        m4.spatial.r_sp_b.copy_(0.15 * torch.randn_like(m4.spatial.r_sp_b))
        for cell in m4.rnn.cells:
            cell.r_kf_b.copy_(0.50 * torch.randn_like(cell.r_kf_b))
        m4.r_hd_g.copy_(1.0 + 0.20 * torch.randn_like(m4.r_hd_g))
        m4.r_hd_b.copy_(0.15 * torch.randn_like(m4.r_hd_b))

    for fp16_mode, mname in [(1, 'fp16_exact'), (0, 'int8_q8')]:
        pk4 = pack_wlob4_any_model(m4.state_dict(), m4.cfg, mw_by_reg=(1.0,) * 4, fp16_spatial=fp16_mode)
        eng4 = WLOB4CEngine(so, ck3['dscale'], ft_d, ft_pnl, [pk4], um_var=3)
        corrs_act, corrs_frz, errs_frz = [], [], []
        for r in range(4):
            seq_i = int(np.where(rv == r)[0][0])
            x_act = np.asarray(VX[seq_i, :300], dtype=np.float32)
            x_frz = np.repeat(x_act[299:300], 1500, axis=0).copy()
            x_frz[:, 109:112] = 0.0
            x_tot = np.concatenate([x_act, x_frz], axis=0)  # 1800 rows (1500-row freeze!)
            with torch.no_grad():
                m4.tick_r = torch.tensor([r], dtype=torch.long)
                pt_tot = m4(torch.from_numpy(x_tot[None]))[0][0, :, :2].numpy()
            eng4.reset(); eng4.set_reg(r)
            c_tot = np.stack([eng4.step(x_tot[t]).copy() for t in range(len(x_tot))])
            corrs_act.append(float(np.corrcoef(pt_tot[WARM:300].ravel(), c_tot[WARM:300].ravel())[0, 1]))
            corrs_frz.append(float(np.corrcoef(pt_tot[1300:].ravel(), c_tot[1300:].ravel())[0, 1]))
            errs_frz.append(float(np.abs(pt_tot[1300:] - c_tot[1300:]).max()))
        # Reset determinism check
        eng4.reset(); eng4.set_reg(0)
        c_rep1 = np.stack([eng4.step(x_tot[t]).copy() for t in range(250)])
        eng4.reset(); eng4.set_reg(0)
        c_rep2 = np.stack([eng4.step(x_tot[t]).copy() for t in range(250)])
        r_diff = float(np.abs(c_rep1 - c_rep2).max())
        print(f'3) WorldLOB4-RGLRUv4 [{mname}]: active_corr={[round(c, 6) for c in corrs_act]} freeze1500_corr={[round(c, 6) for c in corrs_frz]} freeze_max_err={max(errs_frz):.5f} reset_diff={r_diff:.2e}')

    # 4. Test WorldLOB4-MinGRU (ctype=0 + is_v4=1 + HZ5) + Shared Multi-Model Engine!
    torch.manual_seed(2027)
    m4_mg = WorldLOB4Net(ck3['dscale'], hid=192, layers=3, cell='mingru-H192-k4-c1536', s_hid=48, inst_hid=128, um_var=3, hz=5).eval()
    with torch.no_grad():
        m4_mg.m1r.copy_(ck3['sd']['m1r'])
        m4_mg.m0r.copy_(ck3['sd']['m0r'])
        m4_mg.spatial.r_glob_sc.copy_(1.0 + 0.20 * torch.randn_like(m4_mg.spatial.r_glob_sc))
        m4_mg.r_hd_g.copy_(1.0 + 0.15 * torch.randn_like(m4_mg.r_hd_g))

    pk4_rg = pack_wlob4_any_model(m4.state_dict(), m4.cfg, mw_by_reg=(0.50,) * 4, fp16_spatial=0)
    pk4_mg = pack_wlob4_any_model(m4_mg.state_dict(), m4_mg.cfg, mw_by_reg=(0.30,) * 4, fp16_spatial=0)
    pk3_sh = pack_wlob4_any_model(ck3['sd'], ck3['cfg'], mw_by_reg=(0.20,) * 4, fp16_spatial=0)
    eng_mix = WLOB4CEngine(so, ck3['dscale'], ft_d, ft_pnl, [pk4_rg, pk4_mg, pk3_sh], um_var=3)

    x_b = np.asarray(VX[int(np.where(rv == 3)[0][0]), :400], dtype=np.float32)
    with torch.no_grad():
        m4.tick_r = m4_mg.tick_r = m3.tick_r = torch.tensor([3], dtype=torch.long)
        p_mix_pt = (
            0.50 * m4(torch.from_numpy(x_b[None]))[0][0, WARM:, :2].numpy()
            + 0.30 * m4_mg(torch.from_numpy(x_b[None]))[0][0, WARM:, :2].numpy()
            + 0.20 * m3(torch.from_numpy(x_b[None]))[0][0, WARM:, :2].numpy()
        )
    eng_mix.reset(); eng_mix.set_reg(3)
    p_mix_c = np.stack([eng_mix.step(x_b[t]).copy() for t in range(400)])[WARM:]
    print(f'4) Shared 3-Model Mix (50% WL4-RGLRU + 30% WL4-MinGRU + 20% WL3-HZ): corr={np.corrcoef(p_mix_pt.ravel(), p_mix_c.ravel())[0,1]:.6f} max_err={np.abs(p_mix_pt - p_mix_c).max():.5f}')

    # 5. Single-core timing benchmark (2x WorldLOB4 vs 3x WorldLOB4/MinGRU)
    eng_2m = WLOB4CEngine(so, ck3['dscale'], ft_d, ft_pnl, [pk4_rg, pk4_mg], um_var=3)
    eng_2m.reset(); eng_2m.set_reg(3)
    for t in range(100):
        eng_2m.step(x_b[t])
    t0 = time.perf_counter()
    N_BENCH = 5000
    for i in range(N_BENCH):
        eng_2m.step(x_b[i % 400])
    dt2 = (time.perf_counter() - t0) * 1e6 / N_BENCH
    t0 = time.perf_counter()
    for i in range(N_BENCH):
        eng_mix.step(x_b[i % 400])
    dt3 = (time.perf_counter() - t0) * 1e6 / N_BENCH
    print(f'5) Timing: 2-model WLOB4={dt2:.2f} us/row (~{dt2*1.5/60:.1f}m @ 1.5M rows) | 3-model WLOB4+MG+WL3={dt3:.2f} us/row (~{dt3*1.5/60:.1f}m @ 1.5M rows)')
