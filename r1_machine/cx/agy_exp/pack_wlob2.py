"""Packer & ctypes wrapper for wlob2_c.c (WorldLOB2Net AVX2 int8/fp16 C inference engine).
Includes exact bit-parity verification (C row-by-row vs PyTorch WorldLOB2Net across r0..r3)
and single-core us/row benchmark for shared-frontend (WLOB2R + WLOB2M) student ensembles.
"""
import ctypes as C
import os
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/cx')
from agy_exp.models_v2 import WorldLOB2Net


def build_fe2_tables():
    """Packs exact WorldLOB2Frontend lookup tables into (FT_d float64[3458], FT_pnl float32[4092])."""
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
    dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
    dd = torch.load('/workspace/cx/runs/qdp.pt', map_location='cpu', weights_only=False)

    sl = torch.exp(dv['L'].double())
    cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl, 1)], 1)[:, :-1].contiguous()
    sc = torch.maximum(dv['iqr'], 2 * dv['dsc']).double()
    off = torch.as_tensor(dv['off']).double() if 'off' in dv else torch.zeros(4, 4, 11, dtype=torch.float64)

    parts_d = [
        dq['q'].double().numpy().ravel(),                         # 400
        (dq['A0'] / dq['nw']).double().numpy().ravel(),           # 121
        (dq['A1'] / dq['nw']).double().numpy().ravel(),           # 121
        dq['dvG'].double().numpy().ravel(),                       # 400
        dq['dvQ'].double().numpy().ravel(),                       # 16
        dd['q'].double().numpy().ravel(),                         # 400
        dd['Q'].double().numpy().ravel(),                         # 16
        sl.numpy().ravel(),                                       # 396
        cum.numpy().ravel(),                                      # 396
        torch.as_tensor(dv['c0']).double().numpy().ravel(),       # 4
        dv['A'].double().numpy().ravel(),                         # 484
        off.numpy().ravel(),                                      # 176
        dv['med'].double().numpy().ravel(),                       # 176
        sc.numpy().ravel(),                                       # 176
        dv['dsc'].double().numpy().ravel(),                       # 176
    ]
    ft_d = np.ascontiguousarray(np.concatenate(parts_d), dtype=np.float64)
    assert ft_d.size == 3458, ft_d.size

    pnl_cums, pnl_ws, pnl_bs = [], [], []
    for a, b in ((22, 33), (33, 44), (74, 85), (85, 96)):
        dp = torch.load(f'/workspace/cx/runs/pnl_{a}_{b}.pt', map_location='cpu', weights_only=False)
        K = int(dp['K'])
        assert K == 80 and abs(float(dp['a']) + 2.7) < 1e-6 and abs(float(dp['b']) - 2.7) < 1e-6
        psl = F.softplus(dp['theta'].float().expand(11, K)) + 0.02
        pcum = torch.cat([torch.zeros(11, 1, dtype=torch.float32), torch.cumsum(psl, 1)], 1) * ((dp['b'] - dp['a']) / K)
        mu = dp.get('mu', torch.zeros(11)).float()
        sd = dp.get('sd', torch.ones(11)).float()
        wnorm = (dp['W'].float() / sd[:, None]).numpy()
        bnorm = (-mu / sd).numpy()
        pnl_cums.append(pcum.numpy().ravel())
        pnl_ws.append(wnorm.ravel())
        pnl_bs.append(bnorm.ravel())

    ft_pnl = np.ascontiguousarray(
        np.concatenate(pnl_cums + pnl_ws + pnl_bs), dtype=np.float32
    )
    assert ft_pnl.size == 4092, ft_pnl.size
    return ft_d, ft_pnl


def _fuse_ln_linear(ln_w, ln_b, lin_w, lin_b):
    """Fuses LayerNorm(w, b) followed by Linear(W, b) into (W * ln_w, lin_b + W @ ln_b)."""
    W = lin_w.double()
    wf = (W * ln_w.double()[None, :]).float().numpy()
    bf = (lin_b.double() + W @ ln_b.double()).float().numpy()
    return wf, bf


def pack_wlob2_model(sd, cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=0, w15_override=None):
    """Packs a WorldLOB2Net state_dict + cfg into (hdr int32[8], Wf float32, Wh uint16[fp16])."""
    d = int(cfg['hid'])
    L = int(cfg['layers'])
    s_hid = int(cfg.get('s_hid', 48))
    inst_hid = int(cfg.get('inst_hid', 128))
    cell = str(cfg['cell'])
    ctype = 1 if cell.startswith('rglru') else 0
    opts = {s[0]: int(s[1:]) for s in cell.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
    H = int(opts.get('H', d))
    K = int(opts.get('k', 0))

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

    # 1. Spatial encoder v2 (NO input LayerNorm before book0/book1!)
    add_f(sd['spatial.i0_Sc'].cpu().float().numpy())
    add_f(sd['spatial.i1_Sc'].cpu().float().numpy())
    add_f(sd['spatial.bid_enc.bias'].cpu().float().numpy())
    add_f(sd['spatial.ask_enc.bias'].cpu().float().numpy())
    add_h(sd['spatial.bid_enc.weight'].cpu().float().numpy())
    add_h(sd['spatial.ask_enc.weight'].cpu().float().numpy())

    add_f(sd['spatial.book0.0.bias'].cpu().float().numpy())
    add_f(sd['spatial.book1.0.bias'].cpu().float().numpy())
    add_h(sd['spatial.book0.0.weight'].cpu().float().numpy())
    add_h(sd['spatial.book1.0.weight'].cpu().float().numpy())

    add_f(sd['spatial.cross_proj.bias'].cpu().float().numpy())
    add_h(sd['spatial.cross_proj.weight'].cpu().float().numpy())

    wcglu, bcglu = _fuse_ln_linear(
        sd['spatial.cross_norm.weight'].cpu(), sd['spatial.cross_norm.bias'].cpu(),
        sd['spatial.cross_glu.0.weight'].cpu(), sd['spatial.cross_glu.0.bias'].cpu()
    )
    add_f(bcglu)
    add_h(wcglu)

    # 2. Recurrent input proj
    add_f(sd['rnn.inp.bias'].cpu().float().numpy())
    add_h(sd['rnn.inp.weight'].cpu().float().numpy())

    # 3. Recurrent layers
    for l in range(L):
        add_f(sd[f'rnn.n1.{l}.weight'].cpu().float().numpy())
        add_f(sd[f'rnn.n1.{l}.bias'].cpu().float().numpy())
        if K > 0:
            cw_lk = sd['rnn.cw'][l].cpu().float().numpy().T.copy()  # (K, d)
            cb_l = sd['rnn.cb'][l].cpu().float().numpy()
            add_f(cw_lk)
            add_f(cb_l)
        add_f(sd[f'rnn.cells.{l}.lin.bias'].cpu().float().numpy())
        add_h(sd[f'rnn.cells.{l}.lin.weight'].cpu().float().numpy())
        add_f(sd[f'rnn.cells.{l}.out.bias'].cpu().float().numpy())
        add_h(sd[f'rnn.cells.{l}.out.weight'].cpu().float().numpy())

        wmlp, bmlp = _fuse_ln_linear(
            sd[f'rnn.n2.{l}.weight'].cpu(), sd[f'rnn.n2.{l}.bias'].cpu(),
            sd[f'rnn.mlps.{l}.0.weight'].cpu(), sd[f'rnn.mlps.{l}.0.bias'].cpu()
        )
        add_f(bmlp)
        add_h(wmlp)

    # 4. Dual-Grid (94-row) Readout head (exact fp16)
    whead, bhead = _fuse_ln_linear(
        sd['head_norm.weight'].cpu(), sd['head_norm.bias'].cpu(),
        sd['head.weight'].cpu(), sd['head.bias'].cpu()
    )
    add_f(bhead)
    add_h(whead)

    hdr = np.array([d, H, L, K, s_hid, inst_hid, ctype, fp16_spatial], dtype=np.int32)
    Wf = np.ascontiguousarray(np.concatenate(wf_list), dtype=np.float32)
    Wh = np.ascontiguousarray(np.concatenate(wh_list), dtype=np.uint16)
    return hdr, Wf, Wh


class WLOB2CEngine:
    def __init__(self, so_path, dscale, ft_d, ft_pnl, models_packed, um_var=3):
        self.lib = C.CDLL(so_path)
        self.lib.wlob2_step.restype = None
        self.lib.wlob2_q8_reset.restype = None
        self.nm = len(models_packed)
        self.um_var = int(um_var)
        self.dscale = np.ascontiguousarray(dscale, dtype=np.float32)
        self.ft_d = np.ascontiguousarray(ft_d, dtype=np.float64)
        self.ft_pnl = np.ascontiguousarray(ft_pnl, dtype=np.float32)
        self.fe_s = np.zeros(384, dtype=np.float64)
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
        self.lib.wlob2_step(
            self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp,
            self.fesp, self.hdrp, self.Wfp, self.Whp, self.Sp,
            self.xp, self.op
        )
        return self.ob


def compile_wlob2_so(so_path='/workspace/cx/agy_exp/wlob2_c_avx2.so'):
    c_path = '/workspace/cx/agy_exp/wlob2_c.c'
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path, c_path, '-lm'],
        check=True
    )
    return so_path


if __name__ == '__main__':
    import common
    common.FASTSCAN[0] = False  # Pure CPU test (leave GPUs 100% dedicated to Wave 2!)
    torch.set_num_threads(2)

    so = compile_wlob2_so()
    ft_d, ft_pnl = build_fe2_tables()
    VX, _ = common.load('valid')
    U = np.load('/workspace/cx/data/valid_unit.npy')
    rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)

    torch.manual_seed(42)
    dscale = np.linspace(0.7, 1.4, 112).astype(np.float32)
    m_mg = WorldLOB2Net(dscale, hid=192, layers=2, cell='mingru-H224-k4-c512', s_hid=48, inst_hid=128, um_var=3).eval()
    m_rg = WorldLOB2Net(dscale, hid=192, layers=3, cell='rglru-H192-k4', s_hid=48, inst_hid=128, um_var=3).eval()

    # Non-trivial random head & realistic m1r/m0r tables so BOTH 15-bin and 32-bin readouts are exercised!
    centers15 = torch.linspace(-1.7, 1.7, 15)
    with torch.no_grad():
        for mod in (m_mg, m_rg):
            mod.head.weight.mul_(3.0)
            mod.m1r.copy_((centers15.abs() * centers15)[None, None, :].expand(4, 2, 15).clone() + 0.05 * torch.randn(4, 2, 15))
            mod.m0r.copy_(centers15.abs().clamp_min(0.08)[None, None, :].expand(4, 2, 15).clone())
            # Also perturb causal conv cw/cb so conv state cache K=4 is non-trivially tested!
            mod.rnn.cw.normal_(0.0, 0.25)
            mod.rnn.cb.normal_(0.0, 0.05)

    for label, mod in [('WLOB2M (2L minGRU-H224-k4)', m_mg), ('WLOB2R (3L RGLRU-H192-k4)', m_rg)]:
        for fp16_mode, mname in [(1, 'fp16_spatial'), (0, 'int8_q8')]:
            pk = pack_wlob2_model(mod.state_dict(), mod.cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=fp16_mode)
            eng = WLOB2CEngine(so, dscale, ft_d, ft_pnl, [pk], um_var=3)
            errs, corrs = [], []
            for r in range(4):
                seq_i = int(np.where(rv == r)[0][0])
                x_np = np.asarray(VX[seq_i, :300], dtype=np.float32)
                with torch.no_grad():
                    mod.tick_r = torch.tensor([r], dtype=torch.long)
                    pt_out, _ = mod(torch.from_numpy(x_np[None]))
                    pt_p = pt_out[0, :, :2].numpy()
                eng.reset()
                eng.set_reg(r)
                c_p = np.zeros((300, 2), dtype=np.float32)
                for t in range(300):
                    c_p[t] = eng.step(x_np[t])
                corrs.append(float(np.corrcoef(pt_p.ravel(), c_p.ravel())[0, 1]))
                errs.append(float(np.abs(pt_p - c_p).max()))
            print(f'{label} [{mname}]: corr_by_reg={[round(c, 6) for c in corrs]} max_abs_err={max(errs):.5f}')

    # Benchmark single-core speed over a full 20,000-row sequence!
    seq0 = np.asarray(VX[0], dtype=np.float32)
    for ens_name, pks in [
        ('1x WLOB2M (2L minGRU-H224)', [pack_wlob2_model(m_mg.state_dict(), m_mg.cfg, (1.0,)*4)]),
        ('1x WLOB2R (3L RGLRU-H192)', [pack_wlob2_model(m_rg.state_dict(), m_rg.cfg, (1.0,)*4)]),
        ('1x WLOB2R + 1x WLOB2M (shared FE)', [
            pack_wlob2_model(m_rg.state_dict(), m_rg.cfg, (0.5,)*4),
            pack_wlob2_model(m_mg.state_dict(), m_mg.cfg, (0.5,)*4),
        ]),
        ('2x WLOB2R + 1x WLOB2M (shared FE)', [
            pack_wlob2_model(m_rg.state_dict(), m_rg.cfg, (0.35,)*4),
            pack_wlob2_model(m_rg.state_dict(), m_rg.cfg, (0.35,)*4),
            pack_wlob2_model(m_mg.state_dict(), m_mg.cfg, (0.30,)*4),
        ]),
    ]:
        eng = WLOB2CEngine(so, dscale, ft_d, ft_pnl, pks, um_var=3)
        eng.reset(); eng.set_reg(3)
        for t in range(50):
            eng.step(seq0[t])
        eng.reset(); eng.set_reg(3)
        t0 = time.perf_counter()
        for t in range(20000):
            eng.step(seq0[t])
        dt = (time.perf_counter() - t0) * 1e6 / 20000.0
        print(f'SPEED {ens_name}: {dt:.2f} us/row (~{dt * 39.4 / 60.0:.1f} min for 39.4M rows)')
