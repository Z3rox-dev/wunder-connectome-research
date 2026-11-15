"""Packer & ctypes wrapper for wlob3_c.c (Universal WorldLOB3Net + WorldLOB2Net AVX2 C engine).
Supports:
  - WorldLOB3Net (arch='wlob3', side_dim=155, glob_dim=56, ctype=2 RGLRUv3 fp32 or ctype=0 MinGRU, hz=0 or 3)
  - WorldLOB2Net (arch='wlob2', side_dim=141, glob_dim=24, ctype=1 RGLRUv2 bf16-gate or ctype=0 MinGRU, hz=0)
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
from agy_exp.pack_wlob2 import build_fe2_tables, _fuse_ln_linear
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.models_v3 import WorldLOB3Net


def pack_wlob_any_model(sd, cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=0, w15_override=None):
    """Packs either WorldLOB3Net or WorldLOB2Net into (hdr int32[12], Wf float32, Wh uint16[fp16])."""
    arch = str(cfg.get('arch', 'wlob3'))
    d = int(cfg['hid'])
    L = int(cfg['layers'])
    s_hid = int(cfg.get('s_hid', 48))
    inst_hid = int(cfg.get('inst_hid', 128))
    hz = int(cfg.get('hz', 0)) if arch == 'wlob3' else 0
    sdim = 155 if arch == 'wlob3' else 141
    gdim = 56 if arch == 'wlob3' else 24

    cell = str(cfg['cell'])
    if cell.startswith('rglru'):
        ctype = 2 if arch == 'wlob3' else 1
    else:
        ctype = 0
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
        add_h(sd[f'rnn.cells.{l}.lin.weight'].cpu().float().numpy())
        add_f(sd[f'rnn.cells.{l}.out.bias'].cpu().float().numpy())
        add_h(sd[f'rnn.cells.{l}.out.weight'].cpu().float().numpy())

        wmlp, bmlp = _fuse_ln_linear(
            sd[f'rnn.n2.{l}.weight'].cpu(), sd[f'rnn.n2.{l}.bias'].cpu(),
            sd[f'rnn.mlps.{l}.0.weight'].cpu(), sd[f'rnn.mlps.{l}.0.bias'].cpu()
        )
        add_f(bmlp)
        add_h(wmlp)

    whead, bhead = _fuse_ln_linear(
        sd['head_norm.weight'].cpu(), sd['head_norm.bias'].cpu(),
        sd['head.weight'].cpu(), sd['head.bias'].cpu()
    )
    exp_hrows = (hz * 94 + hz) if hz > 0 else 94
    assert whead.shape == (exp_hrows, d), (whead.shape, exp_hrows, d)
    add_f(bhead)
    add_h(whead)

    hdr = np.array([d, H, L, K, s_hid, inst_hid, ctype, fp16_spatial, sdim, gdim, hz, 0], dtype=np.int32)
    Wf = np.ascontiguousarray(np.concatenate(wf_list), dtype=np.float32)
    Wh = np.ascontiguousarray(np.concatenate(wh_list), dtype=np.uint16)
    return hdr, Wf, Wh


class WLOB3CEngine:
    def __init__(self, so_path, dscale, ft_d, ft_pnl, models_packed, um_var=3):
        self.lib = C.CDLL(so_path)
        self.lib.wlob3_step.restype = None
        self.lib.wlob3_q8_reset.restype = None
        self.nm = len(models_packed)
        self.um_var = int(um_var)
        self.dscale = np.ascontiguousarray(dscale, dtype=np.float32)
        self.ft_d = np.ascontiguousarray(ft_d, dtype=np.float64)
        self.ft_pnl = np.ascontiguousarray(ft_pnl, dtype=np.float32)
        self.fe_s = np.zeros(448, dtype=np.float64)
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
        self.lib.wlob3_step(
            self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp,
            self.fesp, self.hdrp, self.Wfp, self.Whp, self.Sp,
            self.xp, self.op
        )
        return self.ob


def compile_wlob3_so(so_path='/workspace/cx/agy_exp/wlob3_c_avx2.so'):
    c_path = '/workspace/cx/agy_exp/wlob3_c.c'
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path, c_path, '-lm'],
        check=True
    )
    return so_path


if __name__ == '__main__':
    import common
    from common import WARM
    common.FASTSCAN[0] = False  # Pure CPU smoke check while GPUs run Wave 2!
    torch.set_num_threads(2)

    so = compile_wlob3_so()
    ft_d, ft_pnl = build_fe2_tables()
    VX, _ = common.load('valid')
    U = np.load('/workspace/cx/data/valid_unit.npy')
    rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)

    # 1. Test REAL trained Wave-1 WorldLOB3-HZ checkpoint (hz=3, um_var=1)!
    ck3 = torch.load('/workspace/cx/agy_exp/runs/WLOB3HZST_s300_ev3.pt', map_location='cpu', weights_only=False)
    cfg3 = {k: v for k, v in ck3['cfg'].items() if k != 'arch'}
    m3 = WorldLOB3Net(ck3['dscale'], **cfg3).eval()
    m3.load_state_dict(ck3['sd'])

    for fp16_mode, mname in [(1, 'fp16_spatial'), (0, 'int8_q8')]:
        pk3 = pack_wlob_any_model(ck3['sd'], ck3['cfg'], mw_by_reg=(1.0,)*4, fp16_spatial=fp16_mode)
        eng3 = WLOB3CEngine(so, ck3['dscale'], ft_d, ft_pnl, [pk3], um_var=int(ck3['cfg']['um_var']))
        corrs, errs = [], []
        for r in range(4):
            seq_i = int(np.where(rv == r)[0][0])
            x_np = np.asarray(VX[seq_i, :400], dtype=np.float32)
            with torch.no_grad():
                m3.tick_r = torch.tensor([r], dtype=torch.long)
                pt_out, _ = m3(torch.from_numpy(x_np[None]))
                pt_p = pt_out[0, WARM:, :2].numpy()
            eng3.reset(); eng3.set_reg(r)
            c_p = np.zeros((400, 2), dtype=np.float32)
            for t in range(400):
                c_p[t] = eng3.step(x_np[t])
            c_p = c_p[WARM:]
            corrs.append(float(np.corrcoef(pt_p.ravel(), c_p.ravel())[0, 1]))
            errs.append(float(np.abs(pt_p - c_p).max()))
        print(f'WLOB3HZST_s300_ev3 [{mname}]: corr_by_reg={[round(c, 6) for c in corrs]} max_abs_err={max(errs):.5f}')

    # 2. Test WorldLOB3-HZ with um_var=3 (our Wave-2/Wave-3 production architecture!)
    torch.manual_seed(77)
    m3_u3 = WorldLOB3Net(ck3['dscale'], hid=192, layers=3, cell='rglru-H192-k4-c1536', s_hid=48, inst_hid=128, um_var=3, hz=3).eval()
    m3_u3.load_state_dict(ck3['sd'], strict=False)
    pk3_u3 = pack_wlob_any_model(m3_u3.state_dict(), m3_u3.cfg, mw_by_reg=(1.0,)*4, fp16_spatial=0)
    eng3_u3 = WLOB3CEngine(so, ck3['dscale'], ft_d, ft_pnl, [pk3_u3], um_var=3)
    corrs_u3 = []
    for r in range(4):
        seq_i = int(np.where(rv == r)[0][0])
        x_np = np.asarray(VX[seq_i, :400], dtype=np.float32)
        with torch.no_grad():
            m3_u3.tick_r = torch.tensor([r], dtype=torch.long)
            pt_p = m3_u3(torch.from_numpy(x_np[None]))[0][0, WARM:, :2].numpy()
        eng3_u3.reset(); eng3_u3.set_reg(r)
        c_p = np.stack([eng3_u3.step(x_np[t]).copy() for t in range(400)])[WARM:]
        corrs_u3.append(float(np.corrcoef(pt_p.ravel(), c_p.ravel())[0, 1]))
    print(f'WorldLOB3HZ (um_var=3, int8_q8): corr_by_reg={[round(c, 6) for c in corrs_u3]}')
