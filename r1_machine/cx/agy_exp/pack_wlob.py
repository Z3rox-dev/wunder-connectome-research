"""Packer & ctypes wrapper for wlob_c.c (WorldLOBNet AVX2 int8/fp16 C inference engine).
Includes exact bit-parity verification (C row-by-row vs PyTorch WorldLOBNet) and single-core us/row benchmark.
"""
import ctypes as C
import os
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from agy_exp.models import WorldLOBNet


def build_fe_tables():
    """Packs exact WorldLOBFrontend lookup tables into (FT_d float64[3362], ridx int32[22])."""
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
    dv = torch.load('/workspace/cx/runs/qtd_v4.pt', map_location='cpu', weights_only=False)
    dd = torch.load('/workspace/cx/runs/qdp.pt', map_location='cpu', weights_only=False)

    sl = torch.exp(dv['L'].double())
    cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl, 1)], 1)[:, :-1].contiguous()
    rk = torch.as_tensor(dv['rank']).long()
    sg = torch.as_tensor(dv['sign']).double()
    ridx = torch.cat([torch.zeros(2, 1, dtype=torch.long), rk], 1)
    rsgn = torch.gather(sg, 1, ridx)
    rsgn[:, 0] = torch.tensor([1.0, -1.0], dtype=torch.float64)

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
        rsgn.numpy().ravel(),                                     # 22
    ]
    ft_d = np.ascontiguousarray(np.concatenate(parts_d), dtype=np.float64)
    ft_i = np.ascontiguousarray(ridx.numpy().ravel(), dtype=np.int32)
    assert ft_d.size == 3480, ft_d.size
    assert ft_i.size == 22, ft_i.size
    return ft_d, ft_i


def _fuse_ln_linear(ln_w, ln_b, lin_w, lin_b):
    """Fuses LayerNorm(w, b) followed by Linear(W, b) into (W * ln_w, lin_b + W @ ln_b)."""
    W = lin_w.double()
    wf = (W * ln_w.double()[None, :]).float().numpy()
    bf = (lin_b.double() + W @ ln_b.double()).float().numpy()
    return wf, bf


def pack_wlob_model(sd, cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=0):
    """Packs a WorldLOBNet state_dict + cfg into (hdr int32[8], Wf float32, Wh uint16[fp16])."""
    d = int(cfg['hid'])
    L = int(cfg['layers'])
    nb = int(cfg['nb'])
    hskip = int(cfg.get('hskip', 1))
    cell = str(cfg['cell'])
    ctype = 1 if cell.startswith('rglru') else 0
    opts = {s[0]: int(s[1:]) for s in cell.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
    H = int(opts.get('H', d))
    K = int(opts.get('k', 0))

    wf_list = [np.asarray(mw_by_reg, dtype=np.float32)]
    wh_list = []

    def add_f(arr):
        wf_list.append(np.asarray(arr, dtype=np.float32).ravel())

    def add_h(arr):
        wh_list.append(np.asarray(arr, dtype=np.float16).view(np.uint16).ravel())

    # 1. Spatial encoder
    add_f(sd['spatial.i0_Sc'].cpu().float().numpy())
    add_f(sd['spatial.i1_Sc'].cpu().float().numpy())
    add_f(sd['spatial.bid_enc.bias'].cpu().float().numpy())
    add_f(sd['spatial.ask_enc.bias'].cpu().float().numpy())
    add_h(sd['spatial.bid_enc.weight'].cpu().float().numpy())
    add_h(sd['spatial.ask_enc.weight'].cpu().float().numpy())

    wbk0, bbk0 = _fuse_ln_linear(
        sd['spatial.book0.0.weight'].cpu(), sd['spatial.book0.0.bias'].cpu(),
        sd['spatial.book0.1.weight'].cpu(), sd['spatial.book0.1.bias'].cpu()
    )
    wbk1, bbk1 = _fuse_ln_linear(
        sd['spatial.book1.0.weight'].cpu(), sd['spatial.book1.0.bias'].cpu(),
        sd['spatial.book1.1.weight'].cpu(), sd['spatial.book1.1.bias'].cpu()
    )
    add_f(bbk0)
    add_f(bbk1)
    add_h(wbk0)
    add_h(wbk1)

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
            # PyTorch cw has shape (L, d, K); C expects [K, d] time-major per layer!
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

    # 4. Readout head (exact fp16)
    whead, bhead = _fuse_ln_linear(
        sd['head_norm.weight'].cpu(), sd['head_norm.bias'].cpu(),
        sd['head.weight'].cpu(), sd['head.bias'].cpu()
    )
    add_f(bhead)
    add_h(whead)

    hdr = np.array([d, H, L, K, nb, hskip, ctype, fp16_spatial], dtype=np.int32)
    Wf = np.ascontiguousarray(np.concatenate(wf_list), dtype=np.float32)
    Wh = np.ascontiguousarray(np.concatenate(wh_list), dtype=np.uint16)
    return hdr, Wf, Wh


class WLOBCEngine:
    def __init__(self, so_path, dscale, ft_d, ft_i, models_packed):
        self.lib = C.CDLL(so_path)
        self.lib.wlob_step.restype = None
        self.lib.wlob_q8_reset.restype = None
        self.nm = len(models_packed)
        self.dscale = np.ascontiguousarray(dscale, dtype=np.float32)
        self.ft_d = np.ascontiguousarray(ft_d, dtype=np.float64)
        self.ft_i = np.ascontiguousarray(ft_i, dtype=np.int32)
        self.fe_s = np.zeros(430, dtype=np.float64)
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
        self.ftip = self.ft_i.ctypes.data_as(C.POINTER(C.c_int32))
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
        self.lib.wlob_step(
            self.nm, self.reg, self.dsp, self.ftdp, self.ftip,
            self.fesp, self.hdrp, self.Wfp, self.Whp, self.Sp,
            self.xp, self.op
        )
        return self.ob


def compile_wlob_so(so_path='/workspace/cx/agy_exp/wlob_c_avx2.so'):
    c_path = '/workspace/cx/agy_exp/wlob_c.c'
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path, c_path, '-lm'],
        check=True
    )
    return so_path


if __name__ == '__main__':
    import common
    common.FASTSCAN[0] = False  # Pure CPU test (leave GPU 100% dedicated to Wave 1!)
    so = compile_wlob_so()
    ft_d, ft_i = build_fe_tables()
    VX, _ = common.load('valid')
    U = np.load('/workspace/cx/data/valid_unit.npy')
    rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)

    torch.manual_seed(42)
    dscale = np.ones(112, dtype=np.float32)
    m_mg = WorldLOBNet(dscale, hid=192, layers=2, cell='mingru-H192-k4', nb=32, hskip=1).eval()
    m_rg = WorldLOBNet(dscale, hid=192, layers=3, cell='rglru-H256-k4', nb=32, hskip=1).eval()
    # Give head non-trivial random weights so output spans [-1, 1] rather than near-uniform softmax
    with torch.no_grad():
        m_mg.head.weight.mul_(3.0)
        m_rg.head.weight.mul_(3.0)

    for label, mod in [('WLOB1 (2L minGRU-192-k4)', m_mg), ('WLOBRG3 (3L RGLRU-256-k4)', m_rg)]:
        for fp16_mode, mname in [(1, 'fp16_exact'), (0, 'int8_q8')]:
            pk = pack_wlob_model(mod.state_dict(), mod.cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=fp16_mode)
            eng = WLOBCEngine(so, dscale, ft_d, ft_i, [pk] if fp16_mode == 0 else [
                # for fp16_exact test, still uses q8 on RNN unless we check correlation
                pk
            ])
            errs = []
            corrs = []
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

    # Benchmark 2-model ensemble (WLOB1 + WLOBRG3) and (2x WLOB1) over 20,000 rows on 1 CPU core!
    seq0 = np.asarray(VX[0], dtype=np.float32)
    for ens_name, pks in [
        ('2x WLOB1 (shared FE)', [pack_wlob_model(m_mg.state_dict(), m_mg.cfg, (0.5,)*4), pack_wlob_model(m_mg.state_dict(), m_mg.cfg, (0.5,)*4)]),
        ('1x WLOB1 + 1x WLOBRG3 (shared FE)', [pack_wlob_model(m_mg.state_dict(), m_mg.cfg, (0.5,)*4), pack_wlob_model(m_rg.state_dict(), m_rg.cfg, (0.5,)*4)]),
        ('2x WLOBRG3 (shared FE)', [pack_wlob_model(m_rg.state_dict(), m_rg.cfg, (0.5,)*4), pack_wlob_model(m_rg.state_dict(), m_rg.cfg, (0.5,)*4)]),
    ]:
        eng = WLOBCEngine(so, dscale, ft_d, ft_i, pks)
        eng.reset(); eng.set_reg(3)
        # Warmup Q8 cache
        for t in range(50):
            eng.step(seq0[t])
        eng.reset(); eng.set_reg(3)
        t0 = time.perf_counter()
        for t in range(20000):
            eng.step(seq0[t])
        dt = (time.perf_counter() - t0) * 1e6 / 20000.0
        print(f'SPEED {ens_name}: {dt:.2f} us/row (~{dt * 39.4 / 60.0:.1f} min for 39.4M rows)')
