"""C-Engine Packer, Verification Suite & Latency Benchmark for WorldLOB8Net (+ hybrid v2..v5)."""
import ctypes as C
import os
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from agy_exp.pack_wlob5 import (
    _fuse_ln_linear,
    build_fe5_tables,
    pack_wlob5_any_model,
)

build_fe8_tables = build_fe5_tables
NF = 112
NB_TOT = 47
WLOB8_C_PATH = '/workspace/cx/agy_exp/wlob8_c.c'


def normalize_dscale5(ds, leg_ds=None):
    """Return contiguous float32[5, 112]: rows 0..3 for v8 per-regime, row 4 for legacy v2..v5."""
    out = np.zeros((5, NF), dtype=np.float32)
    arr = np.asarray(ds, dtype=np.float32)
    if arr.shape == (5, NF) or arr.shape == (5 * NF,):
        out[:] = arr.reshape(5, NF)
        if leg_ds is not None:
            out[4] = np.asarray(leg_ds, dtype=np.float32).reshape(NF)
    elif arr.shape == (4, NF) or arr.shape == (4 * NF,):
        out[:4] = arr.reshape(4, NF)
        out[4] = (
            np.asarray(leg_ds, dtype=np.float32).reshape(NF)
            if leg_ds is not None
            else out[0]
        )
    elif arr.shape == (NF,):
        out[:4] = arr[None, :]
        out[4] = arr
        if leg_ds is not None:
            out[4] = np.asarray(leg_ds, dtype=np.float32).reshape(NF)
    else:
        raise ValueError(f'Unsupported dscale shape: {arr.shape}')
    return np.ascontiguousarray(out, dtype=np.float32)


def merge_dscale5(v8_ds, leg_ds):
    """Merge v8 dscale[4, 112] (or None) and legacy dscale[112] (or None) into float32[5, 112]."""
    if v8_ds is not None and leg_ds is not None:
        return normalize_dscale5(v8_ds, leg_ds)
    if v8_ds is not None:
        return normalize_dscale5(v8_ds)
    if leg_ds is not None:
        return normalize_dscale5(leg_ds)
    return np.ones((5, NF), dtype=np.float32)


def compile_wlob8_so(so_path='/workspace/cx/agy_exp/wlob8_c_avx2.so', extra_flags=()):
    """Compile wlob8_c.c into a shared library supporting runtime AVX-512 VNNI / AVX2 dispatch."""
    cmd = [
        'gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math',
        '-shared', '-fPIC', *extra_flags, WLOB8_C_PATH, '-lm', '-o', str(so_path),
    ]
    subprocess.run(cmd, check=True)
    return str(so_path)


def _parse_cell_opts_v8(cell_str, sd, d):
    parts = str(cell_str).lower().split('-')
    opts = {}
    for p in parts[1:]:
        for i, ch in enumerate(p):
            if ch.isdigit():
                opts[p[:i]] = int(p[i:])
                break
        else:
            opts[p] = 1

    kind = parts[0]
    w_lin = sd['rnn.cells.0.lin.weight']
    w_out = sd['rnn.cells.0.out.weight']
    crows = int(w_lin.shape[0])
    hv = int(w_out.shape[1])

    if kind == 'gdelta':
        ctype = 6
        gla_heads = int(sd['rnn.cells.0.r_kf_b'].shape[1])
        gla_dk = (crows - 2 * gla_heads - 3 * hv) // (2 * gla_heads)
        dv = hv // gla_heads
        assert gla_heads * dv == hv and crows == 2 * gla_heads + 2 * gla_heads * gla_dk + 3 * hv, (
            gla_heads, gla_dk, hv, crows
        )
        H_st = gla_heads * gla_dk * dv
        g100 = int(opts.get('g', 40) * 10)
    elif kind == 'gla':
        ctype = 4
        gla_heads = int(opts.get('H', opts.get('h', 6)))
        rk_dim = int(sd['rnn.cells.0.r_kf_b'].shape[1])
        gla_dk = rk_dim // gla_heads
        assert gla_heads * gla_dk == rk_dim and crows == 3 * rk_dim + 3 * hv, (
            gla_heads, rk_dim, hv, crows
        )
        H_st = gla_heads * gla_dk * (hv // gla_heads)
        g100 = int(opts.get('g', 80) * 10)
    elif kind.startswith('rglru'):
        ctype = 3
        gla_heads = 0
        gla_dk = 0
        H_st = int(sd['rnn.cells.0.r_kf_b'].shape[1])
        assert hv == H_st and crows == 4 * H_st, (hv, H_st, crows)
        g100 = int(opts.get('g', 80) * 10)
    elif kind == 'mingru':
        ctype = 0
        gla_heads = 0
        gla_dk = 0
        H_st = hv
        assert crows == 2 * H_st, (crows, H_st)
        g100 = 100
    else:
        raise ValueError(f'Unsupported WorldLOB8 cell type: {cell_str}')
    return ctype, H_st, g100, gla_heads, gla_dk, crows, hv


def _apply_temp_v5_sd(sd, cfg, temp_by_reg):
    sd = {k: v.clone() if torch.is_tensor(v) else v for k, v in sd.items()}
    hz = int(cfg.get('hz', sd['r_hz_b2'].shape[1] if 'r_hz_b2' in sd else 0))
    nbins = hz * 2 * NB_TOT if hz > 0 else 2 * NB_TOT
    hw0 = sd['head.weight'][:nbins].float()
    hb0 = sd['head.bias'][:nbins].float()
    rdw = sd['r_head_dw'][:, :nbins].float().clone()
    rdb = sd['r_head_db'][:, :nbins].float().clone()
    for r in range(4):
        tr = 1.0 if temp_by_reg[r] is None else float(temp_by_reg[r])
        assert tr > 0.0, f'Invalid temperature for reg {r}: {tr}'
        if abs(tr - 1.0) > 1e-7:
            rdw[r] = (hw0 + rdw[r]) / tr - hw0
            rdb[r] = (hb0 + rdb[r]) / tr - hb0
    sd['r_head_dw'] = sd['r_head_dw'].float().clone()
    sd['r_head_db'] = sd['r_head_db'].float().clone()
    sd['r_head_dw'][:, :nbins] = rdw
    sd['r_head_db'][:, :nbins] = rdb
    return sd


def pack_wlob8_any_model(
    sd,
    cfg,
    mw_by_reg=(1.0, 1.0, 1.0, 1.0),
    fp16_spatial=0,
    w15_override=None,
    temp_by_reg=None,
):
    """Pack WorldLOB8Net (or v2..v5) checkpoint tensors into (hdr[16], Wf32, Wh16)."""
    arch = str(cfg.get('arch', '')).lower()
    if not arch:
        if 'wfe.dscale' in sd and tuple(sd['wfe.dscale'].shape) == (4, NF):
            arch = 'wlob8'
        else:
            arch = 'wlob5'
    ver = int(cfg.get('fe_ver', cfg.get('ver', {'wlob8': 8, 'wlob5': 5, 'wlob4': 4, 'wlob3': 3, 'wlob2': 2}.get(arch, 8))))
    if ver == 8 and 'wfe.dscale' in sd and tuple(sd['wfe.dscale'].shape) == (NF,):
        ver = 5

    if ver < 5:
        if temp_by_reg is not None:
            raise ValueError('temp_by_reg only supported for ver in (5, 8)')
        return pack_wlob5_any_model(
            sd, cfg, mw_by_reg=mw_by_reg, fp16_spatial=fp16_spatial, w15_override=w15_override
        )

    assert ver in (5, 8), f'Unsupported version {ver}'
    d = int(cfg.get('hid', cfg.get('d', sd['rnn.inp.weight'].shape[0])))
    L = int(cfg.get('layers', sd['rnn.cw'].shape[0] if 'rnn.cw' in sd else 3))
    s_hid = int(cfg.get('s_hid', sd['spatial.bid_enc.bias'].shape[0]))
    rk_hid = int(cfg.get('rk_hid', sd['spatial.bid_rk.w_cur.bias'].shape[0]))
    inst_hid = int(cfg.get('inst_hid', sd['spatial.book0.0.bias'].shape[0] // 2))
    hz = int(cfg.get('hz', sd['r_hz_b2'].shape[1] if 'r_hz_b2' in sd else 0))

    sdim, gdim = (157, 105) if ver == 8 else (155, 95)
    K = int(sd['rnn.cw'].shape[2]) if 'rnn.cw' in sd else 0
    ctype, H_st, g100, gla_heads, gla_dk, crows, hv = _parse_cell_opts_v8(
        cfg.get('cell', 'rglru-H192-k4-c1536-g80'), sd, d
    )

    hdr = np.array(
        [
            d, H_st, L, K, s_hid, inst_hid, ctype, int(fp16_spatial),
            sdim, gdim, hz, g100, ver, rk_hid, gla_heads, gla_dk,
        ],
        dtype=np.int32,
    )

    Wf_list = []
    Wh_list = []

    def add_f(t):
        Wf_list.append(np.ascontiguousarray(t.detach().float().cpu().numpy() if torch.is_tensor(t) else t, dtype=np.float32).ravel())

    def add_h(t):
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy() if torch.is_tensor(t) else t, dtype=np.float32).ravel()
        Wh_list.append(arr.astype(np.float16).view(np.uint16))

    # 0. Routing & readout constants
    mw = np.asarray(mw_by_reg, dtype=np.float32).reshape(4)
    add_f(mw)

    w15 = sd['w15'].detach().float().cpu().numpy().reshape(4).copy()
    if w15_override is not None:
        for r in range(4):
            if w15_override[r] is not None:
                w15[r] = float(w15_override[r])
    add_f(w15)
    add_f(sd['m1r'])
    add_f(sd['m0r'])

    # 1. Spatial front-end
    assert tuple(sd['spatial.i0_Sc'].shape) == (2, sdim)
    assert tuple(sd['spatial.i1_Sc'].shape) == (2, sdim)
    add_f(sd['spatial.i0_Sc'])
    add_f(sd['spatial.i1_Sc'])
    add_f(sd['spatial.bid_enc.bias'])
    add_f(sd['spatial.ask_enc.bias'])
    add_h(sd['spatial.bid_enc.weight'])
    add_h(sd['spatial.ask_enc.weight'])

    for side in ('bid', 'ask'):
        add_f(sd[f'spatial.{side}_rk.w_prev.weight'])
        add_f(sd[f'spatial.{side}_rk.w_cur.weight'])
        add_f(sd[f'spatial.{side}_rk.w_cur.bias'])
        add_f(sd[f'spatial.{side}_rk.w_next.weight'])

    add_f(sd['spatial.book0.0.bias'])
    add_f(sd['spatial.book1.0.bias'])
    add_h(sd['spatial.book0.0.weight'])
    add_h(sd['spatial.book1.0.weight'])

    assert tuple(sd['spatial.r_glob_sc'].shape) == (4, gdim)
    add_f(sd['spatial.r_glob_sc'])

    add_f(sd['spatial.cross_proj.bias'])
    add_h(sd['spatial.cross_proj.weight'])

    w_cglu, b_cglu = _fuse_ln_linear(
        sd['spatial.cross_norm.weight'],
        sd['spatial.cross_norm.bias'],
        sd['spatial.cross_glu.0.weight'],
        sd['spatial.cross_glu.0.bias'],
    )
    add_f(b_cglu)
    add_h(w_cglu)

    add_f(sd['spatial.r_sp_g'])
    add_f(sd['spatial.r_sp_b'])

    # 2. Backbone input projection & L layers
    add_f(sd['rnn.inp.bias'])
    add_h(sd['rnn.inp.weight'])

    for l in range(L):
        add_f(sd[f'rnn.n1.{l}.weight'])
        add_f(sd[f'rnn.n1.{l}.bias'])
        if K > 0:
            add_f(sd['rnn.cw'][l].transpose(1, 0))
            add_f(sd['rnn.cb'][l])
        add_f(sd[f'rnn.cells.{l}.lin.bias'])
        add_h(sd[f'rnn.cells.{l}.lin.weight'])

        if ctype == 3:
            assert tuple(sd[f'rnn.cells.{l}.r_kf_b'].shape) == (4, H_st)
            add_f(sd[f'rnn.cells.{l}.r_kf_b'])
        elif ctype == 4:
            assert tuple(sd[f'rnn.cells.{l}.r_kf_b'].shape) == (4, gla_heads * gla_dk)
            add_f(sd[f'rnn.cells.{l}.r_kf_b'])
        elif ctype == 6:
            assert tuple(sd[f'rnn.cells.{l}.r_kf_b'].shape) == (4, gla_heads)
            add_f(sd[f'rnn.cells.{l}.r_kf_b'])

        add_f(sd[f'rnn.cells.{l}.out.bias'])
        add_h(sd[f'rnn.cells.{l}.out.weight'])

        w_mlp, b_mlp = _fuse_ln_linear(
            sd[f'rnn.n2.{l}.weight'],
            sd[f'rnn.n2.{l}.bias'],
            sd[f'rnn.mlps.{l}.0.weight'],
            sd[f'rnn.mlps.{l}.0.bias'],
        )
        add_f(b_mlp)
        add_h(w_mlp)

    # 3. Untied Readout Head + Direct Physical Hazard Tower (16-d)
    hrows = hz * 2 * NB_TOT + hz if hz > 0 else 2 * NB_TOT
    nbins = hz * 2 * NB_TOT if hz > 0 else 2 * NB_TOT

    hd_w = sd['head_norm.weight'].detach().float().cpu().numpy()[None, :]
    hd_b = sd['head_norm.bias'].detach().float().cpu().numpy()[None, :]
    r_hd_g = sd['r_hd_g'].detach().float().cpu().numpy()
    r_hd_b = sd['r_hd_b'].detach().float().cpu().numpy()
    nw_hd = r_hd_g * hd_w
    nb_hd = r_hd_g * hd_b + r_hd_b

    w_head4 = (sd['head.weight'][None, :, :] + sd['r_head_dw']).detach().float().cpu().numpy()
    b_head4 = (sd['head.bias'][None, :] + sd['r_head_db']).detach().float().cpu().numpy()
    assert w_head4.shape == (4, hrows, d) and b_head4.shape == (4, hrows)
    if temp_by_reg is not None:
        for r in range(4):
            tr = 1.0 if temp_by_reg[r] is None else float(temp_by_reg[r])
            assert tr > 0.0, f'Invalid temperature for reg {r}: {tr}'
            if abs(tr - 1.0) > 1e-7:
                w_head4[r, :nbins] /= tr
                b_head4[r, :nbins] /= tr

    add_f(nw_hd)
    add_f(nb_hd)
    add_f(b_head4)
    add_h(w_head4)

    if hz > 0:
        hz_d = 16 if ver == 8 else 12
        assert tuple(sd['hz_fc1.weight'].shape) == (32, hz_d), sd['hz_fc1.weight'].shape
        add_f(sd['hz_fc1.weight'])
        add_f(sd['hz_fc1.bias'])
        assert tuple(sd['r_hz_w2'].shape) == (4, hz, 32)
        assert tuple(sd['r_hz_b2'].shape) == (4, hz)
        add_f(sd['r_hz_w2'])
        add_f(sd['r_hz_b2'])

    Wf = np.ascontiguousarray(np.concatenate(Wf_list), dtype=np.float32)
    Wh = np.ascontiguousarray(np.concatenate(Wh_list), dtype=np.uint16)
    return hdr, Wf, Wh


class WLOB8CEngine:
    """Python wrapper around wlob8_c.c supporting ver=8..2, dscale[5,112], and skip_head."""

    def __init__(self, so_path, dscale, ft_d, ft_pnl, models_packed, um_var=3, leg_dscale=None):
        self.lib = so_path if isinstance(so_path, C.CDLL) else C.CDLL(str(so_path))
        self.lib.wlob8_step.restype = None
        if hasattr(self.lib, 'wlob8_q8_reset'):
            self.lib.wlob8_q8_reset.restype = None

        self.nm = len(models_packed)
        self.um_var = int(um_var)
        self.dscale = normalize_dscale5(dscale, leg_dscale)
        self.ft_d = np.ascontiguousarray(ft_d, dtype=np.float64)
        self.ft_pnl = np.ascontiguousarray(ft_pnl, dtype=np.float32)
        self.fe_s = np.zeros(1024, dtype=np.float64)

        self.hdr = np.ascontiguousarray(
            np.stack([np.asarray(p[0], dtype=np.int32) for p in models_packed], axis=0).ravel(),
            dtype=np.int32,
        )
        self.Wf = [np.ascontiguousarray(p[1], dtype=np.float32) for p in models_packed]
        self.Wh = [np.ascontiguousarray(p[2], dtype=np.uint16) for p in models_packed]
        self.S = []
        for h, _, _ in models_packed:
            d, H_st, L, K = int(h[0]), int(h[1]), int(h[2]), int(h[3])
            sz = max(16, L * H_st + (L * (K - 1) * d if K > 1 else 0))
            self.S.append(np.zeros(sz, dtype=np.float32))

        PF = C.POINTER(C.c_float)
        PH = C.POINTER(C.c_uint16)
        self.Wfp = (PF * self.nm)(*[w.ctypes.data_as(PF) for w in self.Wf])
        self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (PF * self.nm)(*[s.ctypes.data_as(PF) for s in self.S])
        self.dsp = self.dscale.ctypes.data_as(PF)
        self.ftdp = self.ft_d.ctypes.data_as(C.POINTER(C.c_double))
        self.ftpnlp = self.ft_pnl.ctypes.data_as(PF)
        self.fesp = self.fe_s.ctypes.data_as(C.POINTER(C.c_double))
        self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int32))
        self.xb = np.zeros(NF, dtype=np.float32)
        self.out = np.zeros(2, dtype=np.float32)
        self.xp = self.xb.ctypes.data_as(PF)
        self.op = self.out.ctypes.data_as(PF)
        self.reg = 0
        self.reset()

    def set_reg(self, r):
        self.reg = int(r)

    def reset(self):
        self.fe_s.fill(0.0)
        self.fe_s[0] = 1.0
        for s in self.S:
            s.fill(0.0)

    def step(self, x_row, skip_head=0):
        self.xb[:] = x_row
        self.lib.wlob8_step(
            self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp,
            self.fesp, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op, int(skip_head),
        )
        return self.out

    def step_warm(self, x_row):
        return self.step(x_row, skip_head=1)


def _init_perturbed_v8(cell, dscale, seed):
    from agy_exp.models_v8 import WorldLOB8Net

    torch.manual_seed(seed)
    m = WorldLOB8Net(torch.from_numpy(dscale).float(), layers=3, hid=192, cell=cell).eval()
    with torch.no_grad():
        m.r_hd_g.add_(0.15 * torch.randn_like(m.r_hd_g))
        m.r_hd_b.add_(0.05 * torch.randn_like(m.r_hd_b))
        m.r_head_dw.add_(0.03 * torch.randn_like(m.r_head_dw))
        m.r_head_db.add_(0.05 * torch.randn_like(m.r_head_db))
        for c in m.rnn.cells:
            if hasattr(c, 'r_kf_b'):
                c.r_kf_b.add_(0.25 * torch.randn_like(c.r_kf_b))
        m.w15.copy_(torch.tensor([0.55, 0.45, 0.35, 0.40]))
    cfg = {
        'arch': 'wlob8', 'ver': 8, 'hid': 192, 'layers': 3, 'cell': cell,
        's_hid': 48, 'rk_hid': 8, 'inst_hid': 128, 'um_var': 3, 'hz': 5,
    }
    return m, cfg


@torch.no_grad()
def _torch_seq_forward(m, x_np, reg):
    m.tick_r = torch.tensor([int(reg)], dtype=torch.long)
    xt = torch.from_numpy(np.ascontiguousarray(x_np[None, :, :], dtype=np.float32))
    out, _ = m(xt, None)
    return out[0, :, :2].cpu().numpy()


def _run_self_verify():
    import pyarrow.parquet as pq
    sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
    import common
    from utils import FEATURE_COLUMNS
    from agy_exp.models_v4 import WorldLOB4Net
    from agy_exp.models_v5 import WorldLOB5Net

    torch.set_num_threads(1)
    so_vnni = compile_wlob8_so('/workspace/cx/agy_exp/wlob8_c_avx2.so')
    so_no512 = compile_wlob8_so('/tmp/wlob8_c_no512.so', extra_flags=('-mno-avx512f',))
    ft_d, ft_pnl = build_fe8_tables()

    vx = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r')
    vr_all = common._ridx(len(vx))
    reg_idx = [int(np.where(vr_all == r)[0][0]) for r in range(4)]

    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
    fcols = FEATURE_COLUMNS

    rng = np.random.default_rng(2026)
    ds_v8 = (0.8 + 0.4 * rng.random((4, NF))).astype(np.float32)
    ds_leg = (0.8 + 0.4 * rng.random(NF)).astype(np.float32)

    specs = [
        ('rglru', 'rglru-H192-k4-c1536-g80', 11),
        ('gdelta', 'gdelta-H6-k8-d32-c1536-g40', 22),
    ]
    models = {}
    cfgs = {}

    print(f'=== pack_wlob8 verification (has_vnni={C.CDLL(so_vnni).wlob8_has_vnni()}) ===', flush=True)
    for tag, cell, seed in specs:
        m, cfg = _init_perturbed_v8(cell, ds_v8, seed)
        models[tag] = m
        cfgs[tag] = cfg
        sd = m.state_dict()
        for fp16_sp in (1, 0):
            pk = pack_wlob8_any_model(sd, cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=fp16_sp)
            eng = WLOB8CEngine(so_vnni, ds_v8, ft_d, ft_pnl, [pk])
            for r in range(4):
                si = reg_idx[r]
                x_fp16 = np.asarray(vx[si, :300], dtype=np.float32)
                tbl = pf.read_row_group(si, columns=fcols, use_threads=True)
                x_pq = np.column_stack([tbl[c].to_numpy() for c in fcols])[:300].astype(np.float32)

                for x_name, x_in in (('valid_x', x_fp16), ('parquet_f32', x_pq)):
                    y_py = _torch_seq_forward(m, x_in, r)
                    eng.set_reg(r)
                    eng.reset()
                    y_c = np.stack([eng.step(row).copy() for row in x_in])
                    c0 = float(np.corrcoef(y_py[99:, 0], y_c[99:, 0])[0, 1])
                    c1 = float(np.corrcoef(y_py[99:, 1], y_c[99:, 1])[0, 1])
                    diff = y_py[99:] - y_c[99:]
                    mdiff = float(np.abs(diff).max())
                    rms = float(np.sqrt(np.mean(diff * diff)))
                    assert np.isfinite(y_c).all(), (tag, fp16_sp, r, x_name)
                    if fp16_sp == 1:
                        assert c0 > 0.99995 and c1 > 0.99995, (tag, fp16_sp, r, x_name, c0, c1, mdiff)
                    else:
                        assert c0 > 0.9980 and c1 > 0.9980 and rms < 0.0040, (
                            tag, fp16_sp, r, x_name, c0, c1, rms, mdiff
                        )
                    if r == 0 or (fp16_sp == 0 and x_name == 'parquet_f32'):
                        print(f'[{tag} fp16={fp16_sp} {x_name} r={r}] corr=({c0:.6f},{c1:.6f}) rms={rms:.5f} max={mdiff:.5f}', flush=True)

            # Freeze 1500 rows across all 4 regimes on int8 path
            if fp16_sp == 0:
                for r in range(4):
                    x_act = np.asarray(vx[reg_idx[r], :300], dtype=np.float32)
                    x_frz = np.repeat(x_act[-1:], 1500, axis=0).copy()
                    x_frz[:, 109:112] = 0.0
                    x_all = np.concatenate([x_act, x_frz], axis=0)
                    eng.set_reg(r)
                    eng.reset()
                    y_all = np.stack([eng.step(row).copy() for row in x_all])
                    st_max = float(np.abs(eng.S[0]).max())
                    assert np.isfinite(y_all).all() and np.isfinite(eng.S[0]).all() and st_max < 200.0, (
                        tag, r, st_max
                    )
                    if r == 3:
                        print(f'[{tag} freeze1500 r=3] finite=True state_max={st_max:.3f}', flush=True)

        # skip_head=1, reset(), and VNNI vs AVX2 / no512 parity
        pk_q8 = pack_wlob8_any_model(sd, cfg, mw_by_reg=(1.0, 1.0, 1.0, 1.0), fp16_spatial=0)
        x_test = np.asarray(vx[reg_idx[3], :300], dtype=np.float32)
        eng_a = WLOB8CEngine(so_vnni, ds_v8, ft_d, ft_pnl, [pk_q8])
        eng_a.set_reg(3)
        eng_a.reset()
        y_full = np.stack([eng_a.step(row, 0).copy() for row in x_test])

        eng_a.reset()
        for row in x_test[:98]:
            eng_a.step(row, 1)
        y_skip = np.stack([eng_a.step(row, 0).copy() for row in x_test[98:]])
        skip_diff = float(np.abs(y_full[98:] - y_skip).max())
        assert skip_diff == 0.0, f'{tag} skip_diff={skip_diff}'

        eng_a.reset()
        y_rst = np.stack([eng_a.step(row, 0).copy() for row in x_test])
        rst_diff = float(np.abs(y_full - y_rst).max())
        assert rst_diff == 0.0, f'{tag} rst_diff={rst_diff}'

        eng_no512 = WLOB8CEngine(so_no512, ds_v8, ft_d, ft_pnl, [pk_q8])
        eng_no512.set_reg(3)
        eng_no512.reset()
        y_no512 = np.stack([eng_no512.step(row, 0).copy() for row in x_test])
        vnni_diff = float(np.abs(y_full - y_no512).max())
        assert vnni_diff == 0.0, f'{tag} vnni_diff={vnni_diff}'
        print(f'[{tag}] skip_diff={skip_diff:.1f}, rst_diff={rst_diff:.1f}, vnni_vs_avx2_diff={vnni_diff:.1f}', flush=True)

    # Trained WorldLOB5Net parity check inside wlob8_c.c across all 4 regimes
    ck5_p = '/workspace/cx/agy_exp/runs/WLOB5ST_s300.pt'
    if os.path.exists(ck5_p):
        ck5 = torch.load(ck5_p, map_location='cpu', weights_only=False)
        cfg5_t = dict(ck5['cfg'])
        c5_init = dict(cfg5_t)
        c5_init.pop('arch')
        m5_t = WorldLOB5Net(ck5['dscale'], **c5_init).eval()
        m5_t.load_state_dict(ck5['sd'], strict=True)
        pk5_t = pack_wlob8_any_model(ck5['sd'], cfg5_t, fp16_spatial=0)
        e5_t = WLOB8CEngine(so_vnni, np.asarray(ck5['dscale'], np.float32), ft_d, ft_pnl, [pk5_t])
        corrs = []
        for r in range(4):
            xr = np.asarray(vx[reg_idx[r], :300], dtype=np.float32)
            with torch.no_grad():
                m5_t.tick_r = torch.tensor([r], dtype=torch.long)
                yt = m5_t(torch.from_numpy(xr[None]), None)[0][0, :, :2].numpy()
            e5_t.set_reg(r)
            e5_t.reset()
            yc = np.stack([e5_t.step(row).copy() for row in xr])
            c0 = float(np.corrcoef(yt[99:, 0], yc[99:, 0])[0, 1])
            c1 = float(np.corrcoef(yt[99:, 1], yc[99:, 1])[0, 1])
            assert c0 > 0.9999 and c1 > 0.9999, (r, c0, c1)
            corrs.append((round(c0, 6), round(c1, 6)))
        print(f'[trained WLOB5ST_s300 q8 r=0..3] corr={corrs}', flush=True)

    # Hybrid multi-version mix test: v8 rglru + v8 gdelta + v5 rglru + v4 rglru
    torch.manual_seed(33)
    m_v5 = WorldLOB5Net(torch.from_numpy(ds_leg).float(), layers=3, hid=192, cell='rglru-H192-k4-c1536-g80').eval()
    cfg_v5 = {'arch': 'wlob5', 'ver': 5, 'hid': 192, 'layers': 3, 'cell': 'rglru-H192-k4-c1536-g80', 's_hid': 48, 'rk_hid': 8, 'inst_hid': 128, 'um_var': 3, 'hz': 5}
    torch.manual_seed(44)
    m_v4 = WorldLOB4Net(torch.from_numpy(ds_leg).float(), layers=3, hid=192, cell='rglru-H192-k4-c1536-g80', hz=5).eval()
    cfg_v4 = {'arch': 'wlob4', 'ver': 4, 'hid': 192, 'layers': 3, 'cell': 'rglru-H192-k4-c1536-g80', 's_hid': 48, 'inst_hid': 128, 'um_var': 3, 'hz': 5}

    w_mix = (0.35, 0.25, 0.20, 0.20)
    pk8_rg = pack_wlob8_any_model(models['rglru'].state_dict(), cfgs['rglru'], mw_by_reg=(w_mix[0],) * 4)
    pk8_gd = pack_wlob8_any_model(models['gdelta'].state_dict(), cfgs['gdelta'], mw_by_reg=(w_mix[1],) * 4)
    pk5_rg = pack_wlob8_any_model(m_v5.state_dict(), cfg_v5, mw_by_reg=(w_mix[2],) * 4)
    pk4_rg = pack_wlob8_any_model(m_v4.state_dict(), cfg_v4, mw_by_reg=(w_mix[3],) * 4)

    ds5 = merge_dscale5(ds_v8, ds_leg)
    eng_mix = WLOB8CEngine(so_vnni, ds5, ft_d, ft_pnl, [pk8_rg, pk8_gd, pk5_rg, pk4_rg])
    eng_s0 = WLOB8CEngine(so_vnni, ds_v8, ft_d, ft_pnl, [pk8_rg])
    eng_s1 = WLOB8CEngine(so_vnni, ds_v8, ft_d, ft_pnl, [pk8_gd])
    eng_s2 = WLOB8CEngine(so_vnni, ds_leg, ft_d, ft_pnl, [pk5_rg])
    eng_s3 = WLOB8CEngine(so_vnni, ds_leg, ft_d, ft_pnl, [pk4_rg])

    x_mix = np.asarray(vx[reg_idx[3], :250], dtype=np.float32)
    for e in (eng_mix, eng_s0, eng_s1, eng_s2, eng_s3):
        e.set_reg(3)
        e.reset()
    ym = np.stack([eng_mix.step(row).copy() for row in x_mix])
    ys = (
        np.stack([eng_s0.step(row).copy() for row in x_mix])
        + np.stack([eng_s1.step(row).copy() for row in x_mix])
        + np.stack([eng_s2.step(row).copy() for row in x_mix])
        + np.stack([eng_s3.step(row).copy() for row in x_mix])
    )
    mix_diff = float(np.abs(ym - ys).max())
    assert mix_diff < 1e-6, f'hybrid mix diff={mix_diff}'
    print(f'[hybrid v8rg+v8gd+v5+v4] max_diff_vs_sum={mix_diff:.2e}', flush=True)

    # Single-core latency benchmark
    x_bench = np.asarray(vx[reg_idx[3], :4000], dtype=np.float32)
    for b_name, pks in [
        ('wlob8_rglru_1x', [pk8_rg]),
        ('wlob8_gdelta_1x', [pk8_gd]),
        ('wlob8_rglru+gdelta_2x', [pk8_rg, pk8_gd]),
    ]:
        eb = WLOB8CEngine(so_vnni, ds5, ft_d, ft_pnl, pks)
        eb.set_reg(3)
        eb.reset()
        for row in x_bench[:200]:
            eb.step(row)
        t0 = time.perf_counter()
        eb.reset()
        for i, row in enumerate(x_bench):
            eb.step(row, skip_head=1 if i < 98 else 0)
        dt = time.perf_counter() - t0
        us_row = dt * 1e6 / len(x_bench)
        print(f'[bench {b_name}] {us_row:.2f} us/row (~{us_row * 0.9:.1f} min est on 60M judge rows)', flush=True)

    if os.path.exists('/tmp/wlob8_c_no512.so'):
        os.remove('/tmp/wlob8_c_no512.so')
    print('ALL PACK_WLOB8 TESTS PASSED!', flush=True)


if __name__ == '__main__':
    _run_self_verify()
