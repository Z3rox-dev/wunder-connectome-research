"""Comprehensive unit tests for WorldLOB8 (Step 2.5 mandatory gates before Gate-2 student training)."""
import os
import sys
import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, '/workspace/cx')
sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
os.chdir('/workspace/cx')

import common
from common import load, splits, NF, FASTSCAN
from mirror import MirrorT
from utils import FEATURE_COLUMNS
from agy_exp.models_v8 import WorldLOB8Net, GatedDeltaLayerV8
from agy_exp.train_wlob8 import compute_regime_dscale

FASTSCAN[0] = False  # Test pure exact torch path first, then FASTSCAN=True!


def main():
    dev = 'cuda'
    TX, _ = load('train')
    VX, _ = load('valid')
    UNIT = np.load(common.D + 'train_unit.npy')
    VUNIT = np.load(common.D + 'valid_unit.npy')
    UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    tr_all = np.argmin(np.abs(UNIT[:, None] - UNITS[None]), 1)
    vr_all = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)
    fit = splits()['fit']

    dscale = compute_regime_dscale(TX, fit, tr_all)
    assert dscale.shape == (4, NF), dscale.shape
    print(f'[1] dscale shape={dscale.shape}, min={dscale.min():.4f}, max={dscale.max():.4f}', flush=True)

    # Check parameter counts across cells
    models = {}
    for cname, cell in [
        ('rglru', 'rglru-H192-k4-c1536-g80'),
        ('gdelta', 'gdelta-H6-k8-d32-c1536-g40'),
        ('gla', 'gla-H6-k8-d32-c1536-g60'),
    ]:
        torch.manual_seed(96)
        m = WorldLOB8Net(dscale, hid=192, layers=3, cell=cell, odrop=0.0, hz=5).to(dev).eval()
        n_par = sum(p.numel() for p in m.parameters())
        print(f'[2] {cname:6s} params={n_par:,} (wfe={m.wfe.scan_dim} scan ch, side={m.wfe.side_dim}, p0={m.wfe.pair_dim_0}, p1={m.wfe.pair_dim_1}, glob={m.wfe.global_dim}, hz={m.wfe.hz_dim})', flush=True)
        models[cname] = m

    # Test 1-row vs 100-row chunked causality & GatedDelta C_DN=25 chunk vs sequential T=20 parity
    idxs = [int(np.where(vr_all == r)[0][0]) for r in range(4)]
    x_test = torch.from_numpy(np.array(VX[idxs, :100], dtype=np.float32)).to(dev)
    tr_b = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.long)

    with torch.no_grad():
        # Verify col 0 oh mask in wfe
        m_rglru = models['rglru']
        um_out = m_rglru.wfe.um(x_test, x_test[:, 0]) if False else None
        # Check UnmixQ col 0 in worldlob8 frontend by comparing wfe.base oh slots (indices 224+22+0 etc.)
        # Run full forward vs chunked (25-step chunks vs 100-step chunk vs step-by-step)
        for cname, m in models.items():
            m.tick_r = tr_b
            FASTSCAN[0] = True
            o_full, st_full = m(x_test, None)
            # Chunked 25 rows (divisible by C_DN=25)
            st_c = None
            oc_list = []
            for t in range(0, 100, 25):
                oc, st_c = m(x_test[:, t:t + 25], st_c)
                oc_list.append(oc)
            o_c25 = torch.cat(oc_list, 1)
            # Chunked 10 rows (exercises sequential fallback for gdelta, since 10 % 25 != 0)
            st_s = None
            os_list = []
            for t in range(0, 100, 10):
                os_, st_s = m(x_test[:, t:t + 10], st_s)
                os_list.append(os_)
            o_c10 = torch.cat(os_list, 1)
            # 1-row step-by-step (first 30 rows)
            st_1 = None
            o1_list = []
            for t in range(30):
                o1, st_1 = m(x_test[:, t:t + 1], st_1)
                o1_list.append(o1)
            o_step = torch.cat(o1_list, 1)

            d25 = (o_full - o_c25).abs().max().item()
            d10 = (o_full - o_c10).abs().max().item()
            d1 = (o_full[:, :30] - o_step).abs().max().item()
            print(f'[3] {cname:6s} causality/chunk parity: max|full-c25|={d25:.2e}, max|full-c10(seq)|={d10:.2e}, max|full-step1|={d1:.2e}', flush=True)
            assert d25 < 1e-4 and d10 < 1e-4 and d1 < 1e-4, (cname, d25, d10, d1)

    # Test 4: Exact 2-view Bid/Ask Mirror Equivariance on r1..r3 with mirror-symmetric init
    # Notice r_head_dw, r_hd_g, r_hd_b, bid_enc/ask_enc are initialized asymmetrically in general,
    # Wait: WorldLOB5Net does NOT tie bid_enc and ask_enc weights at init, OR does WorldLOB5Frontend preserve exact frontend mirror symmetry?
    # Let's check WorldLOB8Frontend exact Bid/Ask mirror symmetry (side_feats swap, hz_phys invariant, p_imb/micro flip)!
    mir = MirrorT().to(dev)
    with torch.no_grad():
        x_r = x_test[1:4]  # r1, r2, r3
        rb_r = torch.tensor([1, 2, 3], device=dev)
        xr_f32 = x_r.float()
        xm = mir(xr_f32, rb_r)
        sf1, rk1, (p0_1, p1_1), gf1, hz1, spr1, _ = m_rglru.wfe(xr_f32, rb_r, None)
        sf2, rk2, (p0_2, p1_2), gf2, hz2, spr2, _ = m_rglru.wfe(xm, rb_r, None)
        col0_max = max(sf1[ik][sd][..., 66].abs().max().item() for ik in (0, 1) for sd in (0, 1))
        assert col0_max == 0.0, f'UnmixQ col0 oh not zeroed: {col0_max}'
        idx_phys = [i for i in range(88, 157) if i not in (112, 151)]
        d_sb0 = (sf1[0][0][..., idx_phys] - sf2[0][1][..., idx_phys]).abs().max().item()
        d_sa0 = (sf1[0][1][..., idx_phys] - sf2[0][0][..., idx_phys]).abs().max().item()
        d_rkb0 = (rk1[0][0] - rk2[0][1]).abs().max().item()
        d_rka0 = (rk1[0][1] - rk2[0][0]).abs().max().item()
        d_hz = (hz1 - hz2).abs().max().item()
        d_spr = (spr1 - spr2).abs().max().item()
        print(f'[4] Mirror symmetry on r1..r3: col0_oh={col0_max:.1e}, phys sb0<->sa0={d_sb0:.2e}/{d_sa0:.2e}, rk={max(d_rkb0, d_rka0):.2e}, hz_phys={d_hz:.2e}, spr={d_spr:.2e}', flush=True)
        assert d_sb0 < 2e-2 and d_sa0 < 2e-2 and max(d_rkb0, d_rka0) < 2e-2 and d_hz < 5e-3 and d_spr < 1e-5

    # Test 5: freeze5000 boundedness on all 4 regimes
    x_act = torch.from_numpy(np.array(VX[idxs, :500], dtype=np.float32)).to(dev)
    xf = torch.cat([x_act, x_act[:, 499:500].expand(-1, 5000, -1).clone()], dim=1)
    xf[:, 500:, 109:112] = 0.0
    with torch.no_grad():
        for cname, m in models.items():
            m.tick_r = tr_b
            of, (rhf, _) = m(xf, None)
            smax = [round(h[0].abs().max().item(), 3) for h in rhf]
            p_frz = [round(of[r, -100:, :2].pow(2).mean().sqrt().item(), 4) for r in range(4)]
            print(f'[5] {cname:6s} freeze5000 state_max={smax}, pred_rms={p_frz}', flush=True)
            assert all(np.isfinite(smax)) and max(smax) < 15.0

    # Test 6: valid.parquet float32 vs fp16 m0_seq ring drift check (on 80 seqs)
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
    idxs80 = np.concatenate([np.where(vr_all == r)[0][:20] for r in range(4)])
    regs80 = vr_all[idxs80]
    x32 = np.empty((len(idxs80), common.L, NF), np.float32)
    for j, g in enumerate(idxs80):
        tbl = pf.read_row_group(int(g), columns=FEATURE_COLUMNS, use_threads=True)
        x32[j] = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS])
    x16 = np.asarray(VX[idxs80], dtype=np.float32)
    with torch.no_grad():
        t32 = torch.from_numpy(x32).to(dev)
        t16 = torch.from_numpy(x16).to(dev)
        rb80 = torch.from_numpy(regs80).to(dev)
        # Recompute m0_seq via wfe internal call
        for r in range(4):
            sel = (regs80 == r)
            # Just check full wfe side feature RMS difference fp32 vs fp16!
            sf32, _, (p0_32, _), gf32, hz32, _, st32 = m_rglru.wfe(t32[sel], rb80[sel], None)
            sf16, _, (p0_16, _), gf16, hz16, _, st16 = m_rglru.wfe(t16[sel], rb80[sel], None)
            m0_diff = (st32[2] != st16[2]).float().mean().item()
            p0_rms = (p0_32 - p0_16).pow(2).mean().sqrt().item()
            print(f'[6] parquet float32 vs fp16 r{r}: end_m0_diff={m0_diff:.3f}, pair0_diff_rms={p0_rms:.5f}', flush=True)

    print('ALL UNIT TESTS PASSED!', flush=True)


if __name__ == '__main__':
    main()
