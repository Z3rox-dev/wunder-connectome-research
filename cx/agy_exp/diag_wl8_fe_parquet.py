"""Forensic verification of algebraic invariants on exact float32 valid.parquet vs fp16 valid_x.npy."""
import os
import sys
import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, '/workspace/cx')
sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
os.chdir('/workspace/cx')

from common import load, D, NF, L, UnmixQ
from utils import FEATURE_COLUMNS


def main():
    VX, _ = load('valid')
    UN = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    idxs = np.concatenate([np.where(RV == r)[0][:20] for r in range(4)])
    regs = RV[idxs]

    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
    x32 = np.empty((len(idxs), L, NF), np.float32)
    for j, g in enumerate(idxs):
        tbl = pf.read_row_group(int(g), columns=FEATURE_COLUMNS, use_threads=True)
        x32[j] = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS])
    x16 = np.asarray(VX[idxs], dtype=np.float32)

    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
    dd = torch.load('/workspace/cx/runs/qdp.pt', map_location='cpu', weights_only=False)
    dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)

    pq_t = dq['q'].double()
    pA0 = (dq['A0'] / dq['nw']).double()
    pA1 = (dq['A1'] / dq['nw']).double()
    tG = dq['dvG'].double()
    tQ = dq['dvQ'].double()
    dG = dd['q'].double()
    dQ = dd['Q'].double()
    v_sl = torch.exp(dv['L'].double())
    v_cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(v_sl, 1)], 1)[:, :-1]
    vA = dv['A'].double()

    def gk(z, tab):
        pc = torch.special.ndtr(z) * 99.0
        j = pc.floor().clamp(0, 98).long()
        g0 = torch.gather(tab, 2, j)
        return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)

    def gq(z, sl, cum):
        pc = torch.special.ndtr(z) * 99.0
        j = pc.floor().clamp(0, 98).long()
        return torch.gather(cum, 2, j) + (pc - j) * torch.gather(sl, 2, j)

    tr_b = torch.from_numpy(regs).long()
    pt = pq_t[tr_b][:, None, :].expand(-1, L, -1)
    tt = tG[tr_b][:, None, :].expand(-1, L, -1)
    dt = dG[tr_b][:, None, :].expand(-1, L, -1)
    sl = v_sl[tr_b][:, None, :].expand(-1, L, -1)
    cum = v_cum[tr_b][:, None, :].expand(-1, L, -1)

    t32 = torch.from_numpy(x32).double()
    t16 = torch.from_numpy(x16).double()

    print('=== 1. TRADE SENTINEL & DEADZONE CHECK (80 valid seqs, float32 vs fp16) ===')
    for label, td in [('float32_parquet', t32), ('fp16_train', t16)]:
        for ik, lo, has_a5 in [(0, 0, True), (1, 52, False)]:
            dv_raw = gk(td[..., lo + 48:lo + 52], tt) @ tQ
            dp_raw = gk(td[..., lo + 44:lo + 48], dt) @ dQ
            buy1 = dv_raw[..., 0]
            sell1 = dv_raw[..., 2]
            btot = (dv_raw[..., 0] + dv_raw[..., 1])
            stot = (dv_raw[..., 2] + dv_raw[..., 3])
            if has_a5:
                no_tr = (td[..., 109] >= -5.0)
                print(f'  [{label}] i0 (a5>=-5, no-trade rows): '
                      f'max|dv|={dv_raw[no_tr].abs().max().item():.5f}, '
                      f'max|dp|={dp_raw[no_tr].abs().max().item():.5f}, '
                      f'frac(buy1>0)={float((buy1[no_tr] > 0).float().mean()):.5f}, '
                      f'frac(buy1>0.5)={float((buy1[no_tr] > 0.5).float().mean()):.5f}, '
                      f'frac(btot>0.5)={float((btot[no_tr] > 0.5).float().mean()):.5f}')
                tr = ~no_tr
                pos_b = buy1[tr][buy1[tr] > 1e-4]
                pos_s = sell1[tr][sell1[tr] > 1e-4]
                print(f'  [{label}] i0 (a5<-5, active trade rows): '
                      f'min_pos(buy1)={pos_b.min().item():.4f} (frac in (0,0.5): {((pos_b < 0.5).float().mean().item()):.5f}), '
                      f'min_pos(sell1)={pos_s.min().item():.4f} (frac in (0,0.5): {((pos_s < 0.5).float().mean().item()):.5f})')
            else:
                for r in range(4):
                    m = (regs == r)
                    raw_pos = ((buy1[m] > 0) | (sell1[m] > 0)).float().mean().item()
                    dz_pos = ((buy1[m] > 0.5) | (sell1[m] > 0.5)).float().mean().item()
                    bt_pos = ((btot[m] > 0.5) | (stot[m] > 0.5)).float().mean().item()
                    print(f'  [{label}] i1 r{r}: frac(dv1>0)={raw_pos:.5f}, frac(dv1>0.5)={dz_pos:.5f}, frac(tot>0.5)={bt_pos:.5f}')

    print('\n=== 2. ECHO & RING DRIFT CHECK (eb_r, ea_r vs a6 sentinel) ===')
    for label, td in [('float32_parquet', t32), ('fp16_train', t16)]:
        mb = gk(td[..., 0:11], pt) @ pA0.T
        ma = gk(td[..., 11:22], pt) @ pA1.T
        eb_r = mb[..., 0].round()
        ea_r = ma[..., 0].round()
        e_int = torch.trunc(0.5 * (eb_r + ea_r))
        e_int[:, 0] = 0
        ev_q0 = (td[..., 110] < -5.0)
        # Check where e_int != 0 or eb_r != ea_r
        no_q0 = ~ev_q0.clone()
        no_q0[:, 0] = False
        print(f'  [{label}] t>0 & a6>=-5: frac(e_int!=0)={float((e_int[no_q0] != 0).float().mean()):.6f}, '
              f'frac(|eb_r|>0.5)={float((eb_r[no_q0].abs() > 0.5).float().mean()):.6f}, '
              f'frac(eb_r!=ea_r)={float((eb_r != ea_r).float().mean()):.5f}')
        print(f'  [{label}] t>0 & a6<-5:  frac(e_int!=0)={float((e_int[ev_q0] != 0).float().mean()):.5f}, '
              f'frac(eb_r!=ea_r)={float((eb_r[ev_q0] != ea_r[ev_q0]).float().mean()):.5f}')
        if label == 'float32_parquet':
            m0_32 = torch.cumsum(e_int.long(), dim=1) & 63
            e32_raw = e_int
        else:
            m0_16_raw = torch.cumsum(e_int.long(), dim=1) & 63
            e_gated = torch.where(ev_q0, e_int, torch.zeros_like(e_int))
            e_gated[:, 0] = 0
            m0_16_gat = torch.cumsum(e_gated.long(), dim=1) & 63
            for r in range(4):
                m = (regs == r)
                seq_diff_raw = (m0_16_raw[m] != m0_32[m]).any(dim=1).float().mean().item()
                row_diff_raw = (m0_16_raw[m] != m0_32[m]).float().mean().item()
                seq_diff_gat = (m0_16_gat[m] != m0_32[m]).any(dim=1).float().mean().item()
                row_diff_gat = (m0_16_gat[m] != m0_32[m]).float().mean().item()
                print(f'  Ring mismatch r{r}: RAW seq_fail={seq_diff_raw:.3f} row_diff={row_diff_raw:.5f} | '
                      f'GATED(a6<-5) seq_fail={seq_diff_gat:.3f} row_diff={row_diff_gat:.5f}')

    print('\n=== 3. UNMIXQ DOMINANT SOURCE ECHO INDEX & FP16 vs FP32 ===')
    for bi, (lo, hi) in enumerate([(22, 33), (33, 44), (74, 85), (85, 96)]):
        A = vA[bi]
        n32 = gq(t32[:, 1:, lo:hi], sl[:, 1:], cum[:, 1:]) @ A
        np32 = gq(t32[:, :-1, lo:hi], sl[:, :-1], cum[:, :-1]) @ A
        d32 = (n32 - np32).abs()
        am32 = d32.argmax(-1)
        mx32 = d32.max(-1)[0]
        chg32 = mx32 > 0.5
        n16 = gq(t16[:, 1:, lo:hi], sl[:, 1:], cum[:, 1:]) @ A
        np16 = gq(t16[:, :-1, lo:hi], sl[:, :-1], cum[:, :-1]) @ A
        d16 = (n16 - np16).abs()
        am16 = d16.argmax(-1)
        # Count fraction each col 0..10 wins when changed
        fr_echo32 = float((am32[chg32] == 0).float().mean()) if chg32.any() else 0.0
        agree_all = float((am16[chg32] == am32[chg32]).float().mean()) if chg32.any() else 1.0
        am32_no0 = d32[..., 1:].argmax(-1) + 1
        am16_no0 = d16[..., 1:].argmax(-1) + 1
        chg_no0 = d32[..., 1:].max(-1)[0] > 0.5
        agree_no0 = float((am16_no0[chg_no0] == am32_no0[chg_no0]).float().mean()) if chg_no0.any() else 1.0
        print(f'  Block {bi} ({lo}:{hi}): fp32 echo(col0)_wins_argmax={fr_echo32:.3f}, '
              f'fp16==fp32(all)={agree_all:.4f}, fp16==fp32(excl col0)={agree_no0:.4f}')

    print('\n=== 4. PER-REGIME DSCALE CLIPPING SATURATION TEST ===')
    TX, _ = load('train')
    tu = np.load(D + 'train_unit.npy')
    TR = np.argmin(np.abs(tu[:, None] - UN[None]), 1)
    # Build mirror permutation MIRP for symmetrizing dscale
    mirp = np.arange(NF)
    for a, b in [(0, 11), (52, 63), (22, 33), (74, 85)]:
        for k in range(11):
            mirp[a + k], mirp[b + k] = b + k, a + k
    for a, b in [(44, 46), (48, 50), (96, 98), (100, 102)]:
        for k in range(2):
            mirp[a + k], mirp[b + k] = b + k, a + k

    # Global dscale used in train_wlob5.py
    dstd_g = np.diff(np.asarray(TX[:64], np.float32), axis=1).reshape(-1, NF).std(0)
    ds_glob = 1.0 / np.maximum(dstd_g, 1e-3)
    ds_reg = np.zeros((4, NF), np.float32)
    for r in range(4):
        idx_r = np.where(TR == r)[0][:128]
        df_r = np.diff(np.asarray(TX[idx_r], np.float32), axis=1).reshape(-1, NF)
        sd_r = df_r.std(0)
        # Symmetrize across Bid/Ask mirror pairs
        sd_sym = 0.5 * (sd_r + sd_r[mirp])
        # Keep global scale where sd_sym tiny to avoid amplifying static columns
        ds_reg[r] = 1.0 / np.maximum(sd_sym, 1e-3)

    d32_v = np.diff(x32, axis=1)
    d16_v = np.diff(x16, axis=1)
    for r in range(4):
        m = (regs == r)
        sat_glob = (np.abs(d32_v[m] * ds_glob) >= 5.0).mean(axis=(0, 1))
        sat_reg = (np.abs(d32_v[m] * ds_reg[r]) >= 5.0).mean(axis=(0, 1))
        nz_cols = sat_glob > 0.01
        rms_diff_glob = np.sqrt(np.mean((np.clip(d32_v[m] * ds_glob, -5, 5) - np.clip(d16_v[m] * ds_glob, -5, 5)) ** 2))
        rms_diff_reg = np.sqrt(np.mean((np.clip(d32_v[m] * ds_reg[r], -5, 5) - np.clip(d16_v[m] * ds_reg[r], -5, 5)) ** 2))
        print(f'  r{r}: cols_sat>1%(glob)={int(nz_cols.sum())} (max={sat_glob.max():.3f}), '
              f'cols_sat>1%(reg)={int((sat_reg > 0.01).sum())} (max={sat_reg.max():.3f}) | '
              f'fp16-fp32 diff rms: glob={rms_diff_glob:.4f}, reg={rms_diff_reg:.4f}')


if __name__ == '__main__':
    main()
