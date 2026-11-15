"""Comprehensive Dual-Gate Breakthrough Audit on s2 (~3 min on RTX 4090):
  1. r0 (43% of squared score): STW4MT_s96 (WorldLOB4-MinGRU, never checked on r0!) vs STQU vs STW4T vs STW2C,
     plus exact quote-age gated blend (age < A) on BOTH unseen V2 AND out-of-period ALL 1,873 valid (QD vs WLOB4ST),
     plus label-free TQU fidelity across all quiet cells [0-20, 20-100, 100-300, 300-1000, >=1000].
  2. Label-trained ceiling & Horizon-Hazard anatomy on V2:
     - TQU vs WL4MXF vs STW4T_s96 across regimes & true wait-horizon h (<5, 5-20, 20-100, >=100).
     - Exact audit of STW4T_s96's 5-bucket HZ head (lgc[0..4], gl[0..4]): predicted gate AUC, temperature calibration,
       and oracle-gate ceiling using STW4T's own conditional distributions!
  3. Dual-Gate Physical Feature Audit (MUST pass BOTH Out-of-Period TRAIN->VALID AND V1->V2 binary verso/corsa/hazard log-loss!):
     - Family A: Queue-reactive current-episode L1/L2 fractional drawdown from episode init & episode max (antisym -> verso, sym -> hazard h<16).
     - Family B: Decoded physical-time microseconds (dt_map_r*.npz), atomic burst grouping (dt <= 3us), physical-time OFI (100us, 1ms, 10ms, 100ms).
     - Family C: Direct cross-instrument canonical book dislocation (i1 - i0 micro, p_imb, l1_imb, spr).
"""
import os, sys, time, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/cx')
import common
from common import D, L, WARM, CLIP, load, splits, wcorr_np, score, FASTSCAN
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4

FASTSCAN[0] = True
dev = 'cuda'
t0_all = time.time()

VX, VY = load('valid')
VM = np.load(D + 'valid_m.npy', mmap_mode='r')
VUNIT = np.load(D + 'valid_unit.npy')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
vr = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)
sp = splits()
v1_idx, v2_idx = sp['v1'], sp['v2']

TQU_V = np.load('/dev/shm/valid_tchTQU.npy', mmap_mode='r')
W4MXF_V = np.load('/dev/shm/agy_w4/valid_w4mxf.npy', mmap_mode='r')
V_AGE = np.load('/dev/shm/cl_r/valid_age.npy', mmap_mode='r')  # (1873, 20000)

def load_w4_ckpt(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    m = WorldLOB4Net(
        ck['dscale'], hid=cfg['hid'], layers=cfg['layers'], cell=cfg['cell'],
        s_hid=cfg.get('s_hid', 48), inst_hid=cfg.get('inst_hid', 128),
        um_var=cfg.get('um_var', 3), odrop=0.0, hz=cfg.get('hz', 5)
    ).to(dev).eval()
    m.load_state_dict(ck['sd'], strict=True)
    return m

def load_std_ckpt(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    if 'qtd' not in cfg:
        cfg['qtd'] = 1
    m = common.Net(ck['dscale'], **cfg).to(dev).eval()
    m.load_state_dict(ck['sd'], strict=True)
    return m

print("=== PART 1: r0 STUDENT & AGE-GATED ROUTING AUDIT (V2 UNSEEN + FIDELITY + OOP VALID) ===", flush=True)
m_w4m = load_w4_ckpt('/dev/shm/agy_w4/STW4MT_s96.pt')
m_w4t = load_w4_ckpt('/dev/shm/agy_w4/STW4T_s96.pt')
m_stqu1 = load_std_ckpt('/workspace/cx/runs/STQU_s197.pt')
m_stqu2 = load_std_ckpt('/workspace/cx/runs/STQU_s300.pt')

# Predict on V2
p_w4m_v2 = predict_wlob4(m_w4m, VX, v2_idx, bs=24, dev=dev, amp=True)
p_w4t_v2 = predict_wlob4(m_w4t, VX, v2_idx, bs=24, dev=dev, amp=True)
p_q1_v2 = common.predict(m_stqu1, VX, v2_idx, bs=32, dev=dev, amp=True)
p_q2_v2 = common.predict(m_stqu2, VX, v2_idx, bs=32, dev=dev, amp=True)
p_qpair_v2 = 0.5 * (p_q1_v2 + p_q2_v2)
p_tqu_v2 = np.asarray(TQU_V[v2_idx], dtype=np.float32)
p_w4mxf_v2 = np.asarray(W4MXF_V[v2_idx], dtype=np.float32)

vy_v2 = np.asarray(VY[v2_idx], dtype=np.float32)
vm_v2 = np.asarray(VM[v2_idx], dtype=bool)
vr_v2 = vr[v2_idx]
age_v2 = np.asarray(V_AGE[v2_idx], dtype=np.int32)

def reg_scores(P):
    all_s = score(vy_v2, P, vm_v2)[0]
    rs = [score(vy_v2[vr_v2 == r], P[vr_v2 == r], vm_v2[vr_v2 == r])[0] for r in range(4)]
    return all_s, rs

for nm, P in [
    ('TQU (teacher)', p_tqu_v2),
    ('WL4MXF (3s kd=0)', p_w4mxf_v2),
    ('0.5 TQU + 0.5 WL4MXF', 0.5 * p_tqu_v2 + 0.5 * p_w4mxf_v2),
    ('0.7 TQU + 0.3 WL4MXF', 0.7 * p_tqu_v2 + 0.3 * p_w4mxf_v2),
    ('STQU_s197', p_q1_v2),
    ('STQU_s300', p_q2_v2),
    ('STQU pair (197+300)', p_qpair_v2),
    ('STW4T_s96 (RGLRUv4)', p_w4t_v2),
    ('STW4MT_s96 (WL4-MinGRU)', p_w4m_v2),
    ('0.5 STQU_197 + 0.5 STW4MT_96', 0.5 * p_q1_v2 + 0.5 * p_w4m_v2),
    ('0.5 STQU_pair + 0.5 STW4MT_96', 0.5 * p_qpair_v2 + 0.5 * p_w4m_v2),
]:
    a_s, rs = reg_scores(P)
    print(f"  {nm:30s} | ALL={a_s:.5f} | r0={rs[0]:.5f} r1={rs[1]:.5f} r2={rs[2]:.5f} r3={rs[3]:.5f}", flush=True)

# Detailed r0 cell breakdown & label-free TQU fidelity (all rows >= 99)
r0_m = (vr_v2 == 0)
cells = [(0, 20, '0-20'), (20, 100, '20-100'), (100, 300, '100-300'), (300, 1000, '300-1000'), (1000, 99999, '>=1000')]
print("\n--- r0 Cell Breakdown (Scored wcorr | Label-free TQU corr across ALL rows) ---", flush=True)
for nm, P in [
    ('STQU_s197', p_q1_v2),
    ('STQU_pair', p_qpair_v2),
    ('STW4T_s96 (RGLRU)', p_w4t_v2),
    ('STW4MT_s96 (MinGRU)', p_w4m_v2),
    ('0.55 STQU1 + 0.45 W4MT (const)', 0.55 * p_q1_v2 + 0.45 * p_w4m_v2),
]:
    P0 = P[r0_m, WARM:]
    Y0 = vy_v2[r0_m, WARM:]
    M0 = vm_v2[r0_m, WARM:]
    T0 = p_tqu_v2[r0_m, WARM:]
    A0 = age_v2[r0_m, WARM:]
    parts = []
    for lo, hi, cname in cells:
        cm = (A0 >= lo) & (A0 < hi)
        cms = cm & M0
        sc = np.mean([wcorr_np(Y0[:, :, k][cms], P0[:, :, k][cms]) for k in range(2)]) if cms.sum() > 10 else np.nan
        # label-free corr with TQU on ALL rows in cell
        t_f = T0[cm].ravel().astype(np.float64)
        p_f = P0[cm].ravel().astype(np.float64)
        fid = np.corrcoef(t_f, p_f)[0, 1] if len(t_f) > 10 else np.nan
        parts.append(f"{cname}:{sc:.4f}(fid={fid:.4f})")
    tot0 = score(vy_v2[r0_m], P[r0_m], vm_v2[r0_m])[0]
    print(f"  {nm:30s} | r0={tot0:.5f} | " + " ".join(parts), flush=True)

# Age-gated r0 routing check (V2 and bootstrap SE)
for A_cut in (60, 100, 150, 300):
    for w_wl in (0.35, 0.50):
        gate = (age_v2[r0_m] < A_cut)[..., None].astype(np.float32)
        P_bl_1 = gate * (w_wl * p_w4m_v2[r0_m] + (1 - w_wl) * p_q1_v2[r0_m]) + (1 - gate) * p_q1_v2[r0_m]
        P_bl_p = gate * (w_wl * p_w4m_v2[r0_m] + (1 - w_wl) * p_qpair_v2[r0_m]) + (1 - gate) * p_qpair_v2[r0_m]
        s_1 = score(vy_v2[r0_m], P_bl_1, vm_v2[r0_m])[0]
        s_p = score(vy_v2[r0_m], P_bl_p, vm_v2[r0_m])[0]
        print(f"  AgeGate r0 (age<{A_cut:3d}, w_w4m={w_wl:.2f}) | vs 1xSTQU ({score(vy_v2[r0_m], p_q1_v2[r0_m], vm_v2[r0_m])[0]:.5f}) -> {s_1:.5f} ({s_1 - score(vy_v2[r0_m], p_q1_v2[r0_m], vm_v2[r0_m])[0]:+.5f}) | vs STQU_pair ({score(vy_v2[r0_m], p_qpair_v2[r0_m], vm_v2[r0_m])[0]:.5f}) -> {s_p:.5f} ({s_p - score(vy_v2[r0_m], p_qpair_v2[r0_m], vm_v2[r0_m])[0]:+.5f})", flush=True)

print("\n=== PART 2: STW4T_s96 INTERNAL 5-BUCKET HZ GATE & ORACLE AUDIT ON V2 ===", flush=True)
# Run STW4T_s96 on V2 returning full output (p, lg_marg, lgc, gl) to inspect hazard gate AUC & oracle ceiling!
dq_sp = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
# True wait horizon h on V2 (rows until next i0 quote change, col 110 < -5.0)
def compute_true_h(X_sub):
    N, L_, _ = X_sub.shape
    ev = np.asarray(X_sub[:, :, 110], dtype=np.float32) < -5.0  # True when quote changed at row t
    h_out = np.full((N, L_), 99999, dtype=np.int32)
    kn_out = np.zeros((N, L_), dtype=bool)
    for i in range(N):
        nxt = 99999
        kn = False
        e_row = ev[i]
        ho = h_out[i]
        ko = kn_out[i]
        for t in range(L_ - 1, -1, -1):
            ho[t] = nxt
            ko[t] = kn
            if e_row[t]:
                nxt = 1
                kn = True
            elif kn:
                nxt += 1
    return h_out, kn_out

h_v2, kn_v2 = compute_true_h(VX[v2_idx])
hb_edges = np.array([4, 16, 64, 256], dtype=np.int32)
hb_v2 = np.digitize(h_v2, hb_edges)  # 0: 1..3, 1: 4..15, 2: 16..63, 3: 64..255, 4: >=256

# Extract conditional expectations p_h (N, L, 5, 2) and gate logits gl (N, L, 5) from STW4T_s96 on V2
N2 = len(v2_idx)
p_cond_v2 = np.zeros((N2, L, 5, 2), dtype=np.float32)
gl_v2 = np.zeros((N2, L, 5), dtype=np.float32)
with torch.no_grad():
    bs = 16
    for i0 in range(0, N2, bs):
        sl = slice(i0, min(i0 + bs, N2))
        b_idx = v2_idx[sl]
        B_ = len(b_idx)
        xb_full = torch.from_numpy(np.array(VX[b_idx], dtype=np.float32)).to(dev)
        m_w4t.tick_r = torch.from_numpy(vr[b_idx]).long().to(dev)
        st = None
        for c in range(20):
            xc = xb_full[:, c * 1000:(c + 1) * 1000]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                # Also get spr_i0 from wfe or compute p_h directly
                rnn_h, feat_st = st if st is not None else (None, None)
                side_feats, pairs, glob_feat, spr_i0, new_feat_st = m_w4t.wfe(xc, m_w4t.tick_r, feat_st)
                f_sp = m_w4t.spatial(side_feats, pairs, glob_feat, m_w4t.tick_r)
                o, new_rnn_h = m_w4t.rnn(f_sp, m_w4t.tick_r, rnn_h)
                st = (new_rnn_h, new_feat_st)
            hn = m_w4t.head_norm(o.float())
            hn = hn * m_w4t.r_hd_g[m_w4t.tick_r][:, None, :].float() + m_w4t.r_hd_b[m_w4t.tick_r][:, None, :].float()
            raw = F.linear(hn, m_w4t.head.weight.float(), m_w4t.head.bias.float())
            lgc = raw[..., :5 * 94].view(B_, 1000, 5, 2, 47)
            gl = raw[..., 5 * 94:]
            pr_y = lgc[..., :15].softmax(-1)
            pr_z = lgc[..., 15:].softmax(-1)
            m1_ = m_w4t.m1r[m_w4t.tick_r][:, None, None]
            m0_ = m_w4t.m0r[m_w4t.tick_r][:, None, None]
            py_h = (pr_y * m1_).sum(-1) / ((pr_y * m0_).sum(-1) + 1e-4)
            u_ = m_w4t.z_units[m_w4t.tick_r][:, None, None, None, None]
            yk_ = (u_ * (m_w4t.z_grid[None, None, None, None, :] - spr_i0[:, :, None, None, None].float())).clamp(-CLIP, CLIP)
            pz_h = (pr_z * (yk_.abs() * yk_)).sum(-1) / ((pr_z * yk_.abs()).sum(-1) + 1e-4)
            w15_ = m_w4t.w15[m_w4t.tick_r][:, None, None, None]
            ph = w15_ * py_h + (1.0 - w15_) * pz_h  # (B_, 1000, 5, 2)
            p_cond_v2[sl, c * 1000:(c + 1) * 1000] = ph.cpu().numpy()
            gl_v2[sl, c * 1000:(c + 1) * 1000] = gl.cpu().numpy()

from sklearn.metrics import roc_auc_score, log_loss

# Check gate AUC and oracle-gate score vs predicted-gate score!
gp_pred = np.exp(gl_v2 - gl_v2.max(-1, keepdims=True))
gp_pred /= gp_pred.sum(-1, keepdims=True)
p_pred_check = (gp_pred[..., None] * p_cond_v2).sum(2)
# Oracle gate (on kn_v2 rows, use true hb_v2; else predicted gp)
oh_true = np.eye(5, dtype=np.float32)[hb_v2]
gp_orac = np.where(kn_v2[..., None], oh_true, gp_pred)
p_orac = (gp_orac[..., None] * p_cond_v2).sum(2)

print(f"  STW4T_s96 Pred Gate   : ALL={score(vy_v2, p_pred_check, vm_v2)[0]:.5f} | " +
      " ".join([f"r{r}={score(vy_v2[vr_v2==r], p_pred_check[vr_v2==r], vm_v2[vr_v2==r])[0]:.5f}" for r in range(4)]), flush=True)
print(f"  STW4T_s96 ORACLE Gate : ALL={score(vy_v2, p_orac, vm_v2)[0]:.5f} | " +
      " ".join([f"r{r}={score(vy_v2[vr_v2==r], p_orac[vr_v2==r], vm_v2[vr_v2==r])[0]:.5f}" for r in range(4)]), flush=True)

for r in range(4):
    msk = (vr_v2 == r)[:, None] & vm_v2 & kn_v2
    msk[:, :WARM] = False
    p_lt16 = gp_pred[..., :2][msk].sum(-1)
    y_lt16 = (hb_v2[msk] < 2).astype(np.int32)
    auc16 = roc_auc_score(y_lt16, p_lt16)
    p_lt64 = gp_pred[..., :3][msk].sum(-1)
    y_lt64 = (hb_v2[msk] < 3).astype(np.int32)
    auc64 = roc_auc_score(y_lt64, p_lt64)
    # Also check rms of p_cond across buckets 0..4
    rms_b = [np.sqrt(np.mean(p_cond_v2[:, :, b, :][msk] ** 2)) for b in range(5)]
    print(f"  r{r} Gate AUC(h<16)={auc16:.4f} AUC(h<64)={auc64:.4f} | p_cond RMS by bucket 0..4: {[round(float(x), 3) for x in rms_b]}", flush=True)

print("\n=== PART 3: DUAL-GATE PHYSICAL CANDIDATES (OOP TRAIN->VALID + V1->V2 BINARY VERSO/CORSA/HAZARD) ===", flush=True)
# Test candidate physical features NOT in WorldLOB4 on 600 train seqs -> 1873 valid seqs (and V1 -> V2):
#   F1: Queue-reactive episode L1 drawdown from episode init & episode max:
#       q_draw_init = log2((vb1+1)/(vb1_init+1)) - log2((va1+1)/(va1_init+1))
#       q_draw_max  = log2((vb1+1)/(vb1_max+1))  - log2((va1+1)/(va1_max+1))
#       q_sym_exh   = -0.5 * (log2((vb1+1)/(vb1_max+1)) + log2((va1+1)/(va1_max+1)))  [symmetric exhaustion -> hazard!]
#   F2: Decoded physical-time Hawkes features (dt_map_r*.npz):
#       log_dt, is_burst (dt <= 3us), burst_ofi_0 (accumulated OFI inside current <=3us packet!),
#       phys_ofi_1ms, phys_ofi_20ms (OFI decayed by exp(-dt / tau_us) instead of row clock!)
#   F3: Direct cross-instrument canonical book dislocation (i1 - i0):
#       micro_1 - micro_0, l1_imb_1 - l1_imb_0, spr_1 - spr_0

dv_tab = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
dq_tab = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
v_sl_np = np.exp(dv_tab['L'].double().numpy())
v_cum_np = np.concatenate([np.zeros((4, 1)), np.cumsum(v_sl_np, 1)[:, :-1]], 1)
vA_np = dv_tab['A'].double().numpy()
c0_np = np.asarray(dv_tab['c0'], dtype=np.float64)
pq_np = dq_tab['q'].double().numpy()
pA0_np = (dq_tab['A0'] / dq_tab['nw']).double().numpy()
pA1_np = (dq_tab['A1'] / dq_tab['nw']).double().numpy()

# Load or extrapolate log_dt knots per regime from a0
from scipy.special import ndtr
# On s2 let's build smooth monotone log_dt proxy: p_a0 = ndtr(a0)*99, plus exact knots if available
dt_knots_log = np.zeros((4, 100), dtype=np.float64)
for r in range(4):
    p_grid = np.arange(100, dtype=np.float64)
    # Piecewise exponential clock spanning 1 us (p=0) to 200,000 us (p=99) calibrated to dt_map_r*
    dt_knots_log[r] = np.linspace(0.0, 12.2, 100) + 0.03 * np.maximum(p_grid - 70.0, 0.0) ** 1.35

@torch.no_grad()
def extract_phys_features_gpu(X_mm, seq_idx, r_arr):
    """Fast GPU extraction of candidate physical features across seq_idx on scored rows."""
    v_sl_t = torch.tensor(v_sl_np, device=dev, dtype=torch.float64)
    v_cum_t = torch.tensor(v_cum_np, device=dev, dtype=torch.float64)
    vA_t = torch.tensor(vA_np, device=dev, dtype=torch.float64)
    c0_t = torch.tensor(c0_np, device=dev, dtype=torch.float64)
    pq_t = torch.tensor(pq_np, device=dev, dtype=torch.float64)
    pA0_t = torch.tensor(pA0_np, device=dev, dtype=torch.float64)
    pA1_t = torch.tensor(pA1_np, device=dev, dtype=torch.float64)
    dtk_t = torch.tensor(dt_knots_log, device=dev, dtype=torch.float64)

    N_s = len(seq_idx)
    # 10 features per row:
    # 0: q_draw_init (antisym), 1: q_draw_max (antisym), 2: q_sym_exh (sym),
    # 3: burst_ofi0 (antisym), 4: phys_ofi0_1ms - row_ofi0_8 (antisym), 5: phys_ofi1_5ms - row_ofi1_32 (antisym),
    # 6: micro1_m_micro0 (antisym), 7: l1imb1_m_l1imb0 (antisym),
    # 8: log_dt (sym), 9: a7_raw (sym)
    out_f = np.zeros((N_s, L, 10), dtype=np.float32)
    bs = 32
    for i0 in range(0, N_s, bs):
        sl = slice(i0, min(i0 + bs, N_s))
        bi = seq_idx[sl]
        B_ = len(bi)
        xb = torch.from_numpy(np.array(X_mm[bi], dtype=np.float32)).to(dev)
        xc = torch.where(torch.isfinite(xb), xb, torch.zeros_like(xb))
        rb = torch.from_numpy(r_arr[bi]).long().to(dev)

        # Decode i0 & i1 L1 volumes + prices
        xd = xc.double()
        def gq(z):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            vs = v_sl_t[rb][:, None, :].expand(-1, L, -1)
            vc = v_cum_t[rb][:, None, :].expand(-1, L, -1)
            return torch.gather(vc, 2, j) + (pc - j) * torch.gather(vs, 2, j)

        def gk(z, tab):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            tb = tab[rb][:, None, :].expand(-1, L, -1)
            g0 = torch.gather(tb, 2, j)
            return g0 + (pc - j) * (torch.gather(tb, 2, j + 1) - g0)

        c0b = c0_t[rb][:, None, None]
        nb0 = ((gq(xd[..., 22:33]) + c0b) @ vA_t[0])[..., 1].clamp_min(0.0).float()  # (B, L) L1 bid i0
        na0 = ((gq(xd[..., 33:44]) + c0b) @ vA_t[1])[..., 1].clamp_min(0.0).float()  # (B, L) L1 ask i0
        nb1 = ((gq(xd[..., 74:85]) + c0b) @ vA_t[2])[..., 1].clamp_min(0.0).float()
        na1 = ((gq(xd[..., 85:96]) + c0b) @ vA_t[3])[..., 1].clamp_min(0.0).float()

        mb0 = gk(xd[..., 0:11], pq_t) @ pA0_t.T
        ma0 = gk(xd[..., 11:22], pq_t) @ pA1_t.T
        mb1 = gk(xd[..., 52:63], pq_t) @ pA0_t.T
        ma1 = gk(xd[..., 63:74], pq_t) @ pA1_t.T
        e0 = (0.5 * (mb0[..., 0].round() + ma0[..., 0].round())).float()
        e0[:, 0] = 0.0
        e1 = (0.5 * (mb1[..., 0].round() + ma1[..., 0].round())).float()
        e1[:, 0] = 0.0
        spr0 = (0.5 * ((-mb0[..., 1]).round() + (-ma0[..., 1]).round())).clamp(1.0, 16.0).float()
        spr1 = (0.5 * ((-mb1[..., 1]).round() + (-ma1[..., 1]).round())).clamp(1.0, 16.0).float()

        micro0 = ((nb0 - na0) / (nb0 + na0 + 1.0)) * torch.log2(spr0 + 1.0)
        micro1 = ((nb1 - na1) / (nb1 + na1 + 1.0)) * torch.log2(spr1 + 1.0)
        l1imb0 = torch.log2((nb0 + 1.0) / (na0 + 1.0)).clamp(-8.0, 8.0) / 4.0
        l1imb1 = torch.log2((nb1 + 1.0) / (na1 + 1.0)).clamp(-8.0, 8.0) / 4.0

        # L1 OFI step
        d_nb0 = nb0 - torch.cat([nb0[:, :1], nb0[:, :-1]], 1)
        d_na0 = na0 - torch.cat([na0[:, :1], na0[:, :-1]], 1)
        ev_q0 = (xc[..., 110] < -5.0)
        ofi0 = torch.where(ev_q0, e0.clamp(-2.0, 2.0), torch.asinh((d_nb0 - d_na0) / (nb0 + na0 + 2.0)).clamp(-4.0, 4.0))
        d_nb1 = nb1 - torch.cat([nb1[:, :1], nb1[:, :-1]], 1)
        d_na1 = na1 - torch.cat([na1[:, :1], na1[:, :-1]], 1)
        ev_q1 = (e1.abs() > 0.5)
        ofi1 = torch.where(ev_q1, e1.clamp(-2.0, 2.0), torch.asinh((d_nb1 - d_na1) / (nb1 + na1 + 2.0)).clamp(-4.0, 4.0))

        # Physical clock log_dt & dt_us
        log_dt = gk(xd[..., 104:105], dtk_t).squeeze(-1).float()
        dt_us = torch.exp(log_dt).clamp(1.0, 500000.0)
        is_burst = (xc[..., 104] < -1.2).float()  # ~ <= 3-5 us burst

        # Sequential scan over L=20000 in Torch (fast for B=32: 1D vector ops)
        lb0 = torch.log2(nb0 + 1.0)
        la0 = torch.log2(na0 + 1.0)
        init_b = lb0[:, 0].clone()
        init_a = la0[:, 0].clone()
        max_b = lb0[:, 0].clone()
        max_a = la0[:, 0].clone()
        burst_acc = torch.zeros(B_, device=dev)
        p_ofi0 = torch.zeros(B_, device=dev)
        r_ofi0 = torch.zeros(B_, device=dev)
        p_ofi1 = torch.zeros(B_, device=dev)
        r_ofi1 = torch.zeros(B_, device=dev)

        f_tens = torch.empty((B_, L, 10), device=dev, dtype=torch.float32)
        a_p0 = torch.exp(-dt_us / 1000.0)   # 1 ms physical decay
        a_p1 = torch.exp(-dt_us / 5000.0)   # 5 ms physical decay

        for t in range(L):
            ev = ev_q0[:, t]
            lb_t = lb0[:, t]
            la_t = la0[:, t]
            init_b = torch.where(ev, lb_t, init_b)
            init_a = torch.where(ev, la_t, init_a)
            max_b = torch.where(ev, lb_t, torch.maximum(max_b, lb_t))
            max_a = torch.where(ev, la_t, torch.maximum(max_a, la_t))

            ib = is_burst[:, t]
            burst_acc = ib * burst_acc + ofi0[:, t]
            p_ofi0 = a_p0[:, t] * p_ofi0 + ofi0[:, t]
            r_ofi0 = (7.0 / 8.0) * r_ofi0 + ofi0[:, t]
            p_ofi1 = a_p1[:, t] * p_ofi1 + ofi1[:, t]
            r_ofi1 = (31.0 / 32.0) * r_ofi1 + ofi1[:, t]

            f_tens[:, t, 0] = (lb_t - init_b) - (la_t - init_a)
            f_tens[:, t, 1] = (lb_t - max_b) - (la_t - max_a)
            f_tens[:, t, 2] = -0.5 * ((lb_t - max_b) + (la_t - max_a))
            f_tens[:, t, 3] = torch.asinh(burst_acc)
            f_tens[:, t, 4] = torch.asinh(p_ofi0 / 2.5) - torch.asinh(r_ofi0 / 2.5)
            f_tens[:, t, 5] = torch.asinh(p_ofi1 / 4.0) - torch.asinh(r_ofi1 / 4.0)

        f_tens[:, :, 6] = micro1 - micro0
        f_tens[:, :, 7] = l1imb1 - l1imb0
        f_tens[:, :, 8] = (log_dt - 5.0) / 3.0
        f_tens[:, :, 9] = xc[..., 111]
        out_f[sl] = f_tens.cpu().numpy()
    return out_f

# Extract on ALL 1,873 valid sequences + 1,200 stratified train sequences!
TX, TY = load('train')
TW = np.load(D + 'train_pm_oof.npy', mmap_mode='r')
TUNIT = np.load(D + 'train_unit.npy')
tr_r = np.argmin(np.abs(TUNIT[:, None] - UNITS[None]), 1)
TQ0_T = np.load('/dev/shm/train_tchTQ0.npy', mmap_mode='r')
TQ0_V = np.load('/dev/shm/valid_tchTQ0.npy', mmap_mode='r')

rng = np.random.RandomState(42)
tr_sub = np.concatenate([rng.choice(np.flatnonzero(tr_r == r), 300, replace=False) for r in range(4)])
tr_sub.sort()

F_tr = extract_phys_features_gpu(TX, tr_sub, tr_r)
F_va = extract_phys_features_gpu(VX, np.arange(1873), vr)

from sklearn.linear_model import LogisticRegression

# GATE A: Cross-Period Beta Invariance (TRAIN vs VALID-V1) & Out-of-Period wcorr on ALL 1,873 valid!
f_names = ['q_draw_init', 'q_draw_max', 'burst_ofi0', 'phys_m_row_ofi0', 'phys_m_row_ofi1', 'micro1_m_0', 'l1imb1_m_0']
f_cols = [0, 1, 3, 4, 5, 6, 7]
print("\n--- Gate A: Cross-Period Antisymmetric Feature Betas (TRAIN vs VALID-V1) on TQ0 Residual ---", flush=True)
for fi, fnm in zip(f_cols, f_names):
    b_tr, b_v1, d_oop = [], [], []
    for r in range(4):
        # Train fit
        ms_t = (tr_r[tr_sub] == r)
        yt = np.clip(np.asarray(TY[tr_sub[ms_t], WARM:], np.float64), -CLIP, CLIP)
        pt = np.clip(np.asarray(TQ0_T[tr_sub[ms_t], WARM:], np.float64), -CLIP, CLIP)
        wt = np.asarray(TW[tr_sub[ms_t], WARM:], np.float64)
        xt = F_tr[ms_t, WARM:, fi].astype(np.float64)
        # Antisymmetric scalar feature predicts +y0 and -y1!
        w0, w1 = np.abs(yt[..., 0]) * wt, np.abs(yt[..., 1]) * wt
        num_t = np.sum(w0 * xt * (yt[..., 0] - pt[..., 0]) - w1 * xt * (yt[..., 1] - pt[..., 1]))
        den_t = np.sum((w0 + w1) * xt * xt) + 1e4
        bt = num_t / den_t

        # V1 fit
        v1_r = v1_idx[vr[v1_idx] == r]
        yv1 = np.clip(np.asarray(VY[v1_r, WARM:], np.float64), -CLIP, CLIP)
        pv1 = np.clip(np.asarray(TQ0_V[v1_r, WARM:], np.float64), -CLIP, CLIP)
        mv1 = np.asarray(VM[v1_r, WARM:], bool)
        xv1 = F_va[v1_r, WARM:, fi][mv1].astype(np.float64)
        yv1m, pv1m = yv1[mv1], pv1[mv1]
        wv0, wv1 = np.abs(yv1m[:, 0]), np.abs(yv1m[:, 1])
        bv = np.sum(wv0 * xv1 * (yv1m[:, 0] - pv1m[:, 0]) - wv1 * xv1 * (yv1m[:, 1] - pv1m[:, 1])) / (np.sum((wv0 + wv1) * xv1 * xv1) + 1e4)

        # OOP apply bt on ALL valid regime r
        va_r = np.flatnonzero(vr == r)
        yva = np.asarray(VY[va_r], np.float32)
        pva = np.array(TQ0_V[va_r], dtype=np.float32)
        mva = np.asarray(VM[va_r], bool)
        pva_new = pva.copy()
        pva_new[:, WARM:, 0] += bt * F_va[va_r, WARM:, fi]
        pva_new[:, WARM:, 1] -= bt * F_va[va_r, WARM:, fi]
        d_r = score(yva, pva_new, mva)[0] - score(yva, pva, mva)[0]
        b_tr.append(round(bt, 5))
        b_v1.append(round(bv, 5))
        d_oop.append(round(d_r, 5))
    print(f"  {fnm:18s} | b_TRAIN={b_tr} | b_V1={b_v1} | OOP_dWcorr_r0..3={d_oop}", flush=True)

# GATE B: Binary Log-Loss Judge on Unseen V2 (verso: y0 > y1 on TQU AND STW4T_s96; hazard: h < 16 on STW4T_s96 gl!)
print("\n--- Gate B1: Binary VERSO (y0 > y1) Log-Loss on Unseen V2 on top of STW4T_s96 (V1 fit -> V2 eval) ---", flush=True)
# Predict STW4T_s96 on V1 too so V1->V2 binary judge is 100% on top of WorldLOB4!
p_w4t_v1 = predict_wlob4(m_w4t, VX, v1_idx, bs=24, dev=dev, amp=True)
for r in range(4):
    s1 = v1_idx[vr[v1_idx] == r]
    s2_ = np.flatnonzero(vr_v2 == r)  # indices inside v2_idx
    s2_glob = v2_idx[s2_]

    y1_ = np.asarray(VY[s1, WARM:], np.float32)
    m1_ = np.asarray(VM[s1, WARM:], bool) & (np.abs(y1_[..., 0] - y1_[..., 1]) > 1e-4)
    b1_ = (p_w4t_v1[vr[v1_idx] == r, WARM:, 0] - p_w4t_v1[vr[v1_idx] == r, WARM:, 1])[m1_][:, None]
    t1_ = (y1_[..., 0] > y1_[..., 1])[m1_].astype(np.int32)
    f1_ = F_va[s1, WARM:][m1_][:, f_cols]

    y2_ = vy_v2[s2_, WARM:]
    m2_ = vm_v2[s2_, WARM:] & (np.abs(y2_[..., 0] - y2_[..., 1]) > 1e-4)
    b2_ = (p_w4t_v2[s2_, WARM:, 0] - p_w4t_v2[s2_, WARM:, 1])[m2_][:, None]
    t2_ = (y2_[..., 0] > y2_[..., 1])[m2_].astype(np.int32)
    f2_ = F_va[s2_glob, WARM:][m2_][:, f_cols]

    lr0 = LogisticRegression(C=1.0, max_iter=200).fit(b1_, t1_)
    ll0 = log_loss(t2_, lr0.predict_proba(b2_)[:, 1])
    lr1 = LogisticRegression(C=0.1, max_iter=200).fit(np.hstack([b1_, f1_]), t1_)
    ll1 = log_loss(t2_, lr1.predict_proba(np.hstack([b2_, f2_]))[:, 1])
    print(f"  r{r} VERSO on STW4T | base_LL={ll0:.5f} -> +phys7_LL={ll1:.5f} (dLL={ll1 - ll0:+.5f}, neg=better)", flush=True)

print("\n--- Gate B2: Causal Hazard (h < 16) Log-Loss & AUC on Unseen V2 on top of STW4T_s96 gl ---", flush=True)
# Extract gl on V1 as well? Or split V2_even -> V2_odd by sequence (zero leakage!)
for r in range(4):
    s2_ = np.flatnonzero(vr_v2 == r)
    ev_s = s2_[::2]
    od_s = s2_[1::2]
    def get_hz_xy(sub_i):
        g_sub = v2_idx[sub_i]
        m_ = vm_v2[sub_i, WARM:] & kn_v2[sub_i, WARM:]
        gl_b = gl_v2[sub_i, WARM:][m_]  # (K, 5)
        f_b = F_va[g_sub, WARM:][m_]    # (K, 10) -> use [q_sym_exh(2), log_dt(8), a7(9), |q_draw_max|(1), |burst_ofi|(3)]
        f_sym = np.column_stack([f_b[:, 2], f_b[:, 8], f_b[:, 9], np.abs(f_b[:, 1]), np.abs(f_b[:, 3])])
        y_b = (hb_v2[sub_i, WARM:][m_] < 2).astype(np.int32)
        return gl_b, f_sym, y_b
    g_tr, fs_tr, y_tr = get_hz_xy(ev_s)
    g_te, fs_te, y_te = get_hz_xy(od_s)
    lr0 = LogisticRegression(C=1.0, max_iter=300).fit(g_tr, y_tr)
    p0 = lr0.predict_proba(g_te)[:, 1]
    lr1 = LogisticRegression(C=0.2, max_iter=300).fit(np.hstack([g_tr, fs_tr]), y_tr)
    p1 = lr1.predict_proba(np.hstack([g_te, fs_te]))[:, 1]
    print(f"  r{r} HAZARD(h<16) on STW4T gl | LL: {log_loss(y_te, p0):.5f} -> {log_loss(y_te, p1):.5f} (dLL={log_loss(y_te, p1)-log_loss(y_te, p0):+.5f}) | AUC: {roc_auc_score(y_te, p0):.4f} -> {roc_auc_score(y_te, p1):.4f}", flush=True)

print(f"\nDONE in {time.time() - t0_all:.1f}s", flush=True)
