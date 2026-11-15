"""Test full 40-bin spread-conditioned & parity-aware readout on strict OOS V2 (calibrated on Train + V1 only)."""
import os, sys
os.environ['CX_FASTSCAN'] = '1'
import numpy as np, torch
from common import load, splits, _ridx, Net, wcorr_np, EDGES, CLIP, WARM, D
from make_csub6_tkspr import SW, UNITS, get_m1rs_15

VX, VY = load('valid')
VM = np.load(D + 'valid_m.npy')
sp = splits()
v1_idx = sp['v1']; v2_idx = sp['v2']
reg_v = _ridx(1873)

# Build full 40-bin (m1rs_40, m0rs_40) from Train + V1 only
TX = np.load(D + 'train_x.npy', mmap_mode='r')
TY = np.load(D + 'train_y.npy', mmap_mode='r')
TU = np.load(D + 'train_unit.npy')
TR = np.argmin(np.abs(TU[:, None] - UNITS[None]), 1)

edges15 = torch.tensor(EDGES, device='cuda', dtype=torch.float32)
edges25 = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device='cuda', dtype=torch.float32)

m1rs_15 = np.zeros((4, 4, 2, 15), np.float32)
m0rs_15 = np.full((4, 4, 2, 15), 1e-3, np.float32)
m1rs_25 = np.zeros((4, 4, 2, 25), np.float32)
m0rs_25 = np.full((4, 4, 2, 25), 1e-3, np.float32)

for r in range(4):
    sel = np.where(TR == r)[0][:800]
    x = np.asarray(TX[sel, WARM:, :22], dtype=np.float32)
    spr = np.clip(np.rint(x @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)
    st = torch.from_numpy(spr).cuda()
    yr = torch.from_numpy(np.asarray(TY[sel, WARM:])).cuda().float().reshape(-1, 2)
    ys = yr.clamp(-CLIP, CLIP)
    yt25 = ys / float(UNITS[r])
    for s_ in range(4):
        ms = (st == s_)
        if ms.sum() < 100:
            if s_ > 0:
                m1rs_15[r, s_] = m1rs_15[r, s_ - 1]; m0rs_15[r, s_] = m0rs_15[r, s_ - 1]
                m1rs_25[r, s_] = m1rs_25[r, s_ - 1]; m0rs_25[r, s_] = m0rs_25[r, s_ - 1]
            continue
        for k in range(2):
            b1 = torch.bucketize(ys[ms, k].contiguous(), edges15)
            c1 = torch.bincount(b1, minlength=15).float().clamp_min(1)
            m1_1 = (torch.bincount(b1, weights=(ys[ms, k].abs() * ys[ms, k]).double(), minlength=15).float() / c1).cpu().numpy()
            mz_1 = (torch.bincount(b1, weights=ys[ms, k].abs().double(), minlength=15).float() / c1).cpu().numpy()
            m1rs_15[r, s_, k] = m1_1
            m0rs_15[r, s_, k] = np.where(mz_1 > 0, mz_1, 1e-3)

            b2 = torch.bucketize(yt25[ms, k].contiguous(), edges25)
            c2 = torch.bincount(b2, minlength=25).float().clamp_min(1)
            m1_2 = (torch.bincount(b2, weights=(ys[ms, k].abs() * ys[ms, k]).double(), minlength=25).float() / c2).cpu().numpy()
            mz_2 = (torch.bincount(b2, weights=ys[ms, k].abs().double(), minlength=25).float() / c2).cpu().numpy()
            m1rs_25[r, s_, k] = m1_2
            m0rs_25[r, s_, k] = np.where(mz_2 > 0, mz_2, 1e-3)

# Extract logits on Valid from OOS checkpoint LE8FTK40X_MS_s96_last.pt (trained on Train + V1 only!)
ck = torch.load('/workspace/cx/runs/LE8FTK40X_MS_s96_last.pt', map_location='cuda', weights_only=False)
cfg = dict(ck['cfg'])
m = Net(ck['dscale'], **cfg).cuda()
m.load_state_dict(ck['sd']); m.eval()
w15 = ck.get('w15', [0.65, 0.50, 0.40, 0.45])
m1r_base = ck['sd']['m1r'].float().cpu().numpy()
m0r_base = ck['sd']['m0r'].float().cpu().numpy()

# Compute raw 80-dim logits on V2 sequences
v2_a = [i for i in v2_idx if reg_v[i] < 3]
print(f"Evaluating on {len(v2_a)} untouched V2 Side A sequences...")

P_base = []
P_curr = []
P_full40 = []
P_allreg = []
Y_true = []
R_seq = []

with torch.no_grad():
    for bi in range(0, len(v2_a), 32):
        b_idx = v2_a[bi:bi+32]
        xb = torch.from_numpy(np.asarray(VX[b_idx], np.float32)).cuda()
        rb = torch.from_numpy(reg_v[b_idx]).long().cuda()
        m.tick_r = rb
        # Forward in 2 chunks of 10000 to get logits
        lg_list = []
        h = None
        for ch in range(0, 20000, 10000):
            out, h = m(xb[:, ch:ch+10000], h)
            lg = out[..., 2:].view(len(b_idx), -1, 2, 40)
            lg_list.append(lg[:, (WARM if ch == 0 else 0):].float().cpu())
        lg_full = torch.cat(lg_list, 1).numpy() # (B, 19901, 2, 40)
        pr1 = np.exp(lg_full[..., :15] - lg_full[..., :15].max(-1, keepdims=True))
        pr1 /= pr1.sum(-1, keepdims=True)
        pr2 = np.exp(lg_full[..., 15:] - lg_full[..., 15:].max(-1, keepdims=True))
        pr2 /= pr2.sum(-1, keepdims=True)

        for ii, seq_i in enumerate(b_idx):
            r = int(reg_v[seq_i])
            ms = VM[seq_i, WARM:] > 0
            if ms.sum() == 0: continue
            p1 = pr1[ii, ms]; p2 = pr2[ii, ms] # (N_ms, 2, 15), (N_ms, 2, 25)
            x22 = np.asarray(VX[seq_i, WARM:, :22], np.float32)[ms]
            st = np.clip(np.rint(x22 @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3)

            # 1. Base m1r
            m1 = m1r_base[r]; m0 = m0r_base[r]
            yb_base = (p1 * m1[:, :15]).sum(-1) / ((p1 * m0[:, :15]).sum(-1) + 1e-4) + \
                      (p2 * m1[:, 15:]).sum(-1) / ((p2 * m0[:, 15:]).sum(-1) + 1e-4)

            # 2. Current make_csub6_tkspr (15 bins only, r in (0, 2))
            if r in (0, 2):
                m1_s = m1rs_15[r, st] * w15[r]; m0_s = m0rs_15[r, st]
                yb_curr = (p1 * m1_s).sum(-1) / ((p1 * m0_s).sum(-1) + 1e-4) + \
                          (p2 * m1[:, 15:]).sum(-1) / ((p2 * m0[:, 15:]).sum(-1) + 1e-4)
            else:
                yb_curr = yb_base.copy()

            # 3. Full 40 bins for r in (0, 2)
            if r in (0, 2):
                m1_s1 = m1rs_15[r, st] * w15[r]; m0_s1 = m0rs_15[r, st]
                m1_s2 = m1rs_25[r, st] * (1.0 - w15[r]); m0_s2 = m0rs_25[r, st]
                yb_f40 = (p1 * m1_s1).sum(-1) / ((p1 * m0_s1).sum(-1) + 1e-4) + \
                         (p2 * m1_s2).sum(-1) / ((p2 * m0_s2).sum(-1) + 1e-4)
            else:
                yb_f40 = yb_base.copy()

            # 4. Full 40 bins for ALL r in (0, 1, 2)
            m1_a1 = m1rs_15[r, st] * w15[r]; m0_a1 = m0rs_15[r, st]
            m1_a2 = m1rs_25[r, st] * (1.0 - w15[r]); m0_a2 = m0rs_25[r, st]
            yb_all = (p1 * m1_a1).sum(-1) / ((p1 * m0_a1).sum(-1) + 1e-4) + \
                     (p2 * m1_a2).sum(-1) / ((p2 * m0_a2).sum(-1) + 1e-4)

            P_base.append(yb_base); P_curr.append(yb_curr); P_full40.append(yb_f40); P_allreg.append(yb_all)
            Y_true.append(np.asarray(VY[seq_i, WARM:], np.float32)[ms])
            R_seq.append(np.full(ms.sum(), r, np.int64))

P_base = np.concatenate(P_base, 0)
P_curr = np.concatenate(P_curr, 0)
P_full40 = np.concatenate(P_full40, 0)
P_allreg = np.concatenate(P_allreg, 0)
Y_true = np.concatenate(Y_true, 0)
R_seq = np.concatenate(R_seq, 0)

for name, P in [('1. Base m1r', P_base), ('2. Curr (15b, r0/r2)', P_curr), ('3. Full40 (r0/r2)', P_full40), ('4. Full40 (r0/r1/r2)', P_allreg)]:
    s0 = wcorr_np(Y_true[:, 0], P[:, 0]); s1 = wcorr_np(Y_true[:, 1], P[:, 1])
    sr = [0.5 * (wcorr_np(Y_true[R_seq==r, 0], P[R_seq==r, 0]) + wcorr_np(Y_true[R_seq==r, 1], P[R_seq==r, 1])) for r in range(3)]
    print(f"{name:22s}: SideA={0.5*(s0+s1):.5f} (t0={s0:.5f}, t1={s1:.5f}) | r0={sr[0]:.5f} r1={sr[1]:.5f} r2={sr[2]:.5f}")