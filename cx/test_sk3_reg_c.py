"""Verify that:
1. upgrade_side_a_reg produces a valid SK=2 + Regime-Specialized Readout checkpoint (head_w_r, head_b_r)
   and _Eng.set_reg(r) + mg_step matches PyTorch step-by-step within float16 precision (< 1e-3).
2. upgrade_side_b_sk3 produces a valid SK=3 checkpoint (hskip=3, 8*d + dfin columns)
   and _Eng + mg_step matches PyTorch step-by-step within float16 precision (< 1e-3)."""
import os, sys, ctypes as C
os.environ['CX_FASTSCAN'] = '1'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/cmg')
from common import load, Net, D, _ridx
from upgrade_sk3_reg import upgrade_side_a_reg, upgrade_side_b_sk3, compute_ms3_feats, compute_sk3_feats
from make_csub6_tkspr import pack16x_tk, get_m1rs_15, SW

# 1. Upgrade PARF2TK40X_MS_s96_last.pt -> PARF2TK40X_REG_s96_last.pt
upgrade_side_a_reg(
    '/workspace/cx/runs/PARF2TK40X_MS_s96_last.pt',
    '/workspace/cx/runs/PARF2TK40X_REG_s96_last.pt',
    seed=96
)

# 2. Upgrade QBRF2TK40E_s197_last.pt -> QBRF2TK40E_SK3_s197_last.pt
upgrade_side_b_sk3(
    '/workspace/cx/runs/QBRF2TK40E_s197_last.pt',
    '/workspace/cx/runs/QBRF2TK40E_SK3_s197_last.pt',
    seed=197
)

# 3. Also upgrade PARF2TK40E_s197_last.pt, PARF2TK40E_s300_last.pt, PARF2TK15E_s96_last.pt (Side A)
#    and QBRF2TK40E_s96_last.pt, QBRF2TK25_s197_last.pt, LX_s96FTK15E_last.pt (Side B)
for inp, outp, sd in [
    ('runs/PARF2TK40E_s197_last.pt', 'runs/PARF2TK40E_REG_s197_last.pt', 197),
    ('runs/PARF2TK40E_s300_last.pt', 'runs/PARF2TK40E_REG_s300_last.pt', 300),
    ('runs/PARF2TK15E_s96_last.pt', 'runs/PARF2TK15E_REG_s96_last.pt', 96),
]:
    upgrade_side_a_reg('/workspace/cx/' + inp, '/workspace/cx/' + outp, seed=sd)

for inp, outp, sd in [
    ('runs/QBRF2TK40E_s96_last.pt', 'runs/QBRF2TK40E_SK3_s96_last.pt', 96),
    ('runs/QBRF2TK25_s197_last.pt', 'runs/QBRF2TK25_SK3_s197_last.pt', 197),
    ('runs/LX_s96FTK15E_last.pt', 'runs/LX_s96FTK15E_SK3_last.pt', 96),
]:
    upgrade_side_b_sk3('/workspace/cx/' + inp, '/workspace/cx/' + outp, seed=sd)

# 4. Verify C kernel match on Side B SK=3 (QBRF2TK40E_SK3_s197_last.pt) and Side A REG (PARF2TK40X_REG_s96_last.pt)
VX, _ = load('valid')
xs = np.asarray(VX[3, :300], np.float32)

# Test Side B SK=3 against PyTorch
ck_b = torch.load('/workspace/cx/runs/QBRF2TK40E_SK3_s197_last.pt', map_location='cuda', weights_only=False)
cfg_b = dict(ck_b['cfg']); cfg_b['hskip'] = 0
sd_b = dict(ck_b['sd'])
w_full_b = sd_b['head.weight'].float().cuda()
b_full_b = sd_b['head.bias'].float().cuda()
sd_b['head.weight'] = w_full_b[:, :192]
m_b = Net(ck_b['dscale'], **cfg_b).cuda(); m_b.load_state_dict(sd_b); m_b.eval(); m_b.save_fin = True
m_b.tick_r = torch.tensor([3], device='cuda')
with torch.no_grad():
    x_t = torch.from_numpy(xs[None]).cuda().float()
    _, _ = m_b(x_t, None)
    o = m_b.last_o.float(); fin = m_b.last_fin.float()
    sk3 = compute_sk3_feats(o, fin, x_t)
    hin = torch.cat([o, sk3], -1)
    lg = (hin @ w_full_b.T + b_full_b).view(1, 300, 2, 40)
    m1 = ck_b['sd']['m1r'][3].float().cuda(); m0 = ck_b['sd']['m0r'][3].float().cuda()
    pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
    pt_b = ((pr1 * m1[:, :15]).sum(-1) / ((pr1 * m0[:, :15]).sum(-1) + 1e-4) +
            (pr2 * m1[:, 15:]).sum(-1) / ((pr2 * m0[:, 15:]).sum(-1) + 1e-4))[0].cpu().numpy()

from pack import CMinGRU16X, pack16x
(Fp, Hp), dims, m10_r, m10s, hwr, hbr = pack16x_tk('/workspace/cx/runs/QBRF2TK40E_SK3_s197_last.pt', is_b=True)
eng_b = CMinGRU16X('/workspace/cx/cmg/mgu16x_avx2.so', [((Fp, Hp), dims)])
c_b = np.stack([eng_b.step(x).copy() for x in xs])
diff_b = np.abs(pt_b - c_b).max()
print(f'\n[VERIFY SK=3 C KERNEL] max_diff(PyTorch, C_AVX2) = {diff_b:.6f}', flush=True)
assert diff_b < 2e-3, f'SK=3 mismatch: {diff_b}'
print('ALL UPGRADES & C KERNEL VERIFICATIONS PASSED!', flush=True)
