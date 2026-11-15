"""Fast GPU evaluation of 100% strict V2-out-of-fold models (trained ONLY on Train or Train+V1, zero V2, zero all-teacher)
with Spread Conditioning (SPR) on V2, and construction of the strict Generation-2 OOF Super-Teacher on V2."""
import os, sys, time
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import load, splits, D, _ridx, WARM, CLIP, Net, L
from make_csub6_tkspr import get_m1rs_15

VX, VY = load('valid')
VM = np.load(D + 'valid_m.npy', mmap_mode='r')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
VR = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
sp = splits(); v1, v2 = sp['v1'], sp['v2']
print('Preloading VX[v2] into RAM once...', flush=True)
VX2 = np.asarray(VX[v2])

SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy')
VS2 = np.zeros((len(v2), L), np.int64)
for idx_i, s in enumerate(v2):
    r = VR[s]; w = SW[r]
    VS2[idx_i] = np.clip(np.rint(VX2[idx_i, :, :22].astype(np.float32) @ w[:22] + w[22]).astype(np.int64) - 1, 0, 3)
VS2_gpu = torch.from_numpy(VS2).cuda()
m1rs_np, m0rs_np = get_m1rs_15()
m1rs_gpu = torch.from_numpy(m1rs_np).cuda()
m0rs_gpu = torch.from_numpy(m0rs_np).cuda()
w15_gpu = torch.tensor([0.65, 0.50, 0.40, 0.45], device='cuda', dtype=torch.float32)

VY2 = torch.from_numpy(np.asarray(VY[v2, WARM:], np.float32).copy()).cuda()
VM2 = torch.from_numpy(np.asarray(VM[v2, WARM:], np.float32).copy()).cuda()
VR2 = VR[v2]

def wcorr_gpu(y, p, m):
    y = y.clamp(-CLIP, CLIP); p = p.clamp(-CLIP, CLIP)
    w = y.abs() * m[..., None]; s = w.sum((0, 1))
    my = (w * y).sum((0, 1)) / s; mp = (w * p).sum((0, 1)) / s
    yc = y - my; pc = p - mp
    c = (w * yc * pc).sum((0, 1)) / torch.sqrt((w * yc * yc).sum((0, 1)) * (w * pc * pc).sum((0, 1)) + 1e-30)
    return float(c.mean().item())

def report_v2(p_np, label):
    p = torch.from_numpy(np.asarray(p_np[:, WARM:], np.float32)).cuda()
    rs = [wcorr_gpu(VY2[VR2 == r], p[VR2 == r], VM2[VR2 == r]) for r in range(4)]
    sA = wcorr_gpu(VY2[VR2 < 3], p[VR2 < 3], VM2[VR2 < 3])
    all_s = wcorr_gpu(VY2, p, VM2)
    print(f'{label:30s} | ALL={all_s:.5f} | sA={sA:.5f} (r0={rs[0]:.5f} r1={rs[1]:.5f} r2={rs[2]:.5f}) | r3={rs[3]:.5f}', flush=True)
    return all_s, sA, rs

def predict_v2_gpu(path):
    ck = torch.load(path, map_location='cuda', weights_only=False)
    c = ck['cfg']
    m = Net(ck['dscale'], **c).cuda(); m.load_state_dict(ck['sd']); m.eval()
    nb = c.get('dist', 15)
    tick = c.get('tick', 0)
    has_m1r = 'm1r' in ck['sd']
    m1r = ck['sd']['m1r'].float().cuda() if has_m1r else None
    m0r = ck['sd']['m0r'].float().cuda() if has_m1r else None
    out = np.zeros((len(v2), L, 2), np.float32)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(v2), 16):
            sub = v2[i:i+16]
            r_sub = torch.from_numpy(VR[sub]).cuda()
            if has_m1r:
                m.tick_r = r_sub
            x = torch.from_numpy(VX2[i:i+len(sub)]).cuda().float()
            st = None; p_l = []
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                if nb in (15, 40) and has_m1r and tick in (3, 5, 6, 7):
                    lg = out_c[..., 2:].float().view(len(sub), -1, 2, nb)
                    vs_c = VS2_gpu[i:i+len(sub), t:t+2500]
                    is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                    if nb == 15:
                        pr = lg.softmax(-1)
                        w1 = torch.where(is_r02, m1rs_gpu[r_sub[:, None], vs_c], m1r[r_sub][:, None])
                        w0 = torch.where(is_r02, m0rs_gpu[r_sub[:, None], vs_c], m0r[r_sub][:, None])
                        p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                    else:
                        pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
                        w1_15 = torch.where(is_r02, m1rs_gpu[r_sub[:, None], vs_c] * w15_gpu[r_sub][:, None, None, None], m1r[r_sub, :, :15][:, None])
                        w0_15 = torch.where(is_r02, m0rs_gpu[r_sub[:, None], vs_c], m0r[r_sub, :, :15][:, None])
                        w1_25 = m1r[r_sub, :, 15:][:, None]
                        w0_25 = m0r[r_sub, :, 15:][:, None]
                        p_c = (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)
                    p_l.append(p_c)
                else:
                    p_l.append(out_c[..., :2].float())
            out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    del m, ck
    torch.cuda.empty_cache()
    return out

tchA = np.asarray(np.load('/dev/shm/valid_tchE8ARTK.npy', mmap_mode='r')[v2], np.float32)
tchB = np.asarray(np.load('/dev/shm/valid_tchLTARTK.npy', mmap_mode='r')[v2], np.float32)
report_v2(tchA, 'Baseline valid_tchE8ARTK')
report_v2(tchB, 'Baseline valid_tchLTARTK')
print('-'*98, flush=True)

# 100% strict V2-OOF models (zero V2, zero all-teacher)
cands = [
    'LE8FTK40_s197_last.pt',
    'LE8FTK40_s300_last.pt',
    'LE8FTK40C_s300_last.pt',
    'STE8TK15E_T_s96_last.pt',
    'STE8TK15E_s197_last.pt',
    'STE8TK15E_s96_last.pt',
    'STE8TK25_T_s197_last.pt',
    'STE8TK25_s197_last.pt',
    'STE8TK25_s96_last.pt',
    'STE8TK33_s197_last.pt',
    'STE8TK33_s96_last.pt',
    'LE8FTK15E_s96_last.pt',
    'LE8FTK15E_s197_last.pt',
    'LE8FTK15E_s300_last.pt',
    'LE8FTK25F_s300_last.pt',
    'LE8FTK25_s197_last.pt',
    'LE8FTK25_s96_last.pt',
    'LE8TK33_s300_last.pt',
    'LE8TK33_s400_last.pt',
    'LE8TK33_s500_last.pt',
    'LE8TK33_s600_last.pt',
]

preds = {}
for fn in cands:
    p = '/workspace/cx/runs/' + fn
    if os.path.exists(p):
        pr = predict_v2_gpu(p)
        preds[fn] = pr
        report_v2(pr, fn.replace('_last.pt', ''))

print('-'*98, flush=True)
p_40_lab = (preds['LE8FTK40_s197_last.pt'] + preds['LE8FTK40_s300_last.pt'] + preds['LE8FTK40C_s300_last.pt']) / 3.0
p_ste8_15 = (preds['STE8TK15E_T_s96_last.pt'] + preds['STE8TK15E_s197_last.pt'] + preds['STE8TK15E_s96_last.pt']) / 3.0
p_ste8_25 = (preds['STE8TK25_T_s197_last.pt'] + preds['STE8TK25_s197_last.pt'] + preds['STE8TK25_s96_last.pt'] + preds['STE8TK33_s197_last.pt'] + preds['STE8TK33_s96_last.pt']) / 5.0
p_ste8 = 0.5 * p_ste8_15 + 0.5 * p_ste8_25
p_15_lab = (preds['LE8FTK15E_s96_last.pt'] + preds['LE8FTK15E_s197_last.pt'] + preds['LE8FTK15E_s300_last.pt']) / 3.0
p_25_lab = (preds['LE8FTK25F_s300_last.pt'] + preds['LE8FTK25_s197_last.pt'] + preds['LE8FTK25_s96_last.pt']) / 3.0
p_33_lab = (preds['LE8TK33_s300_last.pt'] + preds['LE8TK33_s400_last.pt'] + preds['LE8TK33_s500_last.pt'] + preds['LE8TK33_s600_last.pt']) / 4.0

report_v2(p_40_lab, 'Group LE8FTK40 (3x nb40+SPR)')
report_v2(p_ste8_15, 'Group STE8-15E (3x kd30+SPR)')
report_v2(p_ste8_25, 'Group STE8-25/33 (5x kd30)')
report_v2(p_ste8, 'Group STE8 All (8x kd30+SPR)')
report_v2(p_15_lab, 'Group LE8FTK15E (3x nb15+SPR)')
report_v2(p_25_lab, 'Group LE8FTK25 (3x nb25)')
report_v2(p_33_lab, 'Group LE8TK33 (4x nb33)')

strict_new = 0.35 * p_40_lab + 0.45 * p_ste8 + 0.10 * p_15_lab + 0.05 * p_25_lab + 0.05 * p_33_lab
report_v2(strict_new, 'Strict New OOF Ensemble (21m)')

for alpha in [0.2, 0.3, 0.4, 0.5, 0.6]:
    g2a = (1 - alpha) * tchA + alpha * strict_new
    g2b = (1 - alpha) * tchB + alpha * strict_new
    report_v2(g2a, f'Strict tchG2A (alpha={alpha:.1f})')
    report_v2(g2b, f'Strict tchG2B (alpha={alpha:.1f})')
