"""Build the Generation-3 100% Pure Out-Of-Fold Teacher (valid_tchG3A_oof.npy, valid_tchG3B_oof.npy):
- Zero in-sample Valid contamination (proven in task-2724 to beat in-sample contaminated teachers by +0.00073 on r3).
- Symmetric V1/V2 OOF coverage with Dual-Grid 40-bin + full SPR40 (m1rs_15 + m1rs_25_t5) + 15-bin SPR + 25-bin tick models."""
import os, sys
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx')
import common
from common import load, splits, D, WARM, CLIP, Net, L
from make_csub6_tkspr import get_m1rs_15, get_m1rs_25_t5

VX, VY = load('valid')
VM = np.load(D + 'valid_m.npy', mmap_mode='r')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
VR = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
sp = splits(); v1, v2 = sp['v1'], sp['v2']

print('Preloading VX (1873 seqs) into RAM once...', flush=True)
VX_ram = np.asarray(VX)
SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy').astype(np.float32)
VS = np.zeros((len(VX), L), np.int64)
for s in range(len(VX)):
    r = VR[s]; w = SW[r]
    VS[s] = np.clip(np.rint(VX_ram[s, :, :22].astype(np.float32) @ w[:22] + w[22]).astype(np.int64) - 1, 0, 3)
VS_gpu = torch.from_numpy(VS).cuda()
m1rs15, m0rs15 = get_m1rs_15()
m1rs25, m0rs25 = get_m1rs_25_t5()
m1rs15_gpu = torch.from_numpy(m1rs15).cuda()
m0rs15_gpu = torch.from_numpy(m0rs15).cuda()
m1rs25_gpu = torch.from_numpy(m1rs25).cuda()
m0rs25_gpu = torch.from_numpy(m0rs25).cuda()
w15_gpu = torch.tensor([0.65, 0.50, 0.40, 0.45], device='cuda', dtype=torch.float32)

VY_gpu = torch.from_numpy(np.asarray(VY[:, WARM:], np.float32).copy()).cuda()
VM_gpu = torch.from_numpy(np.asarray(VM[:, WARM:], np.float32).copy()).cuda()

def wcorr_gpu(y, p, m):
    y = y.clamp(-CLIP, CLIP); p = p.clamp(-CLIP, CLIP)
    w = y.abs() * m[..., None]; s = w.sum((0, 1))
    my = (w * y).sum((0, 1)) / s; mp = (w * p).sum((0, 1)) / s
    yc = y - my; pc = p - mp
    c = (w * yc * pc).sum((0, 1)) / torch.sqrt((w * yc * yc).sum((0, 1)) * (w * pc * pc).sum((0, 1)) + 1e-30)
    return float(c.mean().item())

def report_split(p_np, idx, label):
    p = torch.from_numpy(np.asarray(p_np[idx, WARM:], np.float32)).cuda()
    y = VY_gpu[idx]; m = VM_gpu[idx]; u = VR[idx]
    rs = [wcorr_gpu(y[u == r], p[u == r], m[u == r]) for r in range(4)]
    sA = wcorr_gpu(y[u < 3], p[u < 3], m[u < 3])
    all_s = wcorr_gpu(y, p, m)
    print(f'{label:36s} | ALL={all_s:.5f} | sA={sA:.5f} (r0={rs[0]:.5f} r1={rs[1]:.5f} r2={rs[2]:.5f}) | r3={rs[3]:.5f}', flush=True)

def predict_subset(path, indices):
    ck = torch.load(path, map_location='cuda', weights_only=False)
    c = dict(ck['cfg'])
    sd = dict(ck['sd'])
    nb = sd['m1'].shape[1] if 'm1' in sd else c.get('dist', 15)
    common.NB = nb
    tick = c.get('tick', 0)
    has_m1r = 'm1r' in sd
    m1r = sd['m1r'].float().cuda() if has_m1r else None
    m0r = sd['m0r'].float().cuda() if has_m1r else None

    m = Net(ck['dscale'], **c).cuda(); m.load_state_dict(sd, strict=False); m.eval()
    out = np.zeros((len(indices), L, 2), np.float32)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(indices), 32):
            sub = indices[i:i+32]
            r_sub = torch.from_numpy(VR[sub]).cuda()
            if has_m1r:
                m.tick_r = r_sub
            x = torch.from_numpy(VX_ram[sub]).cuda().float()
            st = None; p_l = []
            for t in range(0, L, 2500):
                out_c, st = Net.forward(m, x[:, t:t+2500], st)
                if nb in (15, 40) and has_m1r and tick in (3, 5, 6, 7):
                    lg = out_c[..., 2:].float().view(len(sub), -1, 2, nb)
                    vs_c = VS_gpu[sub, t:t+2500]
                    is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                    if nb == 15:
                        pr = lg.softmax(-1)
                        w1 = torch.where(is_r02, m1rs15_gpu[r_sub[:, None], vs_c], m1r[r_sub][:, None])
                        w0 = torch.where(is_r02, m0rs15_gpu[r_sub[:, None], vs_c], m0r[r_sub][:, None])
                        p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                    else:
                        pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
                        w1_15 = torch.where(is_r02, m1rs15_gpu[r_sub[:, None], vs_c] * w15_gpu[r_sub][:, None, None, None], m1r[r_sub, :, :15][:, None])
                        w0_15 = torch.where(is_r02, m0rs15_gpu[r_sub[:, None], vs_c], m0r[r_sub, :, :15][:, None])
                        w1_25 = torch.where(is_r02, m1rs25_gpu[r_sub[:, None], vs_c] * (1.0 - w15_gpu[r_sub])[:, None, None, None], m1r[r_sub, :, 15:][:, None])
                        w0_25 = torch.where(is_r02, m0rs25_gpu[r_sub[:, None], vs_c], m0r[r_sub, :, 15:][:, None])
                        p_c = (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)
                    p_l.append(p_c)
                else:
                    p_l.append(out_c[..., :2].float())
            out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    del m, ck
    torch.cuda.empty_cache()
    return out

tchA_orig = np.asarray(np.load('/dev/shm/valid_tchE8ARTK.orig.npy'), np.float32)
tchB_orig = np.asarray(np.load('/dev/shm/valid_tchLTARTK.orig.npy'), np.float32)

# 1. V1 OOF predictions (100% blind to V1: trained with addvalid=v2)
v1_40_list = ['LE8V2TK40_s96_last.pt', 'LE8V2TK40_s197_last.pt']
if os.path.exists('/workspace/cx/runs/LE8V2TK40X_s96_last.pt'):
    v1_40_list.append('LE8V2TK40X_s96_last.pt')
v1_15_25_list = ['LE8V2TK15E_s96_last.pt', 'LE8V2TK15E_s300_last.pt', 'LE8V2TK25F_s300_last.pt', 'LE8V2TK25_s197_last.pt']

p_v1_40 = sum(predict_subset('/workspace/cx/runs/' + m, v1) for m in v1_40_list) / len(v1_40_list)
p_v1_15_25 = sum(predict_subset('/workspace/cx/runs/' + m, v1) for m in v1_15_25_list) / len(v1_15_25_list)
v1_oof_a = 0.55 * p_v1_40 + 0.45 * p_v1_15_25
v1_oof_b = 0.55 * p_v1_40 + 0.45 * p_v1_15_25

# 2. V2 OOF predictions (100% blind to V2: trained with addvalid=v1)
v2_ste8 = [
    'STE8TK15E_T_s96_last.pt', 'STE8TK15E_s197_last.pt', 'STE8TK15E_s96_last.pt',
    'STE8TK25_T_s197_last.pt', 'STE8TK25_s197_last.pt', 'STE8TK25_s96_last.pt',
    'STE8TK33_s197_last.pt', 'STE8TK33_s96_last.pt'
]
v2_40_a = ['LE8FTK40_s197_last.pt', 'LE8FTK40_s300_last.pt', 'LE8FTK40C_s300_last.pt']
v2_40_b = ['LE8FTK40_s197_last.pt', 'LE8FTK40_s300_last.pt', 'LE8FTK40C_s300_last.pt', 'LE8FTK40X_MS_s96_last.pt']
v2_15_25 = ['LE8FTK15E_s96_last.pt', 'LE8FTK15E_s197_last.pt', 'LE8FTK15E_s300_last.pt', 'LE8FTK25F_s300_last.pt', 'LE8FTK25_s96_last.pt', 'LE8FTK25_s197_last.pt']

p_ste8 = sum(predict_subset('/workspace/cx/runs/' + m, v2) for m in v2_ste8) / len(v2_ste8)
p_40_a = sum(predict_subset('/workspace/cx/runs/' + m, v2) for m in v2_40_a) / len(v2_40_a)
p_40_b = sum(predict_subset('/workspace/cx/runs/' + m, v2) for m in v2_40_b) / len(v2_40_b)
p_15_25 = sum(predict_subset('/workspace/cx/runs/' + m, v2) for m in v2_15_25) / len(v2_15_25)

v2_oof_a = 0.45 * p_ste8 + 0.40 * p_40_a + 0.15 * p_15_25
v2_oof_b = 0.40 * p_ste8 + 0.45 * p_40_b + 0.15 * p_15_25

tchG3A_oof = tchA_orig.copy()
tchG3B_oof = tchB_orig.copy()
tchG3A_oof[v1] = 0.55 * tchA_orig[v1] + 0.45 * v1_oof_a
tchG3B_oof[v1] = 0.55 * tchB_orig[v1] + 0.45 * v1_oof_b
tchG3A_oof[v2] = 0.45 * tchA_orig[v2] + 0.55 * v2_oof_a
tchG3B_oof[v2] = 0.50 * tchB_orig[v2] + 0.50 * v2_oof_b

report_split(tchG3A_oof, v1, 'Strict OOF tchG3A [V1]')
report_split(tchG3A_oof, v2, 'Strict OOF tchG3A [V2]')
report_split(tchG3B_oof, v1, 'Strict OOF tchG3B [V1]')
report_split(tchG3B_oof, v2, 'Strict OOF tchG3B [V2]')

np.save('/dev/shm/valid_tchG3A_oof.npy', tchG3A_oof.astype(np.float16))
np.save('/dev/shm/valid_tchG3B_oof.npy', tchG3B_oof.astype(np.float16))
print('Saved 100% Pure OOF /dev/shm/valid_tchG3A_oof.npy and /dev/shm/valid_tchG3B_oof.npy!', flush=True)

