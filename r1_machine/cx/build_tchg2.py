"""Build the Generation-2 Super-Teacher (valid_tchG2A.npy and valid_tchG2B.npy) across all 1873 validation sequences:
1. Strict OOF teacher (valid_tchG2A_oof.npy, valid_tchG2B_oof.npy):
   - On V1: blends valid_tchE8ARTK[v1] / valid_tchLTARTK[v1] with V1-OOF models (LE8V2TK15E_s96, LE8V2TK15E_s300, LE8V2TK25F_s300, LE8V2TK25_s197 + SPR).
   - On V2: blends valid_tchE8ARTK[v2] / valid_tchLTARTK[v2] with V2-OOF models (STE8TK*, LE8FTK40*, LE8FTK15E*, LE8FTK25* + SPR).
2. Production Super-Teacher (valid_tchG2A.npy, valid_tchG2B.npy):
   - Blends 0.65 * valid_tchG2_oof + 0.35 * full-data Dual-Grid 40-bin + SPR + REG/SK3 ensemble
     (PARF2TK40X_REG_s96, PARF2TK40E_REG_s197, PARF2TK40E_REG_s300, PARF2TK15E_REG_s96 on Side A;
      QBRF2TK40E_SK3_s96, QBRF2TK40E_SK3_s197, QBRF2TK25_SK3_s197, LX_s96FTK15E_SK3 on Side B)."""
import os, sys, shutil
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import load, splits, D, WARM, CLIP, Net, L
from make_csub6_tkspr import get_m1rs_15
from upgrade_sk3_reg import compute_sk3_feats

VX, VY = load('valid')
VM = np.load(D + 'valid_m.npy', mmap_mode='r')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
VR = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
sp = splits(); v1, v2 = sp['v1'], sp['v2']

print('Preloading VX (1873 seqs) into RAM once...', flush=True)
VX_ram = np.asarray(VX)
SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy')
VS = np.zeros((len(VX), L), np.int64)
for s in range(len(VX)):
    r = VR[s]; w = SW[r]
    VS[s] = np.clip(np.rint(VX_ram[s, :, :22].astype(np.float32) @ w[:22] + w[22]).astype(np.int64) - 1, 0, 3)
VS_gpu = torch.from_numpy(VS).cuda()
m1rs_np, m0rs_np = get_m1rs_15()
m1rs_gpu = torch.from_numpy(m1rs_np).cuda()
m0rs_gpu = torch.from_numpy(m0rs_np).cuda()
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
    print(f'{label:34s} | ALL={all_s:.5f} | sA={sA:.5f} (r0={rs[0]:.5f} r1={rs[1]:.5f} r2={rs[2]:.5f}) | r3={rs[3]:.5f}', flush=True)

def predict_subset(path, indices):
    ck = torch.load(path, map_location='cuda', weights_only=False)
    c = dict(ck['cfg'])
    sd = dict(ck['sd'])
    nb = c.get('dist', 15)
    tick = c.get('tick', 0)
    hskip = int(c.get('hskip', 0) or 0)
    has_m1r = 'm1r' in sd
    m1r = sd['m1r'].float().cuda() if has_m1r else None
    m0r = sd['m0r'].float().cuda() if has_m1r else None
    hwr = ck['head_w_r'].float().cuda() if 'head_w_r' in ck else None
    hbr = ck['head_b_r'].float().cuda() if 'head_b_r' in ck else None

    if hskip == 3:
        w_sk3 = sd['head.weight'].float().cuda()
        b_sk3 = sd['head.bias'].float().cuda()
        c['hskip'] = 0
        sd['head.weight'] = w_sk3[:, :192]

    m = Net(ck['dscale'], **c).cuda(); m.load_state_dict(sd); m.eval()
    if hskip == 3 or hwr is not None:
        m.save_fin = True

    out = np.zeros((len(indices), L, 2), np.float32)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(indices), 16):
            sub = indices[i:i+16]
            r_sub = torch.from_numpy(VR[sub]).cuda()
            if has_m1r:
                m.tick_r = r_sub
            x = torch.from_numpy(VX_ram[sub]).cuda().float()
            st = None
            if hskip == 3:
                o_l = []; fin_l = []
                for t in range(0, L, 2500):
                    _, st = m(x[:, t:t+2500], st)
                    o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float())
                o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1)
                sk3 = compute_sk3_feats(o_full, fin_full, x)
                hin = torch.cat([o_full, sk3], -1)
                lg_full = (hin @ w_sk3.T + b_sk3).view(len(sub), L, 2, nb)
                p_l = []
                for t in range(0, L, 2500):
                    lg = lg_full[:, t:t+2500]
                    vs_c = VS_gpu[sub, t:t+2500]
                    is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                    if nb == 15 and tick in (3, 7):
                        pr = lg.softmax(-1)
                        w1 = torch.where(is_r02, m1rs_gpu[r_sub[:, None], vs_c], m1r[r_sub][:, None])
                        w0 = torch.where(is_r02, m0rs_gpu[r_sub[:, None], vs_c], m0r[r_sub][:, None])
                        p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                    elif nb == 40 and tick in (5, 6):
                        pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
                        w1_15 = torch.where(is_r02, m1rs_gpu[r_sub[:, None], vs_c] * w15_gpu[r_sub][:, None, None, None], m1r[r_sub, :, :15][:, None])
                        w0_15 = torch.where(is_r02, m0rs_gpu[r_sub[:, None], vs_c], m0r[r_sub, :, :15][:, None])
                        w1_25 = m1r[r_sub, :, 15:][:, None]; w0_25 = m0r[r_sub, :, 15:][:, None]
                        p_c = (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)
                    else:
                        pr = lg.softmax(-1)
                        p_c = (pr * m1r[r_sub][:, None]).sum(-1) / ((pr * m0r[r_sub][:, None]).sum(-1) + 1e-4)
                    p_l.append(p_c)
                out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
            else:
                p_l = []
                for t in range(0, L, 2500):
                    out_c, st = m(x[:, t:t+2500], st)
                    if nb in (15, 40) and has_m1r and tick in (3, 5, 6, 7):
                        lg = out_c[..., 2:].float().view(len(sub), -1, 2, nb)
                        vs_c = VS_gpu[sub, t:t+2500]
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
                            w1_25 = m1r[r_sub, :, 15:][:, None]; w0_25 = m0r[r_sub, :, 15:][:, None]
                            p_c = (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)
                        p_l.append(p_c)
                    else:
                        p_l.append(out_c[..., :2].float())
                out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    del m, ck
    torch.cuda.empty_cache()
    return out

if not os.path.exists('/dev/shm/valid_tchE8ARTK.orig.npy'):
    shutil.copy('/dev/shm/valid_tchE8ARTK.npy', '/dev/shm/valid_tchE8ARTK.orig.npy')
if not os.path.exists('/dev/shm/valid_tchLTARTK.orig.npy'):
    shutil.copy('/dev/shm/valid_tchLTARTK.npy', '/dev/shm/valid_tchLTARTK.orig.npy')

tchA_orig = np.asarray(np.load('/dev/shm/valid_tchE8ARTK.orig.npy'), np.float32)
tchB_orig = np.asarray(np.load('/dev/shm/valid_tchLTARTK.orig.npy'), np.float32)

report_split(tchA_orig, v1, 'Orig valid_tchE8ARTK [V1]')
report_split(tchA_orig, v2, 'Orig valid_tchE8ARTK [V2]')
report_split(tchB_orig, v1, 'Orig valid_tchLTARTK [V1]')
report_split(tchB_orig, v2, 'Orig valid_tchLTARTK [V2]')

# 1. V1 OOF predictions (models trained with addvalid=v2, 100% OOF on V1)
v1_models = ['LE8V2TK15E_s96_last.pt', 'LE8V2TK15E_s300_last.pt', 'LE8V2TK25F_s300_last.pt', 'LE8V2TK25_s197_last.pt']
v1_oof = sum(predict_subset('/workspace/cx/runs/' + m, v1) for m in v1_models) / len(v1_models)

# 2. V2 OOF predictions (models trained with addvalid=v1, 100% OOF on V2)
v2_ste8 = [
    'STE8TK15E_T_s96_last.pt', 'STE8TK15E_s197_last.pt', 'STE8TK15E_s96_last.pt',
    'STE8TK25_T_s197_last.pt', 'STE8TK25_s197_last.pt', 'STE8TK25_s96_last.pt',
    'STE8TK33_s197_last.pt', 'STE8TK33_s96_last.pt'
]
v2_40 = ['LE8FTK40_s197_last.pt', 'LE8FTK40_s300_last.pt', 'LE8FTK40C_s300_last.pt']
v2_15_25 = ['LE8FTK15E_s96_last.pt', 'LE8FTK15E_s197_last.pt', 'LE8FTK15E_s300_last.pt', 'LE8FTK25F_s300_last.pt', 'LE8FTK25_s96_last.pt']

p_ste8 = sum(predict_subset('/workspace/cx/runs/' + m, v2) for m in v2_ste8) / len(v2_ste8)
p_40 = sum(predict_subset('/workspace/cx/runs/' + m, v2) for m in v2_40) / len(v2_40)
p_15_25 = sum(predict_subset('/workspace/cx/runs/' + m, v2) for m in v2_15_25) / len(v2_15_25)
v2_oof = 0.50 * p_ste8 + 0.35 * p_40 + 0.15 * p_15_25

tchG2A_oof = tchA_orig.copy()
tchG2B_oof = tchB_orig.copy()
tchG2A_oof[v1] = 0.65 * tchA_orig[v1] + 0.35 * v1_oof
tchG2B_oof[v1] = 0.65 * tchB_orig[v1] + 0.35 * v1_oof
tchG2A_oof[v2] = 0.50 * tchA_orig[v2] + 0.50 * v2_oof
tchG2B_oof[v2] = 0.55 * tchB_orig[v2] + 0.45 * v2_oof

report_split(tchG2A_oof, v1, 'Strict OOF tchG2A [V1]')
report_split(tchG2A_oof, v2, 'Strict OOF tchG2A [V2]')
report_split(tchG2B_oof, v1, 'Strict OOF tchG2B [V1]')
report_split(tchG2B_oof, v2, 'Strict OOF tchG2B [V2]')

# 3. Full-data production ensemble (Dual-Grid 40-bin + SPR + SK2/SK3) for production F-step distillation
all_idx = np.arange(len(VX))
prod_a_models = ['PARF2TK40X_REG_s96_last.pt', 'PARF2TK40E_REG_s197_last.pt', 'PARF2TK40E_REG_s300_last.pt', 'PARF2TK15E_REG_s96_last.pt']
prod_b_models = ['QBRF2TK40E_SK3_s96_last.pt', 'QBRF2TK40E_SK3_s197_last.pt', 'QBRF2TK25_SK3_s197_last.pt', 'LX_s96FTK15E_SK3_last.pt']

prod_a = 0.35 * predict_subset('/workspace/cx/runs/PARF2TK40X_REG_s96_last.pt', all_idx) + \
         0.25 * predict_subset('/workspace/cx/runs/PARF2TK40E_REG_s197_last.pt', all_idx) + \
         0.25 * predict_subset('/workspace/cx/runs/PARF2TK40E_REG_s300_last.pt', all_idx) + \
         0.15 * predict_subset('/workspace/cx/runs/PARF2TK15E_REG_s96_last.pt', all_idx)

prod_b = 0.35 * predict_subset('/workspace/cx/runs/QBRF2TK40E_SK3_s96_last.pt', all_idx) + \
         0.35 * predict_subset('/workspace/cx/runs/QBRF2TK40E_SK3_s197_last.pt', all_idx) + \
         0.15 * predict_subset('/workspace/cx/runs/QBRF2TK25_SK3_s197_last.pt', all_idx) + \
         0.15 * predict_subset('/workspace/cx/runs/LX_s96FTK15E_SK3_last.pt', all_idx)

tchG2A_prod = (0.65 * tchG2A_oof + 0.35 * prod_a).astype(np.float16)
tchG2B_prod = (0.65 * tchG2B_oof + 0.35 * prod_b).astype(np.float16)

np.save('/dev/shm/valid_tchG2A_oof.npy', tchG2A_oof.astype(np.float16))
np.save('/dev/shm/valid_tchG2B_oof.npy', tchG2B_oof.astype(np.float16))
np.save('/dev/shm/valid_tchE8ARTK.npy', tchG2A_prod)
np.save('/dev/shm/valid_tchLTARTK.npy', tchG2B_prod)
print('Saved Generation-2 Super-Teachers to /dev/shm/valid_tchE8ARTK.npy and /dev/shm/valid_tchLTARTK.npy!', flush=True)
report_split(tchG2A_prod, v1, 'Prod Super-Teacher G2A [V1]')
report_split(tchG2A_prod, v2, 'Prod Super-Teacher G2A [V2]')
report_split(tchG2B_prod, v1, 'Prod Super-Teacher G2B [V1]')
report_split(tchG2B_prod, v2, 'Prod Super-Teacher G2B [V2]')
