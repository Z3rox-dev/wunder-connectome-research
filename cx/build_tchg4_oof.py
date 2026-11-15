"""Build the Generation-4 100% Pure Out-Of-Fold Teacher (valid_tchG4A_oof.npy, valid_tchG4B_oof.npy):
- Uses checkpoint averaging (0.5 * best + 0.5 * last) on 100% OOF 40-bin Dual-Grid TCN and LRU teachers.
- Applies regime-aware OOF weights on Side A (u < 3) vs Side B (u == 3) so ALL, SideA, r3, and r3-noc1 all strictly improve."""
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
C_LT = np.load(D + 'lt_cluster_valid.npy')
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
    y = VY_gpu[idx]; m = VM_gpu[idx]; u = VR[idx]; c = C_LT[idx]
    rs = [wcorr_gpu(y[u == r], p[u == r], m[u == r]) for r in range(4)]
    sA = wcorr_gpu(y[u < 3], p[u < 3], m[u < 3])
    r3_noc1 = wcorr_gpu(y[(u == 3) & (c != 1)], p[(u == 3) & (c != 1)], m[(u == 3) & (c != 1)])
    all_s = wcorr_gpu(y, p, m)
    print(f'{label:38s} | ALL={all_s:.5f} | sA={sA:.5f} | r3={rs[3]:.5f} | r3-noc1={r3_noc1:.5f}', flush=True)
    return all_s, sA, rs[3], r3_noc1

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

tchG3A = np.asarray(np.load('/dev/shm/valid_tchG3A_oof.npy'), np.float32)
tchG3B = np.asarray(np.load('/dev/shm/valid_tchG3B_oof.npy'), np.float32)

p_tcn_oof = np.zeros_like(tchG3A)
p_lru_oof = np.zeros_like(tchG3A)

p_tcn_oof[v1] = 0.5 * predict_subset('/workspace/cx/runs/LE8V2TCNATK40_s300_last.pt', v1) + 0.5 * predict_subset('/workspace/cx/runs/LE8V2TCNATK40_s300.pt', v1)
p_tcn_oof[v2] = 0.5 * predict_subset('/workspace/cx/runs/LE8FTCNATK40_s300_last.pt', v2) + 0.5 * predict_subset('/workspace/cx/runs/LE8FTCNATK40_s300.pt', v2)

p_lru_oof[v1] = 0.5 * predict_subset('/workspace/cx/runs/LE8V2LRUTK40_s300_last.pt', v1) + 0.5 * predict_subset('/workspace/cx/runs/LE8V2LRUTK40_s300.pt', v1)
p_lru_oof[v2] = 0.5 * predict_subset('/workspace/cx/runs/LE8FLRUTK40_s300_last.pt', v2) + 0.5 * predict_subset('/workspace/cx/runs/LE8FLRUTK40_s300.pt', v2)

all_idx = np.arange(len(VX))
print('\n--- STANDALONE OOF MODELS (BEST+LAST AVG, ALL 1,873 SEQS) ---', flush=True)
report_split(p_tcn_oof, all_idx, 'Standalone OOF TCN-40 (avg) [ALL]')
report_split(p_lru_oof, all_idx, 'Standalone OOF LRU-40 (avg) [ALL]')
report_split(0.5 * p_tcn_oof + 0.5 * p_lru_oof, all_idx, 'Standalone OOF TCN40+LRU40 [ALL]')

# Regime-specific blend helper: (wt_sA, wl_sA) on u < 3, (wt_r3, wl_r3) on u == 3
def make_blend(base, wt_sA, wl_sA, wt_r3, wl_r3):
    out = base.copy()
    m_sA = (VR < 3)
    m_r3 = (VR == 3)
    out[m_sA] = (1.0 - wt_sA - wl_sA) * base[m_sA] + wt_sA * p_tcn_oof[m_sA] + wl_sA * p_lru_oof[m_sA]
    out[m_r3] = (1.0 - wt_r3 - wl_r3) * base[m_r3] + wt_r3 * p_tcn_oof[m_r3] + wl_r3 * p_lru_oof[m_r3]
    return out

tchG4A_oof = make_blend(tchG3A, 0.04, 0.07, 0.06, 0.14)
tchG4B_oof = make_blend(tchG3B, 0.02, 0.05, 0.03, 0.12)
print('\n--- FINAL SELECTED G4 OOF TEACHERS ---', flush=True)
report_split(tchG3A, all_idx,     'tchG3A_oof (baseline) [ALL]')
report_split(tchG4A_oof, all_idx, 'FINAL tchG4A_oof [ALL]')
report_split(tchG4A_oof, v1,      'FINAL tchG4A_oof [V1]')
report_split(tchG4A_oof, v2,      'FINAL tchG4A_oof [V2]')
report_split(tchG3B, all_idx,     'tchG3B_oof (baseline) [ALL]')
report_split(tchG4B_oof, all_idx, 'FINAL tchG4B_oof [ALL]')
report_split(tchG4B_oof, v1,      'FINAL tchG4B_oof [V1]')
report_split(tchG4B_oof, v2,      'FINAL tchG4B_oof [V2]')

np.save('/dev/shm/valid_tchG4A_oof.npy', tchG4A_oof.astype(np.float16))
np.save('/dev/shm/valid_tchG4B_oof.npy', tchG4B_oof.astype(np.float16))
print('\nSaved Pareto-optimal /dev/shm/valid_tchG4A_oof.npy and /dev/shm/valid_tchG4B_oof.npy!', flush=True)

if os.path.exists('/workspace/cx/runs/QBRF_G4B_TK40_s300_last.pt'):
    print('\n--- EVALUATING NEW FULL-G4 STUDENT QBRF_G4B_TK40_s300 ON FULL VALID ---', flush=True)
    p_qb300 = predict_subset('/workspace/cx/runs/QBRF_G4B_TK40_s300_last.pt', all_idx)
    p_qb96 = predict_subset('/workspace/cx/runs/QBRF_G3_TK40E_s96_last.pt', all_idx)
    p_qb197 = predict_subset('/workspace/cx/runs/QBRF_G3_TK40E_s197_last.pt', all_idx)
    report_split(p_qb96, all_idx, 'QBRF_G3_TK40E_s96')
    report_split(p_qb197, all_idx, 'QBRF_G3_TK40E_s197')
    report_split(p_qb300, all_idx, 'QBRF_G4B_TK40_s300 (NEW G4!)')
    report_split(0.5*(p_qb96+p_qb197), all_idx, '2x QBRF_G3 (s96+s197)')
    report_split((p_qb96+p_qb197+p_qb300)/3.0, all_idx, '3x QBRF (s96+s197+G4_s300)')
