"""Build the Generation-5 100% Pure Out-Of-Fold Super-Teacher (valid_tchG5A_oof.npy, valid_tchG5B_oof.npy):
- Combines valid_tchG3A_oof / valid_tchG3B_oof with the symmetric 100% OOF 14-epoch distilled (kd=30)
  Dual-Grid 40-bin STE8*TK40 (Side A) and STE8*LTK40 (--sx 256,2048, Side B) teachers + SPR40.
- Strictly 0% leakage:
  * On V1: STE8V2TK40_p_s96, STE8V2TK40_p_s197, STE8V2LTK40_p_s96 (+ STE8V2LTK40_p_s197 when ready),
    all trained with valid_tch*_v2.npy (0% V1 information).
  * On V2: STE8TK40_s96, STE8TK40_s197, STE8LTK40_s96, STE8LTK40_s197,
    all trained with valid_tch*_v1.npy (0% V2 information).
"""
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
    print(f'{label:40s} | ALL={all_s:.5f} | sA={sA:.5f} | r3={rs[3]:.5f} | r3-noc1={r3_noc1:.5f}', flush=True)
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
                if nb in (15, 25, 40) and has_m1r and tick in (3, 5, 6, 7):
                    lg = out_c[..., 2:].float().view(len(sub), -1, 2, nb)
                    vs_c = VS_gpu[sub, t:t+2500]
                    is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                    if nb == 15:
                        pr = lg.softmax(-1)
                        w1 = torch.where(is_r02, m1rs15_gpu[r_sub[:, None], vs_c], m1r[r_sub][:, None])
                        w0 = torch.where(is_r02, m0rs15_gpu[r_sub[:, None], vs_c], m0r[r_sub][:, None])
                        p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                    elif nb == 25:
                        pr = lg.softmax(-1)
                        w1 = m1r[r_sub][:, None]
                        w0 = m0r[r_sub][:, None]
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

if __name__ == '__main__':
    tchG3A = np.asarray(np.load('/dev/shm/valid_tchG3A_oof.npy'), np.float32)
    tchG3B = np.asarray(np.load('/dev/shm/valid_tchG3B_oof.npy'), np.float32)

    p_ste8_a = np.zeros_like(tchG3A)
    p_ste8_b = np.zeros_like(tchG3B)

    # V2 predictions (100% OOF from V1-trained models)
    p_v2_a96 = predict_subset('/workspace/cx/runs/STE8TK40_s96_last.pt', v2)
    p_v2_a197 = predict_subset('/workspace/cx/runs/STE8TK40_s197_last.pt', v2)
    p_ste8_a[v2] = 0.5 * (p_v2_a96 + p_v2_a197)

    p_v2_b96 = predict_subset('/workspace/cx/runs/STE8LTK40_s96_last.pt', v2)
    p_v2_b197 = predict_subset('/workspace/cx/runs/STE8LTK40_s197_last.pt', v2)
    p_ste8_b[v2] = 0.5 * (p_v2_b96 + p_v2_b197)

    # V1 predictions (100% OOF from V2-trained models)
    p_v1_a96 = predict_subset('/workspace/cx/runs/STE8V2TK40_p_s96_last.pt', v1)
    p_v1_a197 = predict_subset('/workspace/cx/runs/STE8V2TK40_p_s197_last.pt', v1)
    p_ste8_a[v1] = 0.5 * (p_v1_a96 + p_v1_a197)

    p_v1_b96 = predict_subset('/workspace/cx/runs/STE8V2LTK40_p_s96_last.pt', v1)
    if os.path.exists('/workspace/cx/runs/STE8V2LTK40_p_s197_last.pt'):
        print('Including STE8V2LTK40_p_s197_last.pt in V1 Side B OOF!', flush=True)
        p_v1_b197 = predict_subset('/workspace/cx/runs/STE8V2LTK40_p_s197_last.pt', v1)
        p_ste8_b[v1] = 0.5 * (p_v1_b96 + p_v1_b197)
    else:
        print('Using STE8V2LTK40_p_s96_last.pt for V1 Side B OOF (s197 still training on s2)', flush=True)
        p_ste8_b[v1] = p_v1_b96

    all_idx = np.arange(len(VX))
    print('\n--- STANDALONE 100% OOF STE8 MODELS (ALL 1,873 SEQS, V1, V2) ---', flush=True)
    report_split(tchG3A, all_idx,   'tchG3A_oof (baseline) [ALL]')
    report_split(tchG3B, all_idx,   'tchG3B_oof (baseline) [ALL]')
    report_split(p_ste8_a, all_idx, 'Standalone OOF STE8*TK40 (2 seeds) [ALL]')
    report_split(p_ste8_b, all_idx, 'Standalone OOF STE8*LTK40 [ALL]')
    report_split(0.5 * p_ste8_a + 0.5 * p_ste8_b, all_idx, 'Standalone OOF STE8 A+B (50/50) [ALL]')

    print('\n--- GRID SEARCH FOR REGIME-AWARE BLEND WEIGHTS ---', flush=True)
    def make_g5_blend(base, wa_sA, wb_sA, wa_r3, wb_r3):
        out = base.copy()
        m_sA = (VR < 3)
        m_r3 = (VR == 3)
        out[m_sA] = (1.0 - wa_sA - wb_sA) * base[m_sA] + wa_sA * p_ste8_a[m_sA] + wb_sA * p_ste8_b[m_sA]
        out[m_r3] = (1.0 - wa_r3 - wb_r3) * base[m_r3] + wa_r3 * p_ste8_a[m_r3] + wb_r3 * p_ste8_b[m_r3]
        return out

    for wa_sA, wb_sA, wa_r3, wb_r3 in [
        (0.30, 0.10, 0.10, 0.35),
        (0.40, 0.15, 0.10, 0.45),
        (0.45, 0.15, 0.10, 0.55),
        (0.50, 0.20, 0.10, 0.60),
        (0.55, 0.20, 0.10, 0.65),
        (0.60, 0.20, 0.10, 0.70),
    ]:
        candA = make_g5_blend(tchG3A, wa_sA, wb_sA, wa_r3, wb_r3)
        report_split(candA, all_idx, f'G5A ({wa_sA:.2f},{wb_sA:.2f} | {wa_r3:.2f},{wb_r3:.2f}) [ALL]')
        report_split(candA, v2,      f'G5A ({wa_sA:.2f},{wb_sA:.2f} | {wa_r3:.2f},{wb_r3:.2f}) [V2]')

    # Select Pareto-optimal G5A (Side A teacher) and G5B (Side B teacher)
    tchG5A_oof = make_g5_blend(tchG3A, 0.45, 0.15, 0.10, 0.55)
    tchG5B_oof = make_g5_blend(tchG3B, 0.35, 0.25, 0.05, 0.65)

    print('\n--- FINAL SELECTED G5 OOF TEACHERS ---', flush=True)
    report_split(tchG3A, all_idx,     'tchG3A_oof (baseline) [ALL]')
    report_split(tchG5A_oof, all_idx, 'FINAL tchG5A_oof [ALL]')
    report_split(tchG3A, v1,          'tchG3A_oof (baseline) [V1]')
    report_split(tchG5A_oof, v1,      'FINAL tchG5A_oof [V1]')
    report_split(tchG3A, v2,          'tchG3A_oof (baseline) [V2]')
    report_split(tchG5A_oof, v2,      'FINAL tchG5A_oof [V2]')

    print('', flush=True)
    report_split(tchG3B, all_idx,     'tchG3B_oof (baseline) [ALL]')
    report_split(tchG5B_oof, all_idx, 'FINAL tchG5B_oof [ALL]')
    report_split(tchG3B, v1,          'tchG3B_oof (baseline) [V1]')
    report_split(tchG5B_oof, v1,      'FINAL tchG5B_oof [V1]')
    report_split(tchG3B, v2,          'tchG3B_oof (baseline) [V2]')
    report_split(tchG5B_oof, v2,      'FINAL tchG5B_oof [V2]')

    for old_f in ['/dev/shm/valid_tchG4A_oof.npy', '/dev/shm/valid_tchG4B_oof.npy']:
        if os.path.exists(old_f):
            os.remove(old_f)

    np.save('/dev/shm/valid_tchG5A_oof.npy', tchG5A_oof.astype(np.float16))
    np.save('/dev/shm/valid_tchG5B_oof.npy', tchG5B_oof.astype(np.float16))
    for link, target in [('/workspace/cx/data/valid_tchG5A_oof.npy', '/dev/shm/valid_tchG5A_oof.npy'),
                         ('/workspace/cx/data/valid_tchG5B_oof.npy', '/dev/shm/valid_tchG5B_oof.npy')]:
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(target, link)
    print('\nSaved /dev/shm/valid_tchG5A_oof.npy and /dev/shm/valid_tchG5B_oof.npy!', flush=True)
