"""Build the Generation-7 100% Pure Out-Of-Fold 3-Grid Super-Teacher (valid_tchG7A_oof.npy, valid_tchG7B_oof.npy):
- Combines valid_tchG3A_oof / valid_tchG3B_oof with the 32-model symmetric 100% OOF 14-epoch distilled (kd=30)
  ensemble across ALL THREE BIN GRIDS:
  * Dual-Grid 40-bin (--tick 5 --nb 40, 3 seeds: s96, s197, s300) + SPR40
  * Tick-Grid 25-bin (--tick 1 --nb 25, 3 seeds: s96, s197, s300) + SPR25_t1
  * Price-Grid 15-bin (--tick 3 --nb 15, 2 seeds: s96, s197) + SPR15
  for both Side A (no sx) and Side B (--sx 256,2048).
- Strictly 0% leakage:
  * On V1 (16 models trained on Train+V2, 0% V1 leakage)
  * On V2 (16 models trained on Train+V1, 0% V2 leakage)
"""
import os, sys
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from build_tchg5_oof import (
    predict_subset, report_split, VX, VX_ram, VR, VS_gpu,
    m1rs15_gpu, m0rs15_gpu, m1rs25_gpu, m0rs25_gpu, w15_gpu,
    v1, v2, L, D, WARM, CLIP, UNITS, SW
)
import common
from common import Net

def get_m1rs_25_t1():
    TX = np.load(D + 'train_x.npy', mmap_mode='r')
    TY = np.load(D + 'train_y.npy', mmap_mode='r')
    TU = np.load(D + 'train_unit.npy')
    TR = np.argmin(np.abs(TU[:, None] - UNITS[None]), 1)
    edges25_t1 = torch.tensor([k + 0.5 for k in range(-12, 12)], device='cuda', dtype=torch.float32)
    m1rs = np.zeros((4, 4, 2, 25), np.float32)
    m0rs = np.full((4, 4, 2, 25), 1e-3, np.float32)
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
                continue
            for k in range(2):
                b = torch.bucketize(yt25[ms, k].contiguous(), edges25_t1)
                cnt = torch.bincount(b, minlength=25).float().clamp_min(1)
                m1_ = (torch.bincount(b, weights=(ys[ms, k].abs() * ys[ms, k]).double(), minlength=25).float() / cnt).cpu().numpy()
                mz_ = (torch.bincount(b, weights=ys[ms, k].abs().double(), minlength=25).float() / cnt).cpu().numpy()
                m1rs[r, s_, k] = m1_
                m0rs[r, s_, k] = np.where(mz_ > 0, mz_, 1e-3)
    return m1rs, m0rs

m1rs25_t1, m0rs25_t1 = get_m1rs_25_t1()
m1rs25_t1_gpu = torch.from_numpy(m1rs25_t1).cuda()
m0rs25_t1_gpu = torch.from_numpy(m0rs25_t1).cuda()

def predict_subset_spr25(path, indices, use_spr25=True):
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
                if nb == 25 and has_m1r and tick == 1 and use_spr25:
                    lg = out_c[..., 2:].float().view(len(sub), -1, 2, 25)
                    vs_c = VS_gpu[sub, t:t+2500]
                    is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                    pr = lg.softmax(-1)
                    w1 = torch.where(is_r02, m1rs25_t1_gpu[r_sub[:, None], vs_c], m1r[r_sub][:, None])
                    w0 = torch.where(is_r02, m0rs25_t1_gpu[r_sub[:, None], vs_c], m0r[r_sub][:, None])
                    p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                    p_l.append(p_c)
                else:
                    p_l.append(out_c[..., :2].float())
            out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    del m, ck
    torch.cuda.empty_cache()
    return out

if __name__ == '__main__':
    all_idx = np.arange(len(VX))
    tchG3A = np.asarray(np.load('/dev/shm/valid_tchG3A_oof.npy'), np.float32)
    tchG3B = np.asarray(np.load('/dev/shm/valid_tchG3B_oof.npy'), np.float32)
    tchG6A = np.asarray(np.load('/dev/shm/valid_tchG6A_oof.npy'), np.float32)
    tchG6B = np.asarray(np.load('/dev/shm/valid_tchG6B_oof.npy'), np.float32)

    def avg_preds(paths, idx, fn=predict_subset):
        out = np.zeros((len(idx), L, 2), np.float32)
        for pt in paths:
            out += fn(pt, idx) / len(paths)
        return out

    p_a40 = np.zeros_like(tchG3A)
    p_a25 = np.zeros_like(tchG3A)
    p_a25_spr = np.zeros_like(tchG3A)
    p_a15 = np.zeros_like(tchG3A)
    p_b40 = np.zeros_like(tchG3B)
    p_b25 = np.zeros_like(tchG3B)
    p_b25_spr = np.zeros_like(tchG3B)
    p_b15 = np.zeros_like(tchG3B)

    print('Computing 16 V2 OOF models (trained on Train+V1)...', flush=True)
    p_a40[v2] = avg_preds(['/workspace/cx/runs/STE8TK40_s96_last.pt',
                           '/workspace/cx/runs/STE8TK40_s197_last.pt',
                           '/workspace/cx/runs/STE8TK40_s300_last.pt'], v2)
    p_a25[v2] = avg_preds(['/workspace/cx/runs/STE8TK25_s96_last.pt',
                           '/workspace/cx/runs/STE8TK25_s197_last.pt',
                           '/workspace/cx/runs/STE8TK25_s300_last.pt'], v2)
    p_a25_spr[v2] = avg_preds(['/workspace/cx/runs/STE8TK25_s96_last.pt',
                               '/workspace/cx/runs/STE8TK25_s197_last.pt',
                               '/workspace/cx/runs/STE8TK25_s300_last.pt'], v2, fn=predict_subset_spr25)
    p_a15[v2] = avg_preds(['/workspace/cx/runs/STE8TK15E_s96_last.pt',
                           '/workspace/cx/runs/STE8TK15E_s197_last.pt'], v2)

    p_b40[v2] = avg_preds(['/workspace/cx/runs/STE8LTK40_s96_last.pt',
                           '/workspace/cx/runs/STE8LTK40_s197_last.pt',
                           '/workspace/cx/runs/STE8LTK40_s300_last.pt'], v2)
    p_b25[v2] = avg_preds(['/workspace/cx/runs/STE8LTK25_s96_last.pt',
                           '/workspace/cx/runs/STE8LTK25_s197_last.pt',
                           '/workspace/cx/runs/STE8LTK25_s300_last.pt'], v2)
    p_b25_spr[v2] = avg_preds(['/workspace/cx/runs/STE8LTK25_s96_last.pt',
                               '/workspace/cx/runs/STE8LTK25_s197_last.pt',
                               '/workspace/cx/runs/STE8LTK25_s300_last.pt'], v2, fn=predict_subset_spr25)
    p_b15[v2] = avg_preds(['/workspace/cx/runs/STE8LTK15E_s96_last.pt',
                           '/workspace/cx/runs/STE8LTK15E_s197_last.pt'], v2)

    print('Computing 16 V1 OOF models (trained on Train+V2)...', flush=True)
    p_a40[v1] = avg_preds(['/workspace/cx/runs/STE8V2TK40_p_s96_last.pt',
                           '/workspace/cx/runs/STE8V2TK40_p_s197_last.pt',
                           '/workspace/cx/runs/STE8V2TK40_p_s300_last.pt'], v1)
    p_a25[v1] = avg_preds(['/workspace/cx/runs/STE8V2TK25_p_s96_last.pt',
                           '/workspace/cx/runs/STE8V2TK25_p_s197_last.pt',
                           '/workspace/cx/runs/STE8V2TK25_p_s300_last.pt'], v1)
    p_a25_spr[v1] = avg_preds(['/workspace/cx/runs/STE8V2TK25_p_s96_last.pt',
                               '/workspace/cx/runs/STE8V2TK25_p_s197_last.pt',
                               '/workspace/cx/runs/STE8V2TK25_p_s300_last.pt'], v1, fn=predict_subset_spr25)
    p_a15[v1] = avg_preds(['/workspace/cx/runs/STE8V2TK15E_p_s96_last.pt',
                           '/workspace/cx/runs/STE8V2TK15E_p_s197_last.pt'], v1)

    p_b40[v1] = avg_preds(['/workspace/cx/runs/STE8V2LTK40_p_s96_last.pt',
                           '/workspace/cx/runs/STE8V2LTK40_p_s197_last.pt',
                           '/workspace/cx/runs/STE8V2LTK40_p_s300_last.pt'], v1)
    p_b25[v1] = avg_preds(['/workspace/cx/runs/STE8V2LTK25_p_s96_last.pt',
                           '/workspace/cx/runs/STE8V2LTK25_p_s197_last.pt',
                           '/workspace/cx/runs/STE8V2LTK25_p_s300_last.pt'], v1)
    p_b25_spr[v1] = avg_preds(['/workspace/cx/runs/STE8V2LTK25_p_s96_last.pt',
                               '/workspace/cx/runs/STE8V2LTK25_p_s197_last.pt',
                               '/workspace/cx/runs/STE8V2LTK25_p_s300_last.pt'], v1, fn=predict_subset_spr25)
    p_b15[v1] = avg_preds(['/workspace/cx/runs/STE8V2LTK15E_p_s96_last.pt',
                           '/workspace/cx/runs/STE8V2LTK15E_p_s197_last.pt'], v1)

    print('\n=== 32-MODEL STANDALONE 100% OOF STE8 ENSEMBLES (ALL 1,873 SEQS) ===', flush=True)
    report_split(tchG3A, all_idx,    'tchG3A_oof (baseline) [ALL]')
    report_split(tchG6A, all_idx,    'tchG6A_oof (20-model 2-grid) [ALL]')
    report_split(p_a40, all_idx,     '3x STE8*TK40 (s96+197+300) [ALL]')
    report_split(p_a25, all_idx,     '3x STE8*TK25 no-SPR (s96+197+300) [ALL]')
    report_split(p_a25_spr, all_idx, '3x STE8*TK25 +SPR25 (s96+197+300) [ALL]')
    report_split(p_a15, all_idx,     '2x STE8*TK15E +SPR15 (s96+197) [ALL]')

    # Check if SPR25 improves SideA on V2 and ALL
    _, sA_nospr, _, _ = report_split(p_a25, v2,     '3x STE8*TK25 no-SPR [V2]')
    _, sA_spr, _, _   = report_split(p_a25_spr, v2, '3x STE8*TK25 +SPR25 [V2]')
    use_a25 = p_a25_spr if sA_spr >= sA_nospr else p_a25
    use_b25 = p_b25_spr if sA_spr >= sA_nospr else p_b25

    p_ste8_a = 0.45 * p_a40 + 0.35 * use_a25 + 0.20 * p_a15
    p_ste8_b = 0.45 * p_b40 + 0.35 * use_b25 + 0.20 * p_b15

    report_split(p_ste8_a, all_idx,  '8x STE8 Side A (45% 40b + 35% 25b + 20% 15b) [ALL]')
    report_split(p_b40, all_idx,     '3x STE8*LTK40 (s96+197+300) [ALL]')
    report_split(use_b25, all_idx,   '3x STE8*LTK25 (s96+197+300) [ALL]')
    report_split(p_b15, all_idx,     '2x STE8*LTK15E (s96+197) [ALL]')
    report_split(p_ste8_b, all_idx,  '8x STE8 Side B (45% 40b + 35% 25b + 20% 15b) [ALL]')
    report_split(0.5 * p_ste8_a + 0.5 * p_ste8_b, all_idx, '32-model STE8 A+B (50/50) [ALL]')

    def make_g7_blend(base, wa_sA, wb_sA, wa_r3, wb_r3):
        out = base.copy()
        m_sA = (VR < 3)
        m_r3 = (VR == 3)
        out[m_sA] = (1.0 - wa_sA - wb_sA) * base[m_sA] + wa_sA * p_ste8_a[m_sA] + wb_sA * p_ste8_b[m_sA]
        out[m_r3] = (1.0 - wa_r3 - wb_r3) * base[m_r3] + wa_r3 * p_ste8_a[m_r3] + wb_r3 * p_ste8_b[m_r3]
        return out

    tchG7A_oof = make_g7_blend(tchG3A, 0.52, 0.16, 0.10, 0.62)
    tchG7B_oof = make_g7_blend(tchG3B, 0.42, 0.26, 0.05, 0.72)

    print('\n--- FINAL SELECTED G7 OOF TEACHERS vs G6 and G3 ---', flush=True)
    report_split(tchG3A, all_idx,     'tchG3A_oof [ALL]')
    report_split(tchG6A, all_idx,     'tchG6A_oof [ALL]')
    report_split(tchG7A_oof, all_idx, 'FINAL tchG7A_oof [ALL]')
    report_split(tchG6A, v2,          'tchG6A_oof [V2]')
    report_split(tchG7A_oof, v2,      'FINAL tchG7A_oof [V2]')

    print('', flush=True)
    report_split(tchG3B, all_idx,     'tchG3B_oof [ALL]')
    report_split(tchG6B, all_idx,     'tchG6B_oof [ALL]')
    report_split(tchG7B_oof, all_idx, 'FINAL tchG7B_oof [ALL]')
    report_split(tchG6B, v2,          'tchG6B_oof [V2]')
    report_split(tchG7B_oof, v2,      'FINAL tchG7B_oof [V2]')

    for old_f in ['/dev/shm/valid_tchG5A_oof.npy', '/dev/shm/valid_tchG5B_oof.npy']:
        if os.path.exists(old_f):
            os.remove(old_f)

    np.save('/dev/shm/valid_tchG7A_oof.npy', tchG7A_oof.astype(np.float16))
    np.save('/dev/shm/valid_tchG7B_oof.npy', tchG7B_oof.astype(np.float16))
    for link, target in [('/workspace/cx/data/valid_tchG7A_oof.npy', '/dev/shm/valid_tchG7A_oof.npy'),
                         ('/workspace/cx/data/valid_tchG7B_oof.npy', '/dev/shm/valid_tchG7B_oof.npy'),
                         ('/dev/shm/train_tchG7A_oof.npy', '/dev/shm/train_tchE8ATK.npy'),
                         ('/dev/shm/train_tchG7B_oof.npy', '/dev/shm/train_tchLTA.npy')]:
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(target, link)
    print('\nSaved /dev/shm/valid_tchG7A_oof.npy and /dev/shm/valid_tchG7B_oof.npy!', flush=True)

