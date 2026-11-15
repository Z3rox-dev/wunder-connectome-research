"""Build the Generation-6 100% Pure Out-Of-Fold Super-Teacher (valid_tchG6A_oof.npy, valid_tchG6B_oof.npy):
- Combines valid_tchG3A_oof / valid_tchG3B_oof with the 20-model symmetric 100% OOF 14-epoch distilled (kd=30)
  ensemble across BOTH Dual-Grid 40-bin (3 seeds: s96, s197, s300) AND 25-bin (2 seeds: s96, s197),
  for both Side A (no sx) and Side B (--sx 256,2048).
- Strictly 0% leakage:
  * On V1 (10 models):
    - Side A 40-bin: STE8V2TK40_p_s96, STE8V2TK40_p_s197, STE8V2TK40_p_s300
    - Side A 25-bin: STE8V2TK25_p_s96, STE8V2TK25_p_s197
    - Side B 40-bin: STE8V2LTK40_p_s96, STE8V2LTK40_p_s197, STE8V2LTK40_p_s300
    - Side B 25-bin: STE8V2LTK25_p_s96, STE8V2LTK25_p_s197
  * On V2 (10 models):
    - Side A 40-bin: STE8TK40_s96, STE8TK40_s197, STE8TK40_s300
    - Side A 25-bin: STE8TK25_s96, STE8TK25_s197
    - Side B 40-bin: STE8LTK40_s96, STE8LTK40_s197, STE8LTK40_s300
    - Side B 25-bin: STE8LTK25_s96, STE8LTK25_s197
"""
import os, sys
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from build_tchg5_oof import predict_subset, report_split, VX, VR, v1, v2, L

all_idx = np.arange(len(VX))
tchG3A = np.asarray(np.load('/dev/shm/valid_tchG3A_oof.npy'), np.float32)
tchG3B = np.asarray(np.load('/dev/shm/valid_tchG3B_oof.npy'), np.float32)
tchG5A = np.asarray(np.load('/dev/shm/valid_tchG5A_oof.npy'), np.float32)
tchG5B = np.asarray(np.load('/dev/shm/valid_tchG5B_oof.npy'), np.float32)

def avg_preds(paths, idx):
    out = np.zeros((len(idx), L, 2), np.float32)
    for pt in paths:
        out += predict_subset(pt, idx) / len(paths)
    return out

p_a40 = np.zeros_like(tchG3A)
p_a25 = np.zeros_like(tchG3A)
p_b40 = np.zeros_like(tchG3B)
p_b25 = np.zeros_like(tchG3B)

print('Computing 10 V2 OOF models (trained on Train+V1)...', flush=True)
p_a40[v2] = avg_preds(['/workspace/cx/runs/STE8TK40_s96_last.pt',
                       '/workspace/cx/runs/STE8TK40_s197_last.pt',
                       '/workspace/cx/runs/STE8TK40_s300_last.pt'], v2)
p_a25[v2] = avg_preds(['/workspace/cx/runs/STE8TK25_s96_last.pt',
                       '/workspace/cx/runs/STE8TK25_s197_last.pt'], v2)
p_b40[v2] = avg_preds(['/workspace/cx/runs/STE8LTK40_s96_last.pt',
                       '/workspace/cx/runs/STE8LTK40_s197_last.pt',
                       '/workspace/cx/runs/STE8LTK40_s300_last.pt'], v2)
p_b25[v2] = avg_preds(['/workspace/cx/runs/STE8LTK25_s96_last.pt',
                       '/workspace/cx/runs/STE8LTK25_s197_last.pt'], v2)

print('Computing 10 V1 OOF models (trained on Train+V2)...', flush=True)
p_a40[v1] = avg_preds(['/workspace/cx/runs/STE8V2TK40_p_s96_last.pt',
                       '/workspace/cx/runs/STE8V2TK40_p_s197_last.pt',
                       '/workspace/cx/runs/STE8V2TK40_p_s300_last.pt'], v1)
p_a25[v1] = avg_preds(['/workspace/cx/runs/STE8V2TK25_p_s96_last.pt',
                       '/workspace/cx/runs/STE8V2TK25_p_s197_last.pt'], v1)
p_b40[v1] = avg_preds(['/workspace/cx/runs/STE8V2LTK40_p_s96_last.pt',
                       '/workspace/cx/runs/STE8V2LTK40_p_s197_last.pt',
                       '/workspace/cx/runs/STE8V2LTK40_p_s300_last.pt'], v1)
p_b25[v1] = avg_preds(['/workspace/cx/runs/STE8V2LTK25_p_s96_last.pt',
                       '/workspace/cx/runs/STE8V2LTK25_p_s197_last.pt'], v1)

p_ste8_a = 0.60 * p_a40 + 0.40 * p_a25
p_ste8_b = 0.60 * p_b40 + 0.40 * p_b25

print('\n=== 20-MODEL STANDALONE 100% OOF STE8 ENSEMBLES (ALL 1,873 SEQS) ===', flush=True)
report_split(tchG3A, all_idx,   'tchG3A_oof (baseline) [ALL]')
report_split(tchG5A, all_idx,   'tchG5A_oof (8-model 40b) [ALL]')
report_split(p_a40, all_idx,    '3x STE8*TK40 (s96+197+300) [ALL]')
report_split(p_a25, all_idx,    '2x STE8*TK25 (s96+197) [ALL]')
report_split(p_ste8_a, all_idx, '5x STE8 Side A (60% 40b + 40% 25b) [ALL]')
report_split(p_b40, all_idx,    '3x STE8*LTK40 (s96+197+300) [ALL]')
report_split(p_b25, all_idx,    '2x STE8*LTK25 (s96+197) [ALL]')
report_split(p_ste8_b, all_idx, '5x STE8 Side B (60% 40b + 40% 25b) [ALL]')
report_split(0.5 * p_ste8_a + 0.5 * p_ste8_b, all_idx, '20-model STE8 A+B (50/50) [ALL]')

def make_g6_blend(base, wa_sA, wb_sA, wa_r3, wb_r3):
    out = base.copy()
    m_sA = (VR < 3)
    m_r3 = (VR == 3)
    out[m_sA] = (1.0 - wa_sA - wb_sA) * base[m_sA] + wa_sA * p_ste8_a[m_sA] + wb_sA * p_ste8_b[m_sA]
    out[m_r3] = (1.0 - wa_r3 - wb_r3) * base[m_r3] + wa_r3 * p_ste8_a[m_r3] + wb_r3 * p_ste8_b[m_r3]
    return out

tchG6A_oof = make_g6_blend(tchG3A, 0.50, 0.15, 0.10, 0.60)
tchG6B_oof = make_g6_blend(tchG3B, 0.40, 0.25, 0.05, 0.70)

print('\n--- FINAL SELECTED G6 OOF TEACHERS vs G5 and G3 ---', flush=True)
report_split(tchG3A, all_idx,     'tchG3A_oof [ALL]')
report_split(tchG5A, all_idx,     'tchG5A_oof [ALL]')
report_split(tchG6A_oof, all_idx, 'FINAL tchG6A_oof [ALL]')
report_split(tchG5A, v2,          'tchG5A_oof [V2]')
report_split(tchG6A_oof, v2,      'FINAL tchG6A_oof [V2]')

print('', flush=True)
report_split(tchG3B, all_idx,     'tchG3B_oof [ALL]')
report_split(tchG5B, all_idx,     'tchG5B_oof [ALL]')
report_split(tchG6B_oof, all_idx, 'FINAL tchG6B_oof [ALL]')
report_split(tchG5B, v2,          'tchG5B_oof [V2]')
report_split(tchG6B_oof, v2,      'FINAL tchG6B_oof [V2]')

np.save('/dev/shm/valid_tchG6A_oof.npy', tchG6A_oof.astype(np.float16))
np.save('/dev/shm/valid_tchG6B_oof.npy', tchG6B_oof.astype(np.float16))
for link, target in [('/workspace/cx/data/valid_tchG6A_oof.npy', '/dev/shm/valid_tchG6A_oof.npy'),
                     ('/workspace/cx/data/valid_tchG6B_oof.npy', '/dev/shm/valid_tchG6B_oof.npy'),
                     ('/dev/shm/train_tchG6A_oof.npy', '/dev/shm/train_tchE8ATK.npy'),
                     ('/dev/shm/train_tchG6B_oof.npy', '/dev/shm/train_tchLTA.npy')]:
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(target, link)
print('\nSaved /dev/shm/valid_tchG6A_oof.npy and /dev/shm/valid_tchG6B_oof.npy!', flush=True)

