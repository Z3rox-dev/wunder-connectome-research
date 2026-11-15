"""Evaluate all 12 G5_OOF vs G3_OOF F-step models on full Valid (1,873 seqs) with SPR40/SPR15
and package RT75a (2A + 3B) and RT75b (2A + 4B)."""
import os, sys, subprocess
os.environ['CX_FASTSCAN'] = '1'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from build_tchg5_oof import predict_subset, report_split, VX, VR, v1, v2

all_idx = np.arange(len(VX))

models = {
    # G3 Side A
    'PARF_G3_TK15E_s96':  '/workspace/cx/runs/PARF_G3_TK15E_s96_last.pt',
    'PARF_G3_TK25_s197':  '/workspace/cx/runs/PARF_G3_TK25_s197_last.pt',
    'PARF_G3B_TK40_s96':  '/workspace/cx/runs/PARF_G3B_TK40_s96_last.pt',
    'PARF_G3_TK40E_s197': '/workspace/cx/runs/PARF_G3_TK40E_s197_last.pt',
    'PARF_G3_TK40E_s300': '/workspace/cx/runs/PARF_G3_TK40E_s300_last.pt',
    # G5 Side A
    'PARF_G5_TK15E_s96':  '/workspace/cx/runs/PARF_G5_TK15E_s96_last.pt',
    'PARF_G5_TK25_s197':  '/workspace/cx/runs/PARF_G5_TK25_s197_last.pt',
    'PARF_G5_TK40_s96':   '/workspace/cx/runs/PARF_G5_TK40_s96_last.pt',
    'PARF_G5_TK40E_s197': '/workspace/cx/runs/PARF_G5_TK40E_s197_last.pt',
    'PARF_G5_TK40E_s300': '/workspace/cx/runs/PARF_G5_TK40E_s300_last.pt',
    # G3 Side B
    'QBRF_G3_TK40E_s96':  '/workspace/cx/runs/QBRF_G3_TK40E_s96_last.pt',
    'QBRF_G3_TK40E_s197': '/workspace/cx/runs/QBRF_G3_TK40E_s197_last.pt',
    'QBRF_G3_TK40E_s300': '/workspace/cx/runs/QBRF_G3_TK40E_s300_last.pt',
    'QBRF_G3_TK25_s197':  '/workspace/cx/runs/QBRF_G3_TK25_s197_last.pt',
    'QBRF_G3_TK25_s300':  '/workspace/cx/runs/QBRF_G3_TK25_s300_last.pt',
    'QBRF_G3_TK15E_s96':  '/workspace/cx/runs/QBRF_G3_TK15E_s96_last.pt',
    'LXRF_s96':           '/workspace/cx/runs/LX_s96F_last.pt',
    # G5 Side B
    'QBRF_G5_TK40E_s96':  '/workspace/cx/runs/QBRF_G5_TK40E_s96_last.pt',
    'QBRF_G5_TK40E_s197': '/workspace/cx/runs/QBRF_G5_TK40E_s197_last.pt',
    'QBRF_G5_TK40E_s300': '/workspace/cx/runs/QBRF_G5_TK40E_s300_last.pt',
    'QBRF_G5_TK25_s197':  '/workspace/cx/runs/QBRF_G5_TK25_s197_last.pt',
    'QBRF_G5_TK25_s300':  '/workspace/cx/runs/QBRF_G5_TK25_s300_last.pt',
    'QBRF_G5_TK15E_s96':  '/workspace/cx/runs/QBRF_G5_TK15E_s96_last.pt',
    'LXRF_G5_s96':        '/workspace/cx/runs/LXRF_G5_s96_last.pt',
}

P = {}
print('\n=== SINGLE MODEL EVALUATION ON FULL VALID (1,873 SEQS, SPR40/15) ===', flush=True)
for k, path in models.items():
    if os.path.exists(path):
        P[k] = predict_subset(path, all_idx)
        report_split(P[k], all_idx, k)
    else:
        print(f'MISSING: {k} ({path})', flush=True)

def combine_ab(p_a, p_b):
    out = p_a.copy()
    out[VR == 3] = p_b[VR == 3]
    return out

print('\n=== SIDE A CANDIDATE ENSEMBLES (2 MODELS) ===', flush=True)
cand_A = {
    'G3_2A (15E_s96 + 25_s197)':      0.5 * (P['PARF_G3_TK15E_s96'] + P['PARF_G3_TK25_s197']),
    'G5_2A (15E_s96 + 25_s197)':      0.5 * (P['PARF_G5_TK15E_s96'] + P['PARF_G5_TK25_s197']),
    'G5_2A (40_s96 + 15E_s96)':       0.5 * (P['PARF_G5_TK40_s96']  + P['PARF_G5_TK15E_s96']),
    'G5_2A (40E_s197 + 15E_s96)':     0.5 * (P['PARF_G5_TK40E_s197']+ P['PARF_G5_TK15E_s96']),
    'G5_2A (40E_s300 + 15E_s96)':     0.5 * (P['PARF_G5_TK40E_s300']+ P['PARF_G5_TK15E_s96']),
    'G5_2A (40_s96 + 25_s197)':       0.5 * (P['PARF_G5_TK40_s96']  + P['PARF_G5_TK25_s197']),
    'G5_2A (40_s96 + 40E_s197)':      0.5 * (P['PARF_G5_TK40_s96']  + P['PARF_G5_TK40E_s197']),
}
for name, pa in cand_A.items():
    report_split(pa, all_idx, name)

print('\n=== SIDE B CANDIDATE ENSEMBLES (3 MODELS & 4 MODELS) ===', flush=True)
cand_B = {
    'RT74a_3B (G3: 40_s197+25_s197+LX_old)':
        (P['QBRF_G3_TK40E_s197'] + P['QBRF_G3_TK25_s197'] + P['LXRF_s96']) / 3.0,
    'G5_3B_v1 (G5: 40_s300+25_s197+LX_old)':
        (P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK25_s197'] + P['LXRF_s96']) / 3.0,
    'G5_3B_v2 (G5: 40_s300+40_s197+25_s197)':
        (P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK40E_s197'] + P['QBRF_G5_TK25_s197']) / 3.0,
    'G5_3B_v3 (G5: 40_s300+40_s96+25_s197)':
        (P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK40E_s96'] + P['QBRF_G5_TK25_s197']) / 3.0,
    'G5_3B_v4 (G5: 40_s300+25_s300+LX_G5)':
        (P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK25_s300'] + P['LXRF_G5_s96']) / 3.0,
    'G5_3B_v5 (G5: 40_s300+40_s197+LX_old)':
        (P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK40E_s197'] + P['LXRF_s96']) / 3.0,
    'RT74b_4B (G3: 40_96+40_197+25_197+LX_old)':
        0.25 * (P['QBRF_G3_TK40E_s96'] + P['QBRF_G3_TK40E_s197'] + P['QBRF_G3_TK25_s197'] + P['LXRF_s96']),
    'G5_4B_v1 (G5: 40_96+40_197+40_300+25_197)':
        0.25 * (P['QBRF_G5_TK40E_s96'] + P['QBRF_G5_TK40E_s197'] + P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK25_s197']),
    'G5_4B_v2 (G5: 40_96+40_197+40_300+LX_old)':
        0.25 * (P['QBRF_G5_TK40E_s96'] + P['QBRF_G5_TK40E_s197'] + P['QBRF_G5_TK40E_s300'] + P['LXRF_s96']),
    'G5_4B_v3 (G5: 40_197+40_300+25_197+LX_old)':
        0.25 * (P['QBRF_G5_TK40E_s197'] + P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK25_s197'] + P['LXRF_s96']),
    'G5_4B_v4 (G5: 40_197+40_300+25_300+LX_G5)':
        0.25 * (P['QBRF_G5_TK40E_s197'] + P['QBRF_G5_TK40E_s300'] + P['QBRF_G5_TK25_s300'] + P['LXRF_G5_s96']),
}
for name, pb in cand_B.items():
    report_split(pb, all_idx, name)
