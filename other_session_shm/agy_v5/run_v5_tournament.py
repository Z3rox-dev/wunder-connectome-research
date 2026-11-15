"""Step 2C Full OOS Specialist Tournament (`tr_hold` 400 + `V2` 937 `glob_noc1`, RandomState(5) Bn=1000).
Compares Gen-2 RG/GLA/MinGRU + s2 CT6/HZ/Mirrored RG/GLA/MinGRU specialists and multi-family ensembles
against OOS_RT118_6s (0.63889 | 0.70262 | 0.73103) and OOS_RT118_f.
"""
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, '/dev/shm/agy_spec')
from assemble_oos import assemble, PH, PV

PY = '/venv/main/bin/python'
HJ = '/workspace/cx/agy_exp/fx_hj.py'
V2J = '/workspace/cx/agy_exp/eval_v2_agy.py'

R0_S = 'AGY_SPC4_s197_r0_w55_soup3'
R1_S = [('AGY_SPC4M_r1_w0_soup3', 0.50), ('AGY_SPC4_s197_r1_w0_soup3', 0.50)]
R2_6S = [('AGY_SPC4M_r2_w35_soup3', 1.00)]
R2_7S = [('AGY_SPC4M_r2_w35_soup3', 0.60), ('AGY_SPC4_s197_r2_w35_soup3', 0.40)]
R3_6S = [('AGY_SPC6_r3_w85_soup3', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)]

CFG_MAP = dict([
    # Baselines at matching w15=[0.55,0.00,0.35,0.85]
    ('V5_BASE_6s', (R0_S, 0.85, R1_S, R2_6S, R3_6S)),
    ('V5_BASE_7s', (R0_S, 0.85, R1_S, R2_7S, R3_6S)),

    # --- Group A1: Isolated single r3 RG variants vs V5_BASE_6s ---
    ('V5_ISO_r3_G2RG_s3', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)])),
    ('V5_ISO_r3_G2RG_s2', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_kd20_soup2', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)])),
    ('V5_ISO_r3_RGhz12', (R0_S, 0.85, R1_S, R2_6S, [('OOS_SPC6_r3_kd12_hz_s96', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)])),
    ('V5_ISO_r3_RGs197_12', (R0_S, 0.85, R1_S, R2_6S, [('OOS_SPC4_s197_r3_kd12', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)])),
    ('V5_ISO_r3_RGMir15', (R0_S, 0.85, R1_S, R2_6S, [('OOS_SPC4M_r3_kd15_s96', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)])),

    # --- Group A2: Isolated single r3 GLA + MinGRU variants vs V5_BASE_6s ---
    ('V5_ISO_r3_G2GLA_s3', (R0_S, 0.85, R1_S, R2_6S, [('AGY_SPC6_r3_w85_soup3', 0.55), ('OOS_G2_GLA_r3_soup3', 0.45)])),
    ('V5_ISO_r3_G2GLA_s2', (R0_S, 0.85, R1_S, R2_6S, [('AGY_SPC6_r3_w85_soup3', 0.55), ('OOS_G2_GLA_r3_kd20_soup2', 0.45)])),
    ('V5_ISO_r3_SPG6_s2', (R0_S, 0.85, R1_S, R2_6S, [('AGY_SPC6_r3_w85_soup3', 0.55), ('OOS_SPG6_r3_kd15_soup2', 0.45)])),
    ('V5_ISO_r3_SPG6_s96', (R0_S, 0.85, R1_S, R2_6S, [('AGY_SPC6_r3_w85_soup3', 0.55), ('OOS_SPG6_r3_kd15_s96', 0.45)])),
    ('V5_ISO_r3_SPG6_s197', (R0_S, 0.85, R1_S, R2_6S, [('AGY_SPC6_r3_w85_soup3', 0.55), ('OOS_SPG6_r3_kd15_s197', 0.45)])),
    ('V5_ISO_r3_GLA_GLA', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_GLA_r3_kd20_s96', 0.50), ('OOS_G2_GLA_r3_kd20_s197', 0.50)])),
    ('V5_ISO_r3_RG_GLAs2', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.55), ('OOS_G2_GLA_r3_soup3', 0.45)])),
    ('V5_ISO_r3_SPMG15', (R0_S, 0.85, R1_S, R2_6S, [('AGY_SPC6_r3_w85_soup3', 0.45), ('OOS_G2_GLA_r3_soup3', 0.35), ('OOS_SPMG_r3_kd15', 0.20)])),
    ('V5_ISO_r3_WL5MG', (R0_S, 0.85, R1_S, R2_6S, [('AGY_SPC6_r3_w85_soup3', 0.45), ('OOS_G2_GLA_r3_soup3', 0.35), ('OOS_WL5MG_C6N_s96', 0.20)])),

    # --- Group B: Gen-2 r3 2-family & 3-family ensembles (with base r0/r1/r2) ---
    ('V5_R3_G2_55_45', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.55), ('OOS_G2_GLA_r3_soup3', 0.45)])),
    ('V5_R3_G2_50_50', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.50), ('OOS_G2_GLA_r3_soup3', 0.50)])),
    ('V5_R3_G2_45_55', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.45), ('OOS_G2_GLA_r3_soup3', 0.55)])),
    ('V5_R3_G2_RGmix_GLA', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.35), ('OOS_SPC6_r3_kd12_hz_s96', 0.20), ('OOS_G2_GLA_r3_soup3', 0.45)])),
    ('V5_R3_G2_RG_GLAmix', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.50), ('OOS_G2_GLA_r3_soup3', 0.25), ('OOS_SPG6_r3_kd15_soup2', 0.25)])),
    ('V5_R3_G2_3F_45_40_15', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.45), ('OOS_G2_GLA_r3_soup3', 0.40), ('OOS_SPMG_r3_kd15', 0.15)])),
    ('V5_R3_G2_3F_40_40_20', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.40), ('OOS_G2_GLA_r3_soup3', 0.40), ('OOS_SPMG_r3_kd15', 0.20)])),
    ('V5_R3_G2_RGMir_35_45_20', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.35), ('OOS_G2_GLA_r3_soup3', 0.45), ('OOS_SPC4M_r3_kd15_s96', 0.20)])),
    ('V5_R3_G2_4slot_MG_Mir', (R0_S, 0.85, R1_S, R2_6S, [('OOS_G2_RG_r3_soup3', 0.35), ('OOS_G2_GLA_r3_soup3', 0.35), ('OOS_SPC4M_r3_kd15_s96', 0.15), ('OOS_SPMG_r3_kd15', 0.15)])),

    # --- Group C: r2 + r1 + r0 ablations ---
    ('V5_ISO_r2_G2M_100', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 1.00)], R3_6S)),
    ('V5_ISO_r2_G2M_60_40', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 0.60), ('AGY_SPC4_s197_r2_w35_soup3', 0.40)], R3_6S)),
    ('V5_ISO_r2_G2M_75_MG25', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 0.75), ('OOS_SPMG_r2_kd30', 0.25)], R3_6S)),
    ('V5_ISO_r2_G2M_50_30_20', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 0.50), ('AGY_SPC4_s197_r2_w35_soup3', 0.30), ('OOS_SPMG_r2_kd30', 0.20)], R3_6S)),
    ('V5_ISO_r2_SPMG25_base', (R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.75), ('OOS_SPMG_r2_kd30', 0.25)], R3_6S)),
    ('V5_ISO_r1_MG15', (R0_S, 0.85, [('AGY_SPC4M_r1_w0_soup3', 0.425), ('AGY_SPC4_s197_r1_w0_soup3', 0.425), ('OOS_WL5MG_C6N_s96', 0.15)], R2_6S, R3_6S)),
    ('V5_ISO_r1_MG20', (R0_S, 0.85, [('AGY_SPC4M_r1_w0_soup3', 0.40), ('AGY_SPC4_s197_r1_w0_soup3', 0.40), ('OOS_WL5MG_C6N_s96', 0.20)], R2_6S, R3_6S)),
    ('V5_ISO_r0_pair50', ('TMP_r0_pair50', 0.85, R1_S, R2_6S, R3_6S)),

    # --- Group D: Full combined candidate stacks ---
    ('V5_CAND_A_2F_fast', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 1.00)], [('OOS_G2_RG_r3_soup3', 0.50), ('OOS_G2_GLA_r3_soup3', 0.50)])),
    ('V5_CAND_B_3F_r3mg', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 1.00)], [('OOS_G2_RG_r3_soup3', 0.40), ('OOS_G2_GLA_r3_soup3', 0.40), ('OOS_SPMG_r3_kd15', 0.20)])),
    ('V5_CAND_C_7s_r2pair', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 0.60), ('AGY_SPC4_s197_r2_w35_soup3', 0.40)], [('OOS_G2_RG_r3_soup3', 0.50), ('OOS_G2_GLA_r3_soup3', 0.50)])),
    ('V5_CAND_D_full_3F', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 0.60), ('AGY_SPC4_s197_r2_w35_soup3', 0.40)], [('OOS_G2_RG_r3_soup3', 0.40), ('OOS_G2_GLA_r3_soup3', 0.40), ('OOS_SPMG_r3_kd15', 0.20)])),
    ('V5_CAND_E_mir3_MG', (R0_S, 0.85, R1_S, [('OOS_G2_M_r2_soup2', 0.75), ('OOS_SPMG_r2_kd30', 0.25)], [('OOS_G2_RG_r3_soup3', 0.35), ('OOS_G2_GLA_r3_soup3', 0.35), ('OOS_SPC4M_r3_kd15_s96', 0.15), ('OOS_SPMG_r3_kd15', 0.15)])),
])


def has_all(r0, r1, r2, r3):
    reqs = [r0] + [n for n, _ in (r1 + r2 + r3)]
    for n in reqs:
        if not (os.path.exists(f'{PH}T_{n}.npy') and os.path.exists(f'{PV}{n}.npy')):
            return False, n
    return True, ''


def _prep_tmp_r0():
    c1, c2 = R0_S, 'AGY_SPC6_r0_w55_s96'
    for d, pfx in ((PH, 'T_'), (PV, '')):
        p1, p2 = f'{d}{pfx}{c1}.npy', f'{d}{pfx}{c2}.npy'
        if not (os.path.exists(p1) and os.path.exists(p2)):
            return
        a1 = np.load(p1, mmap_mode='r').astype(np.float32)
        a2 = np.load(p2, mmap_mode='r').astype(np.float32)
        np.save(f'{d}{pfx}TMP_r0_pair50.npy', (0.5 * a1 + 0.5 * a2).astype(np.float16))


def _unlink_cands(names):
    for c in names:
        if c.startswith('V5_') or c == 'TMP_r0_pair50':
            for fp in (f'{PH}T_{c}.npy', f'{PV}{c}.npy'):
                if os.path.exists(fp):
                    os.unlink(fp)


def run_group(title, ref, cands):
    if 'V5_ISO_r0_pair50' in cands:
        _prep_tmp_r0()
    avail = []
    for c in cands:
        if c in CFG_MAP:
            r0, r0w, r1, r2, r3 = CFG_MAP[c]
            ok, miss = has_all(r0, r1, r2, r3)
            if not ok:
                print(f'SKIP assemble {c}: missing {miss}', flush=True)
                continue
            assemble('hold', c, r0, r0w, r1, r2, r3)
            assemble('v2', c, r0, r0w, r1, r2, r3)
            avail.append(c)
        elif os.path.exists(f'{PH}T_{c}.npy') and os.path.exists(f'{PV}{c}.npy'):
            avail.append(c)
    if not avail:
        print(f'SKIP group {title}: none built')
        _unlink_cands(cands + ['TMP_r0_pair50'])
        return
    print('\n' + '=' * 84)
    print(f'GROUP: {title} (ref={ref})')
    print('=' * 84)
    try:
        print('--- HOLD JUDGE (400 seqs) ---', flush=True)
        subprocess.run([PY, HJ, f'T_{ref}'] + [f'T_{c}' for c in avail], check=True)
        print('\n--- V2 JUDGE (937 seqs) ---', flush=True)
        subprocess.run([PY, V2J, ref] + avail, check=True)
    finally:
        _unlink_cands(cands + (['TMP_r0_pair50'] if 'V5_ISO_r0_pair50' in cands else []))


run_group('A1. ISOLATED R3 RG VARIANTS (vs OOS_RT118_6s)', 'OOS_RT118_6s', [
    'OOS_RT118_f', 'V5_BASE_6s', 'V5_BASE_7s',
    'V5_ISO_r3_G2RG_s3', 'V5_ISO_r3_G2RG_s2', 'V5_ISO_r3_RGhz12', 'V5_ISO_r3_RGs197_12', 'V5_ISO_r3_RGMir15',
])

run_group('A2. ISOLATED R3 GLA + MINGRU VARIANTS (vs OOS_RT118_6s)', 'OOS_RT118_6s', [
    'V5_ISO_r3_G2GLA_s3', 'V5_ISO_r3_G2GLA_s2', 'V5_ISO_r3_SPG6_s2', 'V5_ISO_r3_SPG6_s96', 'V5_ISO_r3_SPG6_s197',
    'V5_ISO_r3_GLA_GLA', 'V5_ISO_r3_RG_GLAs2', 'V5_ISO_r3_SPMG15', 'V5_ISO_r3_WL5MG',
])

run_group('B. R3 MULTI-FAMILY ENSEMBLES (vs OOS_RT118_6s)', 'OOS_RT118_6s', [
    'OOS_RT118_f',
    'V5_R3_G2_55_45', 'V5_R3_G2_50_50', 'V5_R3_G2_45_55',
    'V5_R3_G2_RGmix_GLA', 'V5_R3_G2_RG_GLAmix',
    'V5_R3_G2_3F_45_40_15', 'V5_R3_G2_3F_40_40_20',
    'V5_R3_G2_RGMir_35_45_20', 'V5_R3_G2_4slot_MG_Mir',
])

run_group('C. R2 / R1 / R0 GEN-2 & MINGRU ABLATIONS (vs OOS_RT118_6s)', 'OOS_RT118_6s', [
    'OOS_RT118_f', 'V5_BASE_7s',
    'V5_ISO_r2_G2M_100', 'V5_ISO_r2_G2M_60_40', 'V5_ISO_r2_G2M_75_MG25', 'V5_ISO_r2_G2M_50_30_20', 'V5_ISO_r2_SPMG25_base',
    'V5_ISO_r1_MG15', 'V5_ISO_r1_MG20', 'V5_ISO_r0_pair50',
])

run_group('D. FULL COMBINED CANDIDATE STACKS (vs OOS_RT118_6s & OOS_RT118_f)', 'OOS_RT118_6s', [
    'OOS_RT118_f', 'V5_CAND_A_2F_fast', 'V5_CAND_B_3F_r3mg', 'V5_CAND_C_7s_r2pair', 'V5_CAND_D_full_3F', 'V5_CAND_E_mir3_MG',
])
