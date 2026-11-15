import os
import re
import subprocess
import sys
import numpy as np

sys.path.insert(0, '/dev/shm/agy_spec')
from assemble_oos import assemble, PH, PV

PY = '/venv/main/bin/python'
HJ = '/workspace/cx/agy_exp/fx_hj.py'
V2J = '/workspace/cx/agy_exp/eval_v2_agy.py'

# Build blended r0 helper for 7C test
for tag, pfx, base in [('hold', PH, 'T_'), ('v2', PV, '')]:
    a = np.load(f'{pfx}{base}AGY_SPC6_r0_w55_s96.npy', mmap_mode='r')
    b = np.load(f'{pfx}{base}AGY_SPC4_s197_r0_w55_soup3.npy', mmap_mode='r')
    c = (0.5 * np.asarray(a, np.float32) + 0.5 * np.asarray(b, np.float32)).astype(np.float16)
    np.save(f'{pfx}{base}TMP_r0_pair50.npy', c)

# Define configurations: (name, r0_wl, r0_w, r1_spec, r2_spec, r3_spec)
R0_S = 'AGY_SPC4_s197_r0_w55_soup3'
R1_S = [('AGY_SPC4M_r1_w0_soup3', 0.5), ('AGY_SPC4_s197_r1_w0_soup3', 0.5)]
R2_S = [('AGY_SPC4M_r2_w35_soup3', 1.0)]
R3_S = [('AGY_SPC6_r3_w85_soup3', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)]

CFGS = [
    ('OOS_RT160_c', 'R1_SPC4_r0', 0.85,
     [('R1_SPC4M_r1', 0.5), ('R1_SPC4_r1', 0.5)],
     [('R1_SPC4M_r2', 1.0)],
     [('R1_SPC6_r3b', 0.55), ('R1_SPG4_r3b', 0.45)]),

    ('OOS_RT118_6s', R0_S, 0.85, R1_S, R2_S, R3_S),

    # Isolated single-seed vs soup3 (holding others at OOS_RT118_6s)
    ('ISO_r0_s197', 'AGY_SPC4_s197_r0_w55_s197', 0.85, R1_S, R2_S, R3_S),
    ('ISO_r1_s1', R0_S, 0.85, [('AGY_SPC4M_r1_w0_s96', 0.5), ('AGY_SPC4_s197_r1_w0_s197', 0.5)], R2_S, R3_S),
    ('ISO_r2_s96', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_s96', 1.0)], R3_S),
    ('ISO_r3_s1', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_s96', 0.55), ('AGY_SPG4_r3_w85_s197', 0.45)]),
    ('ISO_r3_soup_rg_only', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_soup3', 0.55), ('AGY_SPG4_r3_w85_s197', 0.45)]),
    ('ISO_r3_soup_gla_only', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_s96', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)]),
    ('OOS_RT118_s1', 'AGY_SPC4_s197_r0_w55_s197', 0.85,
     [('AGY_SPC4M_r1_w0_s96', 0.5), ('AGY_SPC4_s197_r1_w0_s197', 0.5)],
     [('AGY_SPC4M_r2_w35_s96', 1.0)],
     [('AGY_SPC6_r3_w85_s96', 0.55), ('AGY_SPG4_r3_w85_s197', 0.45)]),

    # Isolated R1 vs AGY per regime (holding others at OOS_RT118_6s)
    ('ISO_R1_r0', 'R1_SPC4_r0', 0.85, R1_S, R2_S, R3_S),
    ('ISO_R1_r1', R0_S, 0.85, [('R1_SPC4M_r1', 0.5), ('R1_SPC4_r1', 0.5)], R2_S, R3_S),
    ('ISO_R1_r2', R0_S, 0.85, R1_S, [('R1_SPC4M_r2', 1.0)], R3_S),
    ('ISO_R1_r3', R0_S, 0.85, R1_S, R2_S, [('R1_SPC6_r3b', 0.55), ('R1_SPG4_r3b', 0.45)]),

    # aux_kd 0.20 (akd) isolated checks (comparing single seed s96 akd vs single seed s96 no-akd!)
    ('ISO_r1_noakd_ref', R0_S, 0.85, [('AGY_SPC4M_r1_w0_s96', 0.5), ('AGY_SPC4_s197_r1_w0_soup3', 0.5)], R2_S, R3_S),
    ('ISO_r1_akd', R0_S, 0.85, [('AGY_SPC4M_r1_w0_akd_s96', 0.5), ('AGY_SPC4_s197_r1_w0_soup3', 0.5)], R2_S, R3_S),
    ('ISO_r2_akd', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_akd_s96', 1.0)], R3_S),
    ('ISO_r3_noakd_ref', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_s96', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)]),
    ('ISO_r3_akd', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_akd_s96', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)]),
    ('OOS_RT118_akd_all', R0_S, 0.85,
     [('AGY_SPC4M_r1_w0_akd_s96', 0.5), ('AGY_SPC4_s197_r1_w0_soup3', 0.5)],
     [('AGY_SPC4M_r2_w35_akd_s96', 1.0)],
     [('AGY_SPC6_r3_w85_akd_s96', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)]),

    # r0 base, r3 base & weights, and generalist references
    ('ISO_r0_spc6', 'AGY_SPC6_r0_w55_s96', 0.85, R1_S, R2_S, R3_S),
    ('ISO_r3_spc4_s197', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC4_s197_r3_w85', 0.55), ('AGY_SPG4_r3_w85_soup3', 0.45)]),
    ('ISO_r3_w5050', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_soup3', 0.50), ('AGY_SPG4_r3_w85_soup3', 0.50)]),
    ('ISO_r3_w4555', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_soup3', 0.45), ('AGY_SPG4_r3_w85_soup3', 0.55)]),
    ('GEN_RT118_ref', 'GEN_STW5CT4N_s197_w85', 0.85,
     [('GEN_STW5CT4MN_s96_w85', 0.5), ('GEN_STW5CT4N_s197_w85', 0.5)],
     [('GEN_STW5CT4MN_s96_w85', 1.0)],
     [('GEN_STW5C6N_s96_w85', 0.55), ('GEN_STW5GCT4N_s197_w85', 0.45)]),

    # 7th WL5 slot candidates (all vs OOS_RT118_6s)
    ('7A_spc4s197_65', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.65), ('AGY_SPC4_s197_r2_w35_soup3', 0.35)], R3_S),
    ('7A_spc4s197_55', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.55), ('AGY_SPC4_s197_r2_w35_soup3', 0.45)], R3_S),
    ('7A_spc4s197_50', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.50), ('AGY_SPC4_s197_r2_w35_soup3', 0.50)], R3_S),
    ('7A_spc6_65', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.65), ('AGY_SPC6_r2_w35_s96', 0.35)], R3_S),
    ('7A_spc6_55', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.55), ('AGY_SPC6_r2_w35_s96', 0.45)], R3_S),
    ('7A_gen4_65', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.65), ('GEN_STW5CT4N_s197_w85', 0.35)], R3_S),
    ('7A_gen4_55', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.55), ('GEN_STW5CT4N_s197_w85', 0.45)], R3_S),
    ('7A_spg4_65', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.65), ('AGY_SPG4_r2_w35_s197', 0.35)], R3_S),
    ('7A_spg4_55', R0_S, 0.85, R1_S, [('AGY_SPC4M_r2_w35_soup3', 0.55), ('AGY_SPG4_r2_w35_s197', 0.45)], R3_S),
    ('7B_30_25_45', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_soup3', 0.30), ('AGY_SPC4_s197_r3_w85', 0.25), ('AGY_SPG4_r3_w85_soup3', 0.45)]),
    ('7B_275_275_45', R0_S, 0.85, R1_S, R2_S, [('AGY_SPC6_r3_w85_soup3', 0.275), ('AGY_SPC4_s197_r3_w85', 0.275), ('AGY_SPG4_r3_w85_soup3', 0.45)]),
    ('7C_r0_pair50', 'TMP_r0_pair50', 0.85, R1_S, R2_S, R3_S),
]

for nm, r0, r0w, r1, r2, r3 in CFGS:
    assemble('hold', nm, r0, r0w, r1, r2, r3)
    assemble('v2', nm, r0, r0w, r1, r2, r3)


def run_judges(title, ref, cands):
    print('\n' + '=' * 80)
    print(f'GROUP: {title} (ref={ref})')
    print('=' * 80)
    h_args = [f'T_{ref}'] + [f'T_{c}' for c in cands]
    v_args = [ref] + list(cands)
    print('--- HOLD JUDGE (400 seqs) ---')
    sys.stdout.flush()
    subprocess.run([PY, HJ] + h_args, check=True)
    print('\n--- V2 JUDGE (937 seqs) ---')
    sys.stdout.flush()
    subprocess.run([PY, V2J] + v_args, check=True)


run_judges('1. CORE vs BASELINES + SOUP3 + W15', 'OOS_RT160_c', [
    'OOS_RT117_w85_c', 'GEN_RT118_ref', 'OOS_RT118_s1', 'OOS_RT118_6s',
    'ISO_r0_s197', 'ISO_r1_s1', 'ISO_r2_s96', 'ISO_r3_s1',
    'ISO_r3_soup_rg_only', 'ISO_r3_soup_gla_only',
    'ISO_R1_r0', 'ISO_R1_r1', 'ISO_R1_r2', 'ISO_R1_r3',
])

run_judges('2. AUX_KD=0.20 ABLATIONS (vs single-seed/6s)', 'OOS_RT118_6s', [
    'ISO_r1_noakd_ref', 'ISO_r1_akd',
    'ISO_r2_s96', 'ISO_r2_akd',
    'ISO_r3_noakd_ref', 'ISO_r3_akd',
    'OOS_RT118_akd_all', 'OOS_RT160_c',
])

run_judges('3. R0 BASE + R3 BASE / WEIGHTS', 'OOS_RT118_6s', [
    'ISO_r0_s197', 'ISO_r0_spc6',
    'ISO_r3_spc4_s197', 'ISO_r3_w5050', 'ISO_r3_w4555',
    'OOS_RT160_c',
])

run_judges('4. 7TH WL5 SLOT TOURNAMENT', 'OOS_RT118_6s', [
    'OOS_RT160_c',
    '7A_spc4s197_65', '7A_spc4s197_55', '7A_spc4s197_50',
    '7A_spc6_65', '7A_spc6_55',
    '7A_gen4_65', '7A_gen4_55',
    '7A_spg4_65', '7A_spg4_55',
    '7B_30_25_45', '7B_275_275_45', '7C_r0_pair50',
])
