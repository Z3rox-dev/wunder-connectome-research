"""Build, verify (including age>=300 and age>=1000 quiet stretches on r0..r3), and benchmark RT97 packages on unloaded s2."""
import os, sys, shutil, subprocess
import numpy as np

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import load, D
from agy_exp.eval_quiet_judge_s2 import compute_quote_age_gpu
from agy_exp.verify_rt97_s2 import verify_parity, benchmark_zips

SHM = '/dev/shm/agy_r2'
PY = sys.executable


def build_one(name, cli_args):
    odir = f'/tmp/agy_build_{name}'
    shutil.rmtree(odir, ignore_errors=True)
    zpath = f'{SHM}/{name}.zip'
    if os.path.exists(zpath):
        os.remove(zpath)
    cmd = [
        PY, '/workspace/cx/agy_exp/build_wlob3_sub.py',
        odir, zpath,
        '--base_zip', f'{SHM}/submission_RT91ab_teachAB_F2_int8.zip',
    ] + cli_args
    print('\n>>> BUILDING:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    shutil.rmtree(odir, ignore_errors=True)
    return zpath


def main():
    # 1. RT98: Direct speed-matched upgrade of RT96 (2 WL models on r1,r2; 2 WL models on r3; upgraded MA*WF on r0)
    z_rt97 = build_one('submission_RT98_wlob3hz_ab_fast_int8', [
        '--A_mg', f'{SHM}/MA15WF_s96.pt:0.65,0.65,0.65', f'{SHM}/MA25WF_s197.pt:0.35,0.35,0.35',
        '--WA', f'{SHM}/PW3AF_s96.pt:0.55,0.55,0.55', f'{SHM}/PW2RF_s197.pt:0.45,0.45,0.45',
        '--WB', f'{SHM}/PW3BF_s300.pt:0.55', f'{SHM}/PW2RF_s300.pt:0.45',
        '--mix_a', '0.0,1.0,1.0',
        '--mix_b', '1.0',
    ])

    # 2. RT98h: Quiet-optimal hybrid fixing r1>=300 collapse (+0.0221 on r1>=300, +0.0010 quietW on r1)
    z_rt97h = build_one('submission_RT98h_wlob3hz_r1hyb_int8', [
        '--A_mg', f'{SHM}/MA15WF_s96.pt:0.65,0.65,0.65', f'{SHM}/MA25WF_s197.pt:0.35,0.35,0.35',
        '--WA', f'{SHM}/PW3AF_s96.pt:0.55,0.55,0.55', f'{SHM}/PW2RF_s197.pt:0.45,0.45,0.45',
        '--WB', f'{SHM}/PW3BF_s300.pt:0.55', f'{SHM}/PW2RF_s300.pt:0.45',
        '--mix_a', '0.0,0.55,1.0',
        '--mix_b', '1.0',
    ])

    # 3. RT98s: Fast Private-LB safe reserve (1 PW3AF_s96 on r1,r2 + full 2-model PW3BF+PW2RF on r3 -> ~33m)
    z_rt97s = build_one('submission_RT98s_wlob3hz_safe_int8', [
        '--A_mg', f'{SHM}/MA15WF_s96.pt:0.65,0.65,0.65', f'{SHM}/MA25WF_s197.pt:0.35,0.35,0.35',
        '--WA', f'{SHM}/PW3AF_s96.pt:1.0,1.0,1.0',
        '--WB', f'{SHM}/PW3BF_s300.pt:0.55', f'{SHM}/PW2RF_s300.pt:0.45',
        '--mix_a', '0.0,1.0,1.0',
        '--mix_b', '1.0',
    ])

    VX, _ = load('valid')
    UN = np.array([.125, .241, .469, .657])
    RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:])
    age_v = compute_quote_age_gpu(VX, RV)

    verify_parity(z_rt97, {
        'A_mg': ['MA15WF_s96:0.65,0.65,0.65', 'MA25WF_s197:0.35,0.35,0.35'],
        'B_mg': [],
        'WA': ['PW3AF_s96:0.55,0.55,0.55', 'PW2RF_s197:0.45,0.45,0.45'],
        'WB': ['PW3BF_s300:0.55', 'PW2RF_s300:0.45'],
        'mix_a': [0.0, 1.0, 1.0],
        'mix_b': 1.0,
    }, VX, VM, RV, age_v)

    verify_parity(z_rt97h, {
        'A_mg': ['MA15WF_s96:0.65,0.65,0.65', 'MA25WF_s197:0.35,0.35,0.35'],
        'B_mg': [],
        'WA': ['PW3AF_s96:0.55,0.55,0.55', 'PW2RF_s197:0.45,0.45,0.45'],
        'WB': ['PW3BF_s300:0.55', 'PW2RF_s300:0.45'],
        'mix_a': [0.0, 0.55, 1.0],
        'mix_b': 1.0,
    }, VX, VM, RV, age_v)

    verify_parity(z_rt97s, {
        'A_mg': ['MA15WF_s96:0.65,0.65,0.65', 'MA25WF_s197:0.35,0.35,0.35'],
        'B_mg': [],
        'WA': ['PW3AF_s96:1.0,1.0,1.0'],
        'WB': ['PW3BF_s300:0.55', 'PW2RF_s300:0.45'],
        'mix_a': [0.0, 1.0, 1.0],
        'mix_b': 1.0,
    }, VX, VM, RV, age_v)

    benchmark_zips([
        f'{SHM}/submission_RT85_qtdA_int8.zip',
        f'{SHM}/submission_RT96_wlobAB_bf16fix_fast_int8.zip',
        z_rt97,
        z_rt97h,
        z_rt97s,
    ], VX, VM, RV)

    print('\nALL RT97 PACKAGES BUILT, VERIFIED, AND BENCHMARKED SUCCESSFULLY!', flush=True)


if __name__ == '__main__':
    main()
