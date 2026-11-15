"""Build /dev/shm/agy_v5/sub/base_mgct4.zip combining RT118's exact Side-A MinGRU CT4 pair + clf_* r0gateU85
with RT91ab's base mgu16x.c and solution.py, stripping all WL5 keys so build_wlob5_sub.py starts clean.
"""
import io
import os
import zipfile
import numpy as np

SRC_MG_ZIP = '/workspace/submission_RT118_ct46f_regspec_r123pair_mgct4_r0gateU85_fastk_int8.zip'
SRC_TMPL_ZIP = '/workspace/submission_RT91ab_teachAB_F2_int8.zip'
OUT_ZIP = '/dev/shm/agy_v5/sub/base_mgct4.zip'


def main():
    os.makedirs(os.path.dirname(OUT_ZIP), exist_ok=True)
    with zipfile.ZipFile(SRC_MG_ZIP) as zmg:
        z_in = dict(np.load(io.BytesIO(zmg.read('weights.npz'))))
    with zipfile.ZipFile(SRC_TMPL_ZIP) as zt:
        mg_c = zt.read('mgu16x.c')
        sol_py = zt.read('solution.py')

    z_out = {}
    drop_exact = {'ref_a', 'ref_b', 'ref_a0', 'a_mix', 'b_mix', 'a_qmix', 'b_qmix'}
    drop_pfx = ('a_w', 'b_w', 'w_w', 'a0_w', 'wlob')
    for k, v in z_in.items():
        if k in drop_exact or k.startswith(drop_pfx):
            continue
        z_out[k] = v

    buf = io.BytesIO()
    np.savez_compressed(buf, **z_out)
    with zipfile.ZipFile(OUT_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        zout.writestr('weights.npz', buf.getvalue())
        zout.writestr('mgu16x.c', mg_c)
        zout.writestr('solution.py', sol_py)
    print(f'BUILT {OUT_ZIP} ({os.path.getsize(OUT_ZIP) / (1024 * 1024):.2f} MB) keys={sorted(z_out.keys())}')


if __name__ == '__main__':
    main()
