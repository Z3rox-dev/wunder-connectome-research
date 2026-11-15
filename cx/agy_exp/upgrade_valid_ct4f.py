"""Verify and build strictly cross-fitted convex valid teacher CT4F+:
Tests convex blend of strictly cross-fitted CT3F (r1:/dev/shm/tch/valid_tchCT3F.npy) and
strictly cross-fitted CT4F (/dev/shm/agy_ct4/valid_tchCT4F.npy):
  - r0, r1, r2: 0.65 * CT3F + 0.35 * CT4F
  - r3:         0.25 * CT3F + 0.75 * CT4F
Only upgrades `dst` if it is 100% finite and strictly beats BOTH CT3F and CT4F on masked VM V2.
"""
import os
import sys
import numpy as np

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, load, splits, score
from agy_exp.build_ct4 import open_remote_npy, read_npy_rows

UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)


def main():
    n_seq = 1873
    ct4f_p = '/dev/shm/agy_ct4/valid_tchCT4F.npy'
    ct4f = np.asarray(np.load(ct4f_p, mmap_mode='r'), dtype=np.float32)
    assert ct4f.shape == (n_seq, L, 2)

    st, sh, dt, rb = open_remote_npy('r1', '/dev/shm/tch/valid_tchCT3F.npy')
    try:
        assert sh == (n_seq, L, 2), sh
        ct3f = read_npy_rows(st, n_seq, (L, 2), dt, rb).astype(np.float32)
    finally:
        st.close()

    assert np.isfinite(ct4f).all() and np.isfinite(ct3f).all()
    reg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    w_ct4 = np.where(reg == 3, np.float32(0.75), np.float32(0.35))[:, None, None]
    mix = (w_ct4 * ct4f + (1.0 - w_ct4) * ct3f).astype(np.float16)
    mix_f = np.asarray(mix, dtype=np.float32)
    assert np.isfinite(mix_f).all()

    _, VY = load('valid')
    VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']
    vy_full, vm_full = np.asarray(VY), np.asarray(VM)
    vy_v1, vm_v1 = np.asarray(VY[v1]), np.asarray(VM[v1])
    vy_v2, vm_v2 = np.asarray(VY[v2]), np.asarray(VM[v2])
    rk_v2 = reg[v2]

    print(f"{'MODEL':12s} {'ALL':>8s} {'V1':>8s} {'V2':>8s} | {'V2_r0':>8s} {'V2_r1':>8s} {'V2_r2':>8s} {'V2_r3':>8s}", flush=True)
    v2_sc = {}
    for nm, arr in [('CT3F', ct3f), ('CT4F', ct4f), ('CT4F_MIX', mix_f)]:
        s_all = score(vy_full, arr, vm_full)[0]
        s_v1 = score(vy_v1, arr[v1], vm_v1)[0]
        p2 = arr[v2]
        s_v2 = score(vy_v2, p2, vm_v2)[0]
        v2_sc[nm] = s_v2
        rs = [score(vy_v2[rk_v2 == r], p2[rk_v2 == r], vm_v2[rk_v2 == r])[0] for r in range(4)]
        print(f'{nm:12s} {s_all:8.5f} {s_v1:8.5f} {s_v2:8.5f} | ' + ' '.join(f'{x:8.5f}' for x in rs), flush=True)

    if v2_sc['CT4F_MIX'] > max(v2_sc['CT3F'], v2_sc['CT4F']):
        tmp_p = ct4f_p + '.tmp.npy'
        out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(n_seq, L, 2))
        out[:] = mix
        out.flush()
        del out
        os.replace(tmp_p, ct4f_p)
        print(f"UPGRADED {ct4f_p}: V2 {v2_sc['CT4F_MIX']:.5f} > CT3F {v2_sc['CT3F']:.5f} and CT4F {v2_sc['CT4F']:.5f}", flush=True)
    else:
        print(f"KEPT existing {ct4f_p}: V2 {v2_sc['CT4F']:.5f} vs MIX {v2_sc['CT4F_MIX']:.5f}", flush=True)


if __name__ == '__main__':
    main()
