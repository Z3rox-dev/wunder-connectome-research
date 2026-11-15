"""Build Deep-Quiet-Protected Generation-3 Teacher CT3 directly onto s2:/dev/shm/agy_ct3/
with ZERO bytes written to main:/ or main:/dev/shm.

Valid OOF:
  valid_tchCT3F.npy (1873, 20000, 2) float16 (symlinked to valid_tchCT3.npy)
  = (1 - w) * valid_tchCTF + w * WL5G_xf (WL5GV2_{s96,s197} on v1, WL5GV1_{s96,s197} on v2)
Train full-data:
  train_tchCT3.npy (10607, 20000, 2) float16 (symlinked to train_tchCT3F.npy)
  = (1 - w) * train_tchCT + w * WL5GP_{s96,s197}

Weights W_CT3_WL5G by regime x a6 quote-age cell [<20, 20-100, 100-300, 300-1000, >=1000]
preserve 100% CTF (MQUAF / MQUBF) on deep-quiet cells (r0>=300, r2>=300, r3>=1000).
"""
import os
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import load, splits, score, D, L, WARM, FASTSCAN
from mirror import MirrorT
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from agy_exp.eval_wlob4_gate import compute_quote_age_gpu
from agy_exp.eval_ct3_oof import build_a6_cells, load_w5_and_pred, print_tables

FASTSCAN[0] = True
RUN_DIR = '/workspace/cx/agy_exp/runs'
S2_HOST = 'root@3.87.100.167'
S2_PORT = '35988'
S2_DIR = '/dev/shm/agy_ct3'

W_CT3_WL5G = np.array([
    [0.25, 0.35, 0.30, 0.00, 0.00],  # r0: boost <300, preserve 100% MQUAF on >=300
    [0.55, 0.55, 0.55, 0.55, 0.40],  # r1: boost both <300 and >=300
    [0.60, 0.55, 0.45, 0.00, 0.00],  # r2: boost <300, preserve 100% MQUAF on >=300
    [0.55, 0.50, 0.40, 0.25, 0.00],  # r3: boost <1000, preserve 100% MQUBF on >=1000
], dtype=np.float32)


def ssh_cmd(remote_cmd):
    return subprocess.check_output(
        ['ssh', '-p', S2_PORT, S2_HOST, remote_cmd],
        text=True,
    )


def cells_chunk(X, idx):
    pos = np.arange(L, dtype=np.int32)
    out = np.zeros((len(idx), L), dtype=np.int8)
    for k, s in enumerate(idx):
        ev = np.asarray(X[s][:, 110], dtype=np.float32) < -5.0
        last = np.maximum.accumulate(np.where(ev, pos, -1))
        ag = np.where(last >= 0, pos - last, 99999)
        out[k] = np.digitize(ag, [20, 100, 300, 1000]).astype(np.int8)
    return out


def main():
    t0 = time.time()
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32)
    UN = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']
    yv = np.asarray(VY[:], dtype=np.float32)

    age_v = compute_quote_age_gpu(VX, RV)
    C_cell_v = build_a6_cells(VX)
    MIR = MirrorT().cuda()

    P_wl5g = np.zeros((len(VX), L, 2), dtype=np.float32)
    P_wl5g[v1] = 0.5 * (
        load_w5_and_pred('WL5GV2_s96', VX, v1, MIR, bs=28) +
        load_w5_and_pred('WL5GV2_s197', VX, v1, MIR, bs=28)
    )
    P_wl5g[v2] = 0.5 * (
        load_w5_and_pred('WL5GV1_s96', VX, v2, MIR, bs=28) +
        load_w5_and_pred('WL5GV1_s197', VX, v2, MIR, bs=28)
    )

    P_ctf = np.asarray(np.load('/workspace/cx/ct/valid_tchCTF.npy', mmap_mode='r')[:], dtype=np.float32)
    w_v = W_CT3_WL5G[RV[:, None], C_cell_v][..., None]
    P_ct3f_f16 = ((1.0 - w_v) * P_ctf + w_v * P_wl5g).astype(np.float16)
    assert np.isfinite(P_ct3f_f16).all(), "Non-finite in P_ct3f_f16!"
    P_ct3f = P_ct3f_f16.astype(np.float32)

    print_tables({'CTF': P_ctf, 'WL5G_xf': P_wl5g, 'CT3_protected': P_ct3f}, 'CTF', yv, VM, RV, age_v)

    qw = np.where(age_v >= 1000, 5.0, np.where(age_v >= 300, 3.0, 1.0)).astype(np.float32)
    mq = VM * qw
    all_unw = score(yv, P_ct3f, VM)[0]
    all_qw = score(yv, P_ct3f, mq)[0]
    r2_ge300 = score(yv[RV == 2], np.ascontiguousarray(P_ct3f[RV == 2]), VM[RV == 2] * (age_v[RV == 2] >= 300))[0]
    r3_ge1000 = score(yv[RV == 3], np.ascontiguousarray(P_ct3f[RV == 3]), VM[RV == 3] * (age_v[RV == 3] >= 1000))[0]
    print(f'\n[VERIFY VALID] ALL_unw={all_unw:.5f} ALL_qw={all_qw:.5f} r2>=300={r2_ge300:.5f} r3>=1000={r3_ge1000:.5f}', flush=True)
    assert all_unw >= 0.70045, all_unw
    assert all_qw >= 0.67430, all_qw
    assert r2_ge300 >= 0.6455, r2_ge300
    assert r3_ge1000 >= 0.3338, r3_ge1000

    ssh_cmd(f'mkdir -p {S2_DIR}')
    p_v = subprocess.Popen(
        ['ssh', '-p', S2_PORT, S2_HOST, f'cat > {S2_DIR}/valid_tchCT3F.npy.tmp && mv {S2_DIR}/valid_tchCT3F.npy.tmp {S2_DIR}/valid_tchCT3F.npy && ln -sf valid_tchCT3F.npy {S2_DIR}/valid_tchCT3.npy'],
        stdin=subprocess.PIPE,
    )
    np.lib.format.write_array(p_v.stdin, P_ct3f_f16, version=(1, 0))
    p_v.stdin.close()
    assert p_v.wait() == 0, "Streaming valid_tchCT3F.npy failed"
    print(f'[STREAMED] valid_tchCT3F.npy to s2 in {time.time() - t0:.1f}s', flush=True)

    del P_wl5g, P_ctf, P_ct3f, P_ct3f_f16, w_v, C_cell_v, age_v

    free_mb = int(ssh_cmd(f"df -BM --output=avail /dev/shm | tail -n 1 | tr -dc '0-9'"))
    print(f'[S2 SHM FREE AFTER VALID] {free_mb} MB', flush=True)
    assert free_mb >= 850, f"Insufficient /dev/shm on s2: {free_mb} MB < 850 MB"

    TX, _ = load('train')
    RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1)
    T_ct = np.load('/workspace/cx/ct/train_tchCT.npy', mmap_mode='r')

    ck96 = torch.load(os.path.join(RUN_DIR, 'WL5GP_s96.pt'), map_location='cpu', weights_only=False)
    cfg96 = dict(ck96['cfg']); assert cfg96.pop('arch') == 'wlob5'
    m96 = WorldLOB5Net(ck96['dscale'], **cfg96).cuda().eval()
    m96.load_state_dict(ck96['sd'], strict=True)
    del ck96

    ck197 = torch.load(os.path.join(RUN_DIR, 'WL5GP_s197.pt'), map_location='cpu', weights_only=False)
    cfg197 = dict(ck197['cfg']); assert cfg197.pop('arch') == 'wlob5'
    m197 = WorldLOB5Net(ck197['dscale'], **cfg197).cuda().eval()
    m197.load_state_dict(ck197['sd'], strict=True)
    del ck197

    p_t = subprocess.Popen(
        ['ssh', '-p', S2_PORT, S2_HOST, f'cat > {S2_DIR}/train_tchCT3.npy.tmp && mv {S2_DIR}/train_tchCT3.npy.tmp {S2_DIR}/train_tchCT3.npy && ln -sf train_tchCT3.npy {S2_DIR}/train_tchCT3F.npy'],
        stdin=subprocess.PIPE,
    )
    np.lib.format.write_array_header_1_0(p_t.stdin, {'descr': '<f2', 'fortran_order': False, 'shape': (len(TX), L, 2)})

    for c0 in range(0, len(TX), 400):
        c1 = min(len(TX), c0 + 400)
        idx = np.arange(c0, c1)
        c_chunk = cells_chunk(TX, idx)
        p96 = predict_wlob5(m96, TX, idx, bs=28, dev='cuda', chunk=2500, amp=True, mir=MIR, mirreg=(1, 2, 3))
        p197 = predict_wlob5(m197, TX, idx, bs=28, dev='cuda', chunk=2500, amp=True, mir=MIR, mirreg=(1, 2, 3))
        p_w = 0.5 * (p96 + p197)
        ct_c = np.asarray(T_ct[c0:c1], dtype=np.float32)
        w_c = W_CT3_WL5G[RT[idx][:, None], c_chunk][..., None]
        out_c = np.ascontiguousarray(((1.0 - w_c) * ct_c + w_c * p_w).astype(np.float16))
        assert np.isfinite(out_c).all(), f"Non-finite in train chunk {c0}:{c1}"
        p_t.stdin.write(out_c.tobytes())
        p_t.stdin.flush()
        print(f'[TRAIN CHUNK {c0:5d}..{c1:5d}/{len(TX)}] elapsed={time.time() - t0:.1f}s', flush=True)

    p_t.stdin.close()
    assert p_t.wait() == 0, "Streaming train_tchCT3.npy failed"

    del m96, m197
    torch.cuda.empty_cache()

    verify_py = (
        f"cd /workspace/cx && /workspace/cx_lit_dae_nov09_env/bin/python -c \""
        f"import numpy as np; from common import load, score, D; "
        f"t = np.load('{S2_DIR}/train_tchCT3.npy', mmap_mode='r'); "
        f"assert t.shape == (10607, 20000, 2) and t.dtype == np.float16, (t.shape, t.dtype); "
        f"assert np.isfinite(t[:64]).all() and np.isfinite(t[5000:5064]).all() and np.isfinite(t[-64:]).all(); "
        f"v = np.load('{S2_DIR}/valid_tchCT3F.npy', mmap_mode='r'); "
        f"assert v.shape == (1873, 20000, 2) and v.dtype == np.float16 and np.isfinite(v[:]).all(); "
        f"_, VY = load('valid'); yv = np.asarray(VY[:], dtype=np.float32); "
        f"VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32); "
        f"sc = score(yv, np.asarray(v[:], dtype=np.float32), VM)[0]; "
        f"print(f'REMOTE VERIFY OK: train={{t.shape}} valid={{v.shape}} ALL_unw={{sc:.5f}}')\" && "
        f"df -BM /dev/shm && ls -lh {S2_DIR}"
    )
    print(ssh_cmd(verify_py), flush=True)
    print(f'CT3_BUILD_DONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
