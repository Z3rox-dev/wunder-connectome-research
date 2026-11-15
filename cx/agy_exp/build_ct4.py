"""Generation-4 Super-Teacher (CT4) builder:
  1. infer: runs parallel 2-view (mirreg=(1,2,3)) WorldLOB5 inference across valid (1873) + train (10607).
     - main: WL5P_s96_ro + WL5P_s197_ro -> w5rg2v_ro
     - s2:   WL5GP_s96_ro + WL5GP_s197_ro -> w5gla2v_ro
  2. merge: streams GLA2V_RO from s2 and CT2 + cell from r1 in chunks (low RAM & low /dev/shm),
     blends W5 (45% GLA everywhere, 75% GLA on r3 quiet >=300 rows), then blends W_CT4[r, cell] with CT2,
     verifies valid/V1/V2 scores (CT4 > CT2) and 100% np.isfinite, and creates CT4/CT4F symlinks.
"""
import argparse
import ast
import os
import struct
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, FASTSCAN, load, splits, score
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from mirror import MirrorT

UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)

# CT4 weight on W5 (= RG + GLA) vs CT2 per [regime, cell]
W_CT4 = np.array([
    [0.55, 0.55, 0.45, 0.00, 0.00],  # r0
    [0.70, 0.70, 0.65, 0.60, 0.00],  # r1
    [0.75, 0.75, 0.65, 0.35, 0.25],  # r2
    [0.65, 0.65, 0.55, 0.45, 0.35],  # r3
], dtype=np.float32)

SSH_HOSTS = {
    's2': ['-p', '35988', 'root@3.87.100.167'],
    'r1': ['-p', '39559', 'root@154.68.174.226'],
}


class _ExactStream:
    """Buffered pipe wrapper guaranteeing exact byte reads across SSH stdout chunks."""
    def __init__(self, proc):
        self.proc = proc
        self.f = proc.stdout

    def read(self, n):
        chunks = []
        rem = n
        while rem > 0:
            b = self.f.read(rem)
            if not b:
                break
            chunks.append(b)
            rem -= len(b)
        return b''.join(chunks)

    def read_exact(self, n):
        b = self.read(n)
        if len(b) != n:
            raise EOFError(f'Short read on SSH stream: expected {n}, got {len(b)}')
        return b

    def close(self):
        rem = self.f.read(16)
        self.f.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f'SSH stream exited with code {rc}')
        if rem:
            raise RuntimeError(f'Unexpected {len(rem)} trailing bytes after .npy payload')


def open_remote_npy(host_key, remote_path):
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
           *SSH_HOSTS[host_key], f'cat {remote_path}']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=4 * 1024 * 1024)
    st = _ExactStream(proc)
    ver = np.lib.format.read_magic(st)
    if ver == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(st)
    elif ver == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(st)
    elif ver == (3, 0):
        hlen = struct.unpack('<I', st.read_exact(4))[0]
        hdr = ast.literal_eval(st.read_exact(hlen).decode('utf-8'))
        shape, fortran = hdr['shape'], hdr['fortran_order']
        dtype = np.lib.format.descr_to_dtype(hdr['descr'])
    else:
        raise ValueError(f'Unsupported .npy version {ver} for {remote_path}')
    assert not fortran, f'Fortran order unsupported: {remote_path}'
    row_elems = int(np.prod(shape[1:]))
    row_bytes = row_elems * dtype.itemsize
    return st, shape, dtype, row_bytes


def read_npy_rows(st, nrows, tail_shape, dtype, row_bytes):
    raw = st.read_exact(nrows * row_bytes)
    return np.frombuffer(raw, dtype=dtype).reshape((nrows, *tail_shape))


def load_wlob5(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = {k: v for k, v in ck['cfg'].items() if k != 'arch'}
    assert ck['cfg'].get('arch') == 'wlob5', f'Expected wlob5 arch, got {ck["cfg"]}'
    m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
    m.load_state_dict(ck['sd'], strict=True)
    m.eval()
    print(f'Loaded {path} | w15={[round(float(x), 3) for x in ck["sd"]["w15"]]}', flush=True)
    return m


def cmd_infer(args):
    FASTSCAN[0] = True
    os.makedirs(args.outdir, exist_ok=True)
    models = [load_wlob5(p) for p in args.cks.split(',')]
    mir = MirrorT().cuda()
    t0 = time.time()

    for split, expected_n in (('valid', 1873), ('train', 10607)):
        fin_p = os.path.join(args.outdir, f'{split}_{args.tag}.npy')
        tmp_p = os.path.join(args.outdir, f'{split}_{args.tag}.tmp.npy')
        if os.path.exists(fin_p):
            mm = np.load(fin_p, mmap_mode='r')
            if mm.shape == (expected_n, L, 2):
                print(f'SKIP existing {fin_p} {mm.shape}', flush=True)
                del mm
                continue
            del mm
        X, _ = load(split)
        assert len(X) == expected_n, f'{split}: expected {expected_n}, got {len(X)}'
        out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(expected_n, L, 2))
        for c0 in range(0, expected_n, args.chunk_seq):
            c1 = min(expected_n, c0 + args.chunk_seq)
            idx = np.arange(c0, c1)
            acc = None
            for m in models:
                p = predict_wlob5(m, X, idx, bs=args.bs, dev='cuda', chunk=2500, amp=True, mir=mir, mirreg=(1, 2, 3))
                acc = p if acc is None else (acc + p)
            acc *= (1.0 / len(models))
            assert np.isfinite(acc).all(), f'Non-finite predictions in {split} chunk {c0}'
            out[c0:c1] = acc.astype(np.float16)
            print(f'[{args.tag}] {split} {c1}/{expected_n} t={time.time() - t0:.1f}s', flush=True)
        out.flush()
        del out, X
        os.replace(tmp_p, fin_p)
        print(f'SAVED {fin_p} t={time.time() - t0:.1f}s', flush=True)

    print(f'INFER_CT4_DONE {args.tag}', flush=True)


def _merge_split(split, n_seq, outdir, chunk_seq, capture_valid=False):
    rg_p = os.path.join(outdir, f'{split}_w5rg2v_ro.npy')
    rg_mm = np.load(rg_p, mmap_mode='r')
    assert rg_mm.shape == (n_seq, L, 2), rg_mm.shape

    gla_st, gla_sh, gla_dt, gla_rb = open_remote_npy('s2', f'{outdir}/{split}_w5gla2v_ro.npy')
    ct2_st, ct2_sh, ct2_dt, ct2_rb = open_remote_npy('r1', f'/dev/shm/tch/{split}_tchCT2.npy')
    cel_st, cel_sh, cel_dt, cel_rb = open_remote_npy('r1', f'/dev/shm/tch/{split}_cell.npy')
    assert gla_sh == (n_seq, L, 2), gla_sh
    assert ct2_sh == (n_seq, L, 2), ct2_sh
    assert cel_sh == (n_seq, L), cel_sh

    reg = np.argmin(np.abs(np.load(f'data/{split}_unit.npy')[:, None] - UNITS[None]), 1)
    tmp_p = os.path.join(outdir, f'{split}_tchCT4.tmp.npy')
    fin_p = os.path.join(outdir, f'{split}_tchCT4.npy')
    out = np.lib.format.open_memmap(tmp_p, mode='w+', dtype=np.float16, shape=(n_seq, L, 2))

    bufs = None
    if capture_valid:
        bufs = {k: np.empty((n_seq, L, 2), np.float16) for k in ('ct2', 'rg', 'gla', 'w5')}

    t0 = time.time()
    try:
        for c0 in range(0, n_seq, chunk_seq):
            c1 = min(n_seq, c0 + chunk_seq)
            m = c1 - c0
            rg = np.asarray(rg_mm[c0:c1], np.float32)
            gla = read_npy_rows(gla_st, m, (L, 2), gla_dt, gla_rb).astype(np.float32)
            ct2 = read_npy_rows(ct2_st, m, (L, 2), ct2_dt, ct2_rb).astype(np.float32)
            cel = read_npy_rows(cel_st, m, (L,), cel_dt, cel_rb).astype(np.int64)

            assert np.isfinite(rg).all() and np.isfinite(gla).all() and np.isfinite(ct2).all(), f'Non-finite input at {split}:{c0}'
            r_c = reg[c0:c1][:, None]
            a_gla = np.where((r_c == 3) & (cel >= 3), np.float32(0.75), np.float32(0.45))[..., None]
            w5 = (1.0 - a_gla) * rg + a_gla * gla
            w = W_CT4[r_c, cel][..., None]
            ct4 = w * w5 + (1.0 - w) * ct2

            assert np.isfinite(ct4).all(), f'Non-finite CT4 output at {split}:{c0}'
            mean_abs = float(np.abs(ct4).mean())
            assert 0.005 < mean_abs < 2.0, f'Unexpected mean |CT4|={mean_abs} at {split}:{c0}'

            out[c0:c1] = ct4.astype(np.float16)
            if capture_valid:
                bufs['ct2'][c0:c1] = ct2.astype(np.float16)
                bufs['rg'][c0:c1] = rg.astype(np.float16)
                bufs['gla'][c0:c1] = gla.astype(np.float16)
                bufs['w5'][c0:c1] = w5.astype(np.float16)
            if c1 == n_seq or (c0 // chunk_seq) % 8 == 0:
                print(f'[merge] {split} {c1}/{n_seq} mean_abs={mean_abs:.4f} t={time.time() - t0:.1f}s', flush=True)
    finally:
        gla_st.close()
        ct2_st.close()
        cel_st.close()

    out.flush()
    del out, rg_mm
    os.replace(tmp_p, fin_p)
    print(f'SAVED {fin_p} ({n_seq} seqs) t={time.time() - t0:.1f}s', flush=True)
    return bufs


def cmd_merge(args):
    outdir = args.outdir
    print('=== MERGE VALID (1873) ===', flush=True)
    vbufs = _merge_split('valid', 1873, outdir, args.chunk_seq, capture_valid=True)

    _, VY = load('valid')
    VM = np.load(D + 'valid_m.npy', mmap_mode='r')
    vr_all = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']
    vy_full = np.asarray(VY)
    vm_full = np.asarray(VM)
    vy_v1, vm_v1 = np.asarray(VY[v1]), np.asarray(VM[v1])
    vy_v2, vm_v2 = np.asarray(VY[v2]), np.asarray(VM[v2])
    rk_v2 = vr_all[v2]

    ct4_mm = np.load(os.path.join(outdir, 'valid_tchCT4.npy'), mmap_mode='r')
    cands = [
        ('CT2', vbufs['ct2']),
        ('RG2V_RO', vbufs['rg']),
        ('GLA2V_RO', vbufs['gla']),
        ('W5_RGGLA', vbufs['w5']),
        ('CT4', ct4_mm),
    ]
    scores_v2 = {}
    print('--- VALID TEACHER SCORES (masked VM; V1/V2/ALL + V2 per-regime) ---', flush=True)
    print(f"{'MODEL':12s} {'ALL':>8s} {'V1':>8s} {'V2':>8s} | {'V2_r0':>8s} {'V2_r1':>8s} {'V2_r2':>8s} {'V2_r3':>8s}", flush=True)
    for nm, arr in cands:
        p_full = np.asarray(arr, np.float32)
        s_all = score(vy_full, p_full, vm_full)[0]
        s_v1 = score(vy_v1, p_full[v1], vm_v1)[0]
        p_v2 = p_full[v2]
        s_v2 = score(vy_v2, p_v2, vm_v2)[0]
        scores_v2[nm] = s_v2
        rs = [score(vy_v2[rk_v2 == r], p_v2[rk_v2 == r], vm_v2[rk_v2 == r])[0] for r in range(4)]
        print(f'{nm:12s} {s_all:8.5f} {s_v1:8.5f} {s_v2:8.5f} | ' + ' '.join(f'{rv:8.5f}' for rv in rs), flush=True)

    assert scores_v2['CT4'] > scores_v2['CT2'], f"CT4 V2 {scores_v2['CT4']:.5f} <= CT2 V2 {scores_v2['CT2']:.5f}"
    print(f"CHECK OK: CT4 V2 ({scores_v2['CT4']:.5f}) > CT2 V2 ({scores_v2['CT2']:.5f}) (+{(scores_v2['CT4']-scores_v2['CT2'])*1e4:.1f} bps)", flush=True)

    del vbufs, ct4_mm, VY, VM, vy_full, vm_full, vy_v1, vm_v1, vy_v2, vm_v2
    for stale in [os.path.join(outdir, 'valid_w5rg2v_ro.npy'),
                  os.path.join(outdir, 'cks', 'WL5P_s96_ro.pt'),
                  os.path.join(outdir, 'cks', 'WL5P_s197_ro.pt')]:
        if os.path.exists(stale):
            os.remove(stale)
    print('Freed valid_w5rg2v_ro.npy and cks before train merge.', flush=True)

    print('=== MERGE TRAIN (10607) ===', flush=True)
    _merge_split('train', 10607, outdir, args.chunk_seq, capture_valid=False)
    tr_rg = os.path.join(outdir, 'train_w5rg2v_ro.npy')
    if os.path.exists(tr_rg):
        os.remove(tr_rg)
        print('Freed train_w5rg2v_ro.npy.', flush=True)

    for split in ('train', 'valid'):
        src = os.path.join(outdir, f'{split}_tchCT4.npy')
        dst = os.path.join(outdir, f'{split}_tchCT4F.npy')
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    print('CT4_MERGE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_inf = sub.add_parser('infer')
    p_inf.add_argument('--tag', required=True)
    p_inf.add_argument('--cks', required=True)
    p_inf.add_argument('--outdir', default='/dev/shm/agy_ct4')
    p_inf.add_argument('--bs', type=int, default=24)
    p_inf.add_argument('--chunk_seq', type=int, default=384)
    p_mrg = sub.add_parser('merge')
    p_mrg.add_argument('--outdir', default='/dev/shm/agy_ct4')
    p_mrg.add_argument('--chunk_seq', type=int, default=256)
    a = ap.parse_args()
    if a.cmd == 'infer':
        cmd_infer(a)
    else:
        cmd_merge(a)
