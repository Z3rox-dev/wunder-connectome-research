"""Time-resolved lead of i1 over i0 with EXACT quantities (float32 valid): mid moves of both instruments in half ticks, exact time gaps.
Features for the scored rows of /dev/shm/lvl/r{REG}.npz -> /dev/shm/lvl/r{REG}_ld.npz:
  basis accumulated by i1 since the last i0 move, how old it is in PHYSICAL time, physical-time decayed sums of the moves of i1 and i0 (tau 100 / 1000 / 10000 / 100000 units), elapsed times.
usage: ld1.py REG [NPROC]"""
import numpy as np, sys, os, time
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); os.chdir('/workspace/cx')
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
from ob0 import load, gaps
from numba import njit
REG = int(sys.argv[1]); NP = int(sys.argv[2]) if len(sys.argv) > 2 else 14; L = 20000
TAUS = np.array([100.0, 1000.0, 10000.0, 100000.0])
FN = ['ld_b', 'ld_n1', 'ld_t1', 'ld_t0', 'ld_tu', 'ld_r1', 'ld_e1last', 'ld_e0last', 'ld_gap', 'ld_T'] + [f'ld_z1_{int(t)}' for t in TAUS] + [f'ld_z0_{int(t)}' for t in TAUS] + [f'ld_zd_{int(t)}' for t in TAUS] + [f'ld_bf_{int(t)}' for t in TAUS] + ['ld_act1', 'ld_act0']
NF = len(FN)
@njit(cache=True)
def feats(e0, e1, g, taus, out):
    n = len(e0); nt = len(taus); z1 = np.zeros(nt); z0 = np.zeros(nt); T = 0.0; t1 = -1e9; t0 = -1e9; tu = -1.0; b = 0.0; n1 = 0.0; r1 = 0; l1 = 0.0; l0 = 0.0; a1 = 0.0; a0 = 0.0
    for t in range(n):
        dt = g[t]; T += dt
        for j in range(nt):
            d = np.exp(-dt / taus[j]); z1[j] *= d; z0[j] *= d
        d5 = np.exp(-dt / 10000.0); a1 *= d5; a0 *= d5
        r1 += 1
        if e1[t] != 0:
            for j in range(nt): z1[j] += e1[t]
            b += e1[t]; n1 += 1.0; t1 = T; r1 = 0; l1 = e1[t]; a1 += 1.0
            if tu < 0: tu = T
        if e0[t] != 0:
            for j in range(nt): z0[j] += e0[t]
            b = 0.0; n1 = 0.0; t0 = T; tu = -1.0; l0 = e0[t]; a0 += 1.0
        out[t, 0] = min(max(b, -20.0), 20.0); out[t, 1] = np.log1p(n1); out[t, 2] = np.log1p(min(T - t1, 1e9)); out[t, 3] = np.log1p(min(T - t0, 1e9)); out[t, 4] = np.log1p(T - tu) if tu >= 0 else -1.0
        out[t, 5] = np.log1p(r1); out[t, 6] = l1; out[t, 7] = l0; out[t, 8] = np.log1p(dt); out[t, 9] = np.log1p(T)
        for j in range(nt):
            out[t, 10 + j] = z1[j]; out[t, 10 + nt + j] = z0[j]; out[t, 10 + 2 * nt + j] = z1[j] - z0[j]; out[t, 10 + 3 * nt + j] = out[t, 0] * np.exp(-(T - t1) / taus[j])
        out[t, 10 + 4 * nt] = np.log1p(a1); out[t, 11 + 4 * nt] = np.log1p(a0)
MR = None
def work(s):
    global MR
    if MR is None:
        from mirror import Mirror; MR = Mirror()
    x = load(s); mb, ma = MR.dec_px(x[:, :22], REG); m1b, m1a = MR.dec_px(x[:, 52:74], REG)
    def echo(b_, a_):
        e = np.where(np.abs(b_[:, 0] - np.round(b_[:, 0])) <= np.abs(a_[:, 0] - np.round(a_[:, 0])), np.round(b_[:, 0]), np.round(a_[:, 0])); e[0] = 0; return np.clip(e, -40, 40)
    e0 = echo(mb, ma); e1 = echo(m1b, m1a); g = gaps(x, REG); und = g < 0; g = np.where(und, 30000.0, g); g[0] = 0
    out = np.zeros((L, NF), np.float32); feats(e0.astype(np.float64), e1.astype(np.float64), g.astype(np.float64), TAUS, out)
    return s, out, float(und.mean()), float((e1 != 0).mean()), float((e0 != 0).mean())
if __name__ == '__main__':
    from multiprocessing import Pool
    z = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = z['seq']; row = z['row']; us = np.unique(seq); OUT = np.zeros((len(seq), NF), np.float32); t0 = time.time(); st = []
    with Pool(NP) as p:
        for k, (s, F, u, m1, m0) in enumerate(p.imap_unordered(work, [int(s) for s in us], chunksize=2)):
            i = np.flatnonzero(seq == s); OUT[i] = F[row[i]]; st.append((u, m1, m0))
    st = np.array(st); print(f'r{REG}: {len(us)} sequences; undecoded gaps {st[:, 0].mean():.3f}; rows with an i1 mid move {st[:, 1].mean():.4f}, with an i0 mid move {st[:, 2].mean():.4f}; {time.time() - t0:.0f}s')
    np.savez(f'/dev/shm/lvl/r{REG}_ld.npz', F=OUT, names=np.array(FN)); print('saved', OUT.shape)
