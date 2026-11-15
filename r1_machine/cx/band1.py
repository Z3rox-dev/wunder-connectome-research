"""r3: BAND-ANCHORED features.  The price zig-zags between two adjacent quote states Q_low = (lo, lo+1) and Q_high = (lo+1, lo+2); the labels only react to exits from that band.
The queues that decide an exit are the bids at price lo (lower barrier) and the asks at price lo+2 (upper barrier); in a rank-indexed book they jump between L1 and L2 at every flip.
Here they get fixed slots: volumes, flows (adds / cancels / trades) integrated over the life of the band, band age, flips, continuation statistics.   exact decode, float32 valid.
usage: band1.py REG [NPROC] [NSEQ]  -> /dev/shm/lvl/r{REG}_bd.npz for the scored rows of /dev/shm/lvl/r{REG}.npz"""
import numpy as np, sys, os, time
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); os.chdir('/workspace/cx')
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
from ob0 import load, decode
REG = int(sys.argv[1]); NP = int(sys.argv[2]) if len(sys.argv) > 2 else 16; NSEQ = int(sys.argv[3]) if len(sys.argv) > 3 else 0; L = 20000
FN = ['bd_side', 'bd_age', 'bd_flips', 'bd_sinceflip', 'bd_vlo', 'bd_vup', 'bd_vlo0', 'bd_vup0', 'bd_dlo', 'bd_dup', 'bd_fraclo', 'bd_fracup', 'bd_imb', 'bd_imb0', 'bd_mid',
      'bd_addlo', 'bd_canlo', 'bd_trdlo', 'bd_addup', 'bd_canup', 'bd_trdup', 'bd_netlo50', 'bd_netup50', 'bd_netlo500', 'bd_netup500', 'bd_trlo500', 'bd_trup500',
      'bd_cont', 'bd_alt', 'bd_eta', 'bd_lastexit', 'bd_prevexit', 'bd_vlo_min', 'bd_vup_min', 'bd_dwell_lo', 'bd_dwell_hi', 'bd_nexit', 'bd_d_net50', 'bd_d_net500', 'bd_d_frac', 'bd_known']
NF = len(FN); D50 = 0.5 ** (1 / 50.0); D500 = 0.5 ** (1 / 500.0); DM = 0.5 ** (1 / 20.0)
MR = None
def work(s):
    global MR
    if MR is None:
        from mirror import Mirror; MR = Mirror()
    x = load(s); d = decode(x, REG, MR); bid = d['bid']; ask = d['ask']; pb = d['pb']; pa = d['pa']; vb = np.maximum(np.round(d['vb']), 0); va = np.maximum(np.round(d['va']), 0)
    sell = np.maximum(np.round(d['sell']), 0); buy = np.maximum(np.round(d['buy']), 0); F = np.zeros((L, NF), np.float32)
    lo = None; known = 0.0; sb = None; band_t = 0; flips = 0; flip_t = 0; prev_d = 0; cont = 0.0; alt = 0.0; lastexit = 0.0; prevexit = 0.0; nexit = 0
    acc = np.zeros(6); e50 = np.zeros(2); e500 = np.zeros(2); t500 = np.zeros(2); v0 = [0.0, 0.0]; vmin = [0.0, 0.0]; pv = [0.0, 0.0]; dwell = [0.0, 0.0]; newband = True
    for t in range(L):
        b = int(bid[t]); a = int(ask[t]); settled = (a - b == 1)
        if settled and sb is None: sb = b; lo = b; band_t = t; newband = True
        elif settled and b != sb:
            dd = b - sb
            if prev_d != 0:
                cont *= DM; alt *= DM
                if (dd > 0) == (prev_d > 0): cont += 1.0
                else: alt += 1.0
            prev_d = dd
            if b == lo or b == lo + 1: flips += 1; flip_t = t
            else:
                prevexit = lastexit; lastexit = 1.0 if dd > 0 else -1.0; nexit += 1
                lo = b - 1 if b > lo + 1 else b; known = 1.0; band_t = t; flips = 0; flip_t = t; newband = True
            if not newband and known == 0.0 and abs(dd) == 1: lo = min(sb, b); known = 1.0
            sb = b
        if lo is None: continue
        # volumes of the two barrier queues (bids at lo, asks at lo + 2) and of the contested price lo + 1
        k = np.flatnonzero(pb[t] == lo); vlo = float(vb[t, k[0]]) if len(k) else 0.0
        k = np.flatnonzero(pa[t] == lo + 2); vup = float(va[t, k[0]]) if len(k) else 0.0
        k = np.flatnonzero(pb[t] == lo + 1); mid = float(vb[t, k[0]]) if len(k) else 0.0
        k = np.flatnonzero(pa[t] == lo + 1); mid -= float(va[t, k[0]]) if len(k) else 0.0
        e50 *= D50; e500 *= D500; t500 *= D500
        if newband:
            acc[:] = 0; v0 = [vlo, vup]; vmin = [vlo, vup]; dwell = [0.0, 0.0]; newband = False
        else:
            for j, (v, tr, isbest) in enumerate(((vlo, sell[t], t > 0 and pb[t - 1, 0] == lo), (vup, buy[t], t > 0 and pa[t - 1, 0] == lo + 2))):
                dl = v - pv[j]
                if dl > 0: acc[3 * j] += dl
                elif dl < 0:
                    trd = min(-dl, tr) if isbest else 0.0; acc[3 * j + 2] += trd; acc[3 * j + 1] += -dl - trd; t500[j] += trd
                e50[j] += dl; e500[j] += dl; vmin[j] = min(vmin[j], v)
        pv = [vlo, vup]
        side = 0.0 if (settled and b == lo) else (1.0 if (settled and b == lo + 1) else 0.5)
        if settled: dwell[int(side)] += 1.0
        tot = vlo + vup
        F[t] = (side, np.log1p(t - band_t), np.log1p(flips), np.log1p(t - flip_t), np.arcsinh(vlo), np.arcsinh(vup), np.arcsinh(v0[0]), np.arcsinh(v0[1]), np.arcsinh(vlo - v0[0]), np.arcsinh(vup - v0[1]),
                (vlo - v0[0]) / max(v0[0], 1.0), (vup - v0[1]) / max(v0[1], 1.0), (vlo - vup) / max(tot, 1.0), (v0[0] - v0[1]) / max(v0[0] + v0[1], 1.0), np.arcsinh(mid),
                np.arcsinh(acc[0]), np.arcsinh(acc[1]), np.arcsinh(acc[2]), np.arcsinh(acc[3]), np.arcsinh(acc[4]), np.arcsinh(acc[5]), np.arcsinh(e50[0]), np.arcsinh(e50[1]), np.arcsinh(e500[0]), np.arcsinh(e500[1]),
                np.arcsinh(t500[0]), np.arcsinh(t500[1]), cont, alt, (cont + .5) / (cont + alt + 1.0), lastexit, prevexit, np.arcsinh(vmin[0]), np.arcsinh(vmin[1]), np.log1p(dwell[0]), np.log1p(dwell[1]), np.log1p(nexit),
                np.arcsinh(e50[0]) - np.arcsinh(e50[1]), np.arcsinh(e500[0]) - np.arcsinh(e500[1]), (vlo - v0[0]) / max(v0[0], 1.0) - (vup - v0[1]) / max(v0[1], 1.0), known)
    return s, F, nexit, float((ask - bid == 1).mean())
if __name__ == '__main__':
    from multiprocessing import Pool
    z = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = z['seq']; row = z['row']; us = np.unique(seq)
    if NSEQ: us = us[:NSEQ]
    OUT = np.zeros((len(seq), NF), np.float32); t0 = time.time(); st = []
    with Pool(NP) as p:
        for k, (s, F, ne, sp1) in enumerate(p.imap_unordered(work, [int(s) for s in us], chunksize=2)):
            i = np.flatnonzero(seq == s); OUT[i] = F[row[i]]; st.append((ne, sp1))
            if k % 100 == 0: print(k, f'{time.time() - t0:.0f}s', flush=True)
    st = np.array(st); print(f'r{REG}: {len(us)} sequences; band exits per sequence median {np.median(st[:, 0]):.0f} (10%-90% {np.quantile(st[:, 0], .1):.0f}-{np.quantile(st[:, 0], .9):.0f}); spread-1 rows {st[:, 1].mean():.3f}; {time.time() - t0:.0f}s')
    if not NSEQ: np.savez(f'/dev/shm/lvl/r{REG}_bd.npz', F=OUT, names=np.array(FN)); print('saved', OUT.shape)
