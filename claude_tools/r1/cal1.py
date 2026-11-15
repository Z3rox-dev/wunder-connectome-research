"""per-cell calibration of honest package predictions on V2 (true mask): regime x age cell [x r3 sub-market]:
weight share, weighted mean of y and p, slope of y on p (around the cell's weighted means), correlation; and
relation between two prediction files on ALL rows of the cell (amplitude ratio, correlation)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
A, B = sys.argv[1], sys.argv[2]
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); AG = age_all()
PA = np.load(PRED + A + '.npy', mmap_mode='r'); PB = np.load(PRED + B + '.npy', mmap_mode='r')
print(PA.shape, PB.shape, Y.shape)
def stats(seqs, lab):
    # accumulate per cell: scored-row weighted moments for A; all-row moments A vs B
    acc = np.zeros((NC, 2, 6)); ab = np.zeros((NC, 6)); 
    for s in seqs:
        ag = np.asarray(AG[s]); c = np.digitize(ag, EDG); m = np.asarray(M[s]).copy(); m[:WARM] = False
        y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); a = np.clip(np.asarray(PA[s]).astype(np.float64), -2, 2); b = np.clip(np.asarray(PB[s]).astype(np.float64), -2, 2)
        for cc in range(NC):
            q = (c == cc); q[:WARM] = False
            if q.any():
                x = a[q].ravel(); z = b[q].ravel(); ab[cc] += [len(x), x.sum(), z.sum(), (x*x).sum(), (z*z).sum(), (x*z).sum()]
            q &= m
            if q.any():
                for k in (0, 1):
                    w = np.abs(y[q, k]); acc[cc, k] += [w.sum(), (w*y[q, k]).sum(), (w*a[q, k]).sum(), (w*y[q, k]**2).sum(), (w*a[q, k]**2).sum(), (w*y[q, k]*a[q, k]).sum()]
    W = acc[:, :, 0].sum()
    print(f'\n== {lab}: {len(seqs)} seqs')
    print(f"{'cell':8s}{'wshare':>8s}{'ybar':>8s}{'pbar':>8s}{'slope':>8s}{'corr':>8s}{'sd_p':>8s}{'sd_y':>8s} | {'B/A sd':>7s}{'corrAB':>8s}{'slopeBA':>8s}{'rows':>10s}")
    for cc in range(NC):
        o = acc[cc].sum(0)   # pool the two targets (approx)
        if o[0] <= 0: continue
        yb, pb = o[1]/o[0], o[2]/o[0]; vy = o[3]/o[0]-yb**2; vp = o[4]/o[0]-pb**2; cv = o[5]/o[0]-yb*pb
        n, sx, sz, sxx, szz, sxz = ab[cc]; va = sxx/n-(sx/n)**2; vb = szz/n-(sz/n)**2; cab = sxz/n-(sx/n)*(sz/n)
        print(f'{CELLN[cc]:8s}{o[0]/W:8.3f}{yb:8.3f}{pb:8.3f}{cv/vp:8.3f}{cv/np.sqrt(vy*vp):8.3f}{np.sqrt(vp):8.3f}{np.sqrt(vy):8.3f} | {np.sqrt(vb/va):7.3f}{cab/np.sqrt(va*vb):8.4f}{cab/va:8.3f}{int(n):10d}')
for r in range(4):
    stats(np.flatnonzero(sel(r, V2)), f'r{r} V2  A={A} B={B}')
for cl in range(3):
    stats(np.flatnonzero(sel(3, V2, clu=cl)), f'r3 c{cl} V2')
