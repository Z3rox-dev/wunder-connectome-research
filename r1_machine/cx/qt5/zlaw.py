"""Independent check of the label support law (LIBRO 11-10 21:36, agy): with s = spread of i0 in ticks at the row, z = y/unit + s takes the values {..,-6,-4,-2,0,1,2,..} only (negative odd = impossible).  CPU; valid; exact price decode (MirrorT)."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
torch.set_num_threads(2); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); MT = MirrorT(); ns = int(sys.argv[1]) if len(sys.argv) > 1 else 30
U = np.load(D + 'valid_unit.npy'); UN = np.array([.125, .241, .469, .657]); rv = np.argmin(np.abs(U[:, None] - UN[None]), 1); r_ = np.random.RandomState(3)
for k in range(4):
    idx = np.sort(r_.choice(np.flatnonzero(rv == k), ns, replace=False)); x = torch.from_numpy(np.asarray(VX[idx])[:, WARM:, :22]).float(); y = np.asarray(VY[idx])[:, WARM:].astype(np.float64); m = np.asarray(VM[idx])[:, WARM:]
    u = MT.dec(MT.pq[k], x) / MT.nw; mb = MT.snap(u[..., :11] @ MT.pA0.T).numpy(); ma = MT.snap(u[..., 11:] @ MT.pA1.T).numpy()
    s = -(mb[..., 1] + ma[..., 1]) / 2.0          # distances of the best levels from the mid in half ticks (stored negative) -> spread in ticks
    ok = np.abs(s - np.round(s)) < 1e-6; s = np.round(s); yu = y / U[idx][:, None, None]; yi = np.round(yu); integ = np.abs(yu - yi) < 1e-3
    print(f'--- r{k}: {ns} seq; spread integer on {ok.mean():.4f} of rows; spread distribution (scored rows): ' + ' '.join(f'{int(v)}:{((s == v) & m).sum() / m.sum():.3f}' for v in range(1, 6)) + f' | labels integer {integ.mean():.5f}')
    for j in range(2):
        z = yi[..., j] + s; sel = ok & m; zz = z[sel]; neg_odd = (zz < 0) & (np.mod(zz, 2) == 1); pos = zz >= 0; neg_even = (zz < 0) & (np.mod(zz, 2) == 0)
        print(f'   t{j} scored rows {sel.sum()}: z >= 0 {pos.mean():.4f}, z negative even {neg_even.mean():.4f}, z NEGATIVE ODD {neg_odd.mean():.6f} ({int(neg_odd.sum())} rows); all rows: negative odd {(((z[ok] < 0) & (np.mod(z[ok], 2) == 1)).mean()):.6f}')
        if j == 0:
            for sv in (1, 2, 3):
                q = sel & (s == sv)
                if q.sum() > 1000: yy = yi[..., 0][q]; print(f'      spread {sv}: P(t0 = v) for v = -6..3: ' + ' '.join(f'{int(v)}:{(yy == v).mean():.3f}' for v in range(-6, 4)))
