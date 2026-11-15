"""Pooled metric over BOTH periods (hold pieces of the train period + V2 of the valid period), as the test would be if it is a mix of removed pieces.
Question: is the relative amplitude between periods / regimes right?  Group moments -> pooled weighted Pearson for any per-group scale (analytic).
usage: fx_pool1.py NAME [NAME2 W1 W2]   (files /workspace/pred_hold/T_NAME.npy and /dev/shm/pred/NAME.npy; optional second net averaged with weights W1, W2)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
N1 = sys.argv[1]; N2 = sys.argv[2] if len(sys.argv) > 2 else None; W1 = float(sys.argv[3]) if N2 else 1.0; W2 = float(sys.argv[4]) if N2 else 0.0
WARM = 99
def mom(p, y, w):
    S = np.zeros((2, 6))
    for k in (0, 1):
        w_ = w[k]; pp = p[:, k].astype(np.float64); y_ = y[:, k].astype(np.float64); S[k] = [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
    return S
def ldh(n, j): return np.asarray(np.load('/workspace/pred_hold/T_' + n + '.npy', mmap_mode='r')[j], np.float32)
def ldv(n, s): return np.asarray(np.load(fbm.PRED + n + '.npy', mmap_mode='r')[s], np.float32)
yb, wb, _ = fx_hj.base()
H = {r: [] for r in range(4)}; V = {r: [] for r in range(4)}
for j in range(len(fx_hj.HOLD)):
    r = int(fx_hj.RH[j]); p = W1 * ldh(N1, j) + (W2 * ldh(N2, j) if N2 else 0); p = np.clip(p, -2, 2)
    ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]; H[r].append(mom(p, yb[j], ww))
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2:
    s = int(s); r = int(fbm.RV[s]); yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0
    p = W1 * ldv(N1, s) + (W2 * ldv(N2, s) if N2 else 0); p = np.clip(p, -2, 2); ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]; V[r].append(mom(p, yy, ww))
H = {r: np.array(v) for r, v in H.items()}; V = {r: np.array(v) for r, v in V.items()}
def scaled(S, a):
    S = S.copy(); S[..., 1] *= a; S[..., 3] *= a * a; S[..., 5] *= a; return S
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
def slope(S):
    o = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; o.append((spy / s - sp_ * sy / s ** 2) / (spp / s - (sp_ / s) ** 2))
    return float(np.mean(o))
print(f'net {N1}' + (f' x{W1} + {N2} x{W2}' if N2 else ''))
print('per group: level, slope of y on p (weighted, centred), weight share inside its period, mean p, mean y (target 0)')
TH = sum(H[r].sum(0)[0, 0] for r in range(4)); TV = sum(V[r].sum(0)[0, 0] for r in range(4))
for nm, G, T in (('hold ', H, TH), ('V2   ', V, TV)):
    for r in range(4):
        S = G[r].sum(0); print(f'  {nm} r{r}: n {len(G[r]):4d}  level {fin(S):.4f}  slope {slope(S):.3f}  share {S[0,0]/T:.3f}  mean p {S[0,1]/S[0,0]:+.4f}  mean y {S[0,2]/S[0,0]:+.4f}')
    S = sum(G[r].sum(0) for r in range(4)); print(f'  {nm} all: level {fin(S):.4f}  slope {slope(S):.3f}')
def pooled(ah, av, kv, regs=range(4)):
    S = np.zeros((2, 6))
    for r in regs: S += scaled(H[r].sum(0), ah[r]); S += kv * scaled(V[r].sum(0), av[r])
    return fin(S)
one = [1.0] * 4
for mixname, fv in (('valid share .50', .5), ('valid share .30', .3), ('valid share .70', .7)):
    kv = (fv / (1 - fv)) * TH / TV
    b0 = pooled(one, one, kv); print(f'== pooled, {mixname}: level {b0:.5f}')
    print('   one scale for the whole valid period (train = 1): ' + '  '.join(f'{b:.2f}:{1e4*(pooled(one,[b]*4,kv)-b0):+.1f}' for b in (.7, .8, .9, .95, 1.05, 1.1, 1.2, 1.3)))
    for r in range(4):
        kr = (fv / (1 - fv)) * H[r].sum(0)[0, 0] / V[r].sum(0)[0, 0]
        br = pooled(one, one, kr, [r]); out = []
        for b in (.7, .8, .9, 1.1, 1.2, 1.3):
            av = list(one); av[r] = b; out.append(f'{b:.2f}:{1e4*(pooled(one,av,kr,[r])-br):+.1f}')
        print(f'   r{r} alone (own mix {fv:.2f}): level {br:.5f} | valid scale ' + '  '.join(out))
    # per-regime scales common to both periods (coordinate scan)
    for r in range(4):
        out = []
        for b in (.8, .9, 1.1, 1.2):
            a = list(one); a[r] = b; out.append(f'{b:.2f}:{1e4*(pooled(a,a,kv)-b0):+.1f}')
        print(f'   regime r{r} scale (both periods): ' + '  '.join(out))
