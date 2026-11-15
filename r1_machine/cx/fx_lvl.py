"""Level of the same honest net on the two periods under the SAME (soft) mask: hold (train period) vs V2 (valid period), plus V2 under the true mask.
usage: fx_lvl.py NAME   (hold file T_NAME in /dev/shm/pred_hold, V2 file NAME in /dev/shm/pred)"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx')
D = '/workspace/cx/data/'; L, WARM = 20000, 99
UN = np.array([.125, .241, .469, .657])
def wc(y, p, w):
    r = []
    for k in (0, 1):
        yy = y[..., k].astype(np.float64).ravel(); pp = np.clip(p[..., k].astype(np.float64), -2, 2).ravel(); q = np.abs(yy) * w.astype(np.float64).ravel(); s = q.sum()
        my = (q * yy).sum() / s; mp = (q * pp).sum() / s
        r.append((q * (yy - my) * (pp - mp)).sum() / np.sqrt((q * (yy - my) ** 2).sum() * (q * (pp - mp) ** 2).sum() + 1e-30))
    return float(np.mean(r))
name = sys.argv[1]
r_ = np.random.RandomState(0); p_ = r_.permutation(10607); vp = r_.permutation(1873); HOLD = np.sort(p_[:400]); V2 = np.sort(vp[936:])
z = np.load('/dev/shm/pred_hold/_base.npz'); yh, wh = z['y'], z['w']; ph = np.load('/dev/shm/pred_hold/T_' + name + '.npy', mmap_mode='r')
RH = np.argmin(np.abs(np.load(D + 'train_unit.npy')[HOLD][:, None] - UN[None]), 1)
RVa = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); RV = RVa[V2]
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1)
print('regime mix (pieces): train', np.round(np.bincount(RT, minlength=4) / len(RT), 3).tolist(), ' valid', np.round(np.bincount(RVa, minlength=4) / len(RVa), 3).tolist(), ' hold', np.round(np.bincount(RH, minlength=4) / 400, 3).tolist(), ' V2', np.round(np.bincount(RV, minlength=4) / len(RV), 3).tolist())
Yv = np.load(D + 'valid_y.npy', mmap_mode='r'); Mv = np.load(D + 'valid_m.npy', mmap_mode='r')
if not os.path.exists('/workspace/tch_oof/valid_pm_v1model.npy'):
    import torch, common
    from common import Net, predict, load
    os.chdir('/workspace/cx'); VX, _ = load('valid'); ck = torch.load('runs/mask.pt', weights_only=False, map_location='cpu'); mm = Net(ck['dscale'], 128, 1, True, 0.0, 'gru', 0, heads=1).cuda(); mm.load_state_dict(ck['sd']); 
    allv = np.arange(1873); out = np.zeros((1873, L), np.float16)
    for i in range(0, 1873, 256):
        idx = allv[i:i + 256]; out[idx] = torch.sigmoid(torch.from_numpy(predict(mm, VX, idx)[..., 0])).numpy()
    np.save('/workspace/tch_oof/valid_pm_v1model.npy', out)
PMv = np.load('/workspace/tch_oof/valid_pm_v1model.npy', mmap_mode='r'); pv = np.load('/dev/shm/pred/' + name + '.npy', mmap_mode='r')
yv = np.stack([np.clip(np.asarray(Yv[s]).astype(np.float32), -2, 2) for s in V2]); mt = np.stack([np.asarray(Mv[s]).astype(np.float32) for s in V2]); ms = np.stack([np.asarray(PMv[s]).astype(np.float32) for s in V2]); pp = np.stack([np.asarray(pv[s]).astype(np.float32) for s in V2])
mt[:, :WARM] = 0; ms[:, :WARM] = 0; phh = np.asarray(ph[:]).astype(np.float32)
print(f'mask density: true V2 {mt[:, WARM:].mean():.4f}  soft V2 {ms[:, WARM:].mean():.4f}  soft hold {wh[:, WARM:].mean():.4f}')
print(f"{'':10s}{'hold soft':>10s}{'V2 soft':>10s}{'V2 true':>10s}{'soft: hold-V2':>15s}")
for r in list(range(4)) + [None]:
    a = (RH == r) if r is not None else np.ones(400, bool); b = (RV == r) if r is not None else np.ones(len(V2), bool)
    h = wc(yh[a], phh[a], wh[a]); s = wc(yv[b], pp[b], ms[b]); t = wc(yv[b], pp[b], mt[b])
    print(f"{('r%d' % r) if r is not None else 'global':10s}{h:10.4f}{s:10.4f}{t:10.4f}{(h - s) * 1e4:+15.1f}")
# global with the regime weights of the other period: reweight V2 pieces so that the regime weight shares equal those of hold (soft mask)
def shares(y, w, R): 
    t = np.array([(np.abs(y[R == r]).sum(-1) * w[R == r]).sum() for r in range(4)]); return t / t.sum()
print('weight shares soft: hold', np.round(shares(yh, wh, RH), 3).tolist(), ' V2', np.round(shares(yv, ms, RV), 3).tolist(), ' V2 true', np.round(shares(yv, mt, RV), 3).tolist())
