"""Phase 3 analysis of per-sequence descriptors: tables per regime/sub-market/period, PCA map, train->V1->V2 shifts, stationarity."""
import numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = '/workspace/cx/data/'; O = '/workspace/cx/eda2/f3_sequenze/'
z = np.load(O + 'desc.npz'); F = z['F']; names = list(z['names']); sp = z['split']
U = np.r_[np.load(D + 'train_unit.npy'), np.load(D + 'valid_unit.npy')]
reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
cl = np.r_[np.load(D + 'lt_cluster_train.npy'), np.load(D + 'lt_cluster_valid.npy')]
pv = np.load(O + 'pred_valid.npy')
col = lambda n: F[:, names.index(n)]
# group label: r0,r1,r2, r3c0,r3c1,r3c2
grp = np.where(reg < 3, reg, 3 + np.maximum(cl, 0)); GN = ['t.125', 't.241', 't.469', 'big c0', 'big c1', 'big c2']
KEY = ['r_a6', 'r_i0px', 'r_i0vol', 'r_i0tr', 'r_i1any', 'r_i1px', 'r_i1tr', 'nvec_i0', 'nvec_i1', 'absy', 'r_ych', 'ych_per_a6', 'a6_fano100', 'a6_cv10', 'absy_cv10', 'quiet200', 'a6_maxgap',
       'i0vol_lvl', 'i1vol_lvl', 'i0vol_sd', 'i1vol_sd', 'a0_mean', 'a1_mean', 'a2_mean', 'a3_mean', 'a4_mean', 'a5_mean', 'a6_mean', 'a7_mean', 'lift_i1_k-1', 'lift_i1_k0', 'lift_i1_k1']
def table(mask_fn, title):
    print(f'\n== {title}')
    print(f'{"descr":20s} ' + ' '.join(f'{g:>15s}' for g in GN))
    for k in KEY:
        v = col(k); row = []
        for g in range(6):
            a = v[(grp == g) & mask_fn]; row.append(f'{np.median(a):7.3f}' if len(a) else '   -   ')
        print(f'{k:20s} ' + ' '.join(f'{r:>15s}' for r in row))
print('counts train', [int(((grp == g) & (sp == 0)).sum()) for g in range(6)], 'valid', [int(((grp == g) & (sp == 1)).sum()) for g in range(6)])
table(sp >= 0, 'medians, all sequences')
# train vs valid shift per group: median ratio and AUC
from sklearn.metrics import roc_auc_score
print('\n== train -> valid: valid median / train median (AUC valid-vs-train) per group')
print(f'{"descr":20s} ' + ' '.join(f'{g:>16s}' for g in GN))
for k in KEY:
    v = col(k); row = []
    for g in range(6):
        a, b = v[(grp == g) & (sp == 0)], v[(grp == g) & (sp == 1)]; a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(b) < 10: row.append('-'); continue
        auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
        row.append(f'{np.median(b) - np.median(a):+7.3f} ({auc:.2f})')
    print(f'{k:20s} ' + ' '.join(f'{r:>16s}' for r in row))
# regime shares
print('\n== regime/sub-market shares (sequences): train', np.round(np.bincount(grp[sp == 0], minlength=6) / (sp == 0).sum(), 3), 'valid', np.round(np.bincount(grp[sp == 1], minlength=6) / (sp == 1).sum(), 3))
# predictability vs descriptors (valid, per group): spearman
from scipy.stats import spearmanr
vi = np.flatnonzero(sp == 1); pr = pv[:, 0]
print('\n== valid: Spearman(per-seq score, descriptor) inside each group')
print(f'{"descr":20s} ' + ' '.join(f'{g:>8s}' for g in GN))
for k in KEY + ['a0_std', 'a5_std']:
    v = col(k)[vi]; row = []
    for g in range(6):
        m = (grp[vi] == g) & np.isfinite(pr) & np.isfinite(v)
        row.append(f'{spearmanr(v[m], pr[m])[0]:+.2f}')
    print(f'{k:20s} ' + ' '.join(f'{r:>8s}' for r in row))
print('per-seq score median by group', [round(float(np.nanmedian(pr[grp[vi] == g])), 3) for g in range(6)], 'scored share', [round(float(np.median(pv[grp[vi] == g, 1])), 4) for g in range(6)])
np.savez(O + 'grp.npz', grp=grp, reg=reg, cl=cl, sp=sp)
