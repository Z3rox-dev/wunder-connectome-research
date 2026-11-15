"""End-to-end check of a two-route package against INDEPENDENT packages, stage by stage, on every r3 sequence of V2 and every r3 hold piece:
in each stage segment the routed package must reproduce either the valid-route reference or the train-route reference (packages built natively, no shared router code path for the nets).
usage: fx_e2e.py ROUTED VALIDREF TRAINREF     (names of runs: /dev/shm/pred/SMK_<name>.npy and /workspace/pred_hold/HP_<name>.npy)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
A, BV, BT = sys.argv[1:4]; EDG = [99, 400, 1000, 3000, 20000]; TOL = 5e-3
def chk(PA, PV, PT, idx, label):
    fin = {'valid': 0, 'train': 0}; bad = []; sw = 0; worst = 0.0; amb = 0
    for j in idx:
        a = np.asarray(PA[j], np.float32); v = np.asarray(PV[j], np.float32); t = np.asarray(PT[j], np.float32); st = []
        for k in range(4):
            sl = slice(EDG[k], EDG[k + 1]); dv = float(np.abs(a[sl] - v[sl]).max()); dt = float(np.abs(a[sl] - t[sl]).max())
            if dv < TOL and dt < TOL: amb += 1; st.append('?')
            elif dv < TOL: st.append('valid'); worst = max(worst, dv)
            elif dt < TOL: st.append('train'); worst = max(worst, dt)
            else: st.append('BAD'); bad.append((int(j), k, round(dv, 4), round(dt, 4)))
        if st[-1] in fin: fin[st[-1]] += 1
        sw += int(len(set(s for s in st if s != '?')) > 1)
    print(f'{label}: sequences {len(idx)} | final route valid {fin["valid"]} train {fin["train"]} | changed route between stages {sw} | segments matching neither reference {len(bad)} | ambiguous segments {amb} | worst difference to the matching reference {worst:.1e}')
    if bad: print('   first failures (seq, stage, diff to valid ref, diff to train ref):', bad[:8])
    return len(bad)
nb = 0
PA = np.load('/dev/shm/pred/SMK_%s.npy' % A, mmap_mode='r'); PV = np.load('/dev/shm/pred/SMK_%s.npy' % BV, mmap_mode='r'); PT = np.load('/dev/shm/pred/SMK_%s.npy' % BT, mmap_mode='r')
v2 = np.sort(fbm.V2); nb += chk(PA, PV, PT, [int(s) for s in v2[fbm.RV[v2] == 3]], 'V2 r3')
HA = np.load('/workspace/pred_hold/HP_%s.npy' % A, mmap_mode='r'); HV = np.load('/workspace/pred_hold/HP_%s.npy' % BV, mmap_mode='r'); HT = np.load('/workspace/pred_hold/HP_%s.npy' % BT, mmap_mode='r')
nb += chk(HA, HV, HT, [int(j) for j in np.where(fx_hj.RH == 3)[0]], 'hold r3')
for r in (0, 1, 2):
    d = max(float(np.abs(np.asarray(PA[int(s)], np.float32) - np.asarray(PV[int(s)], np.float32)).max()) for s in v2[fbm.RV[v2] == r])
    print(f'V2 r{r}: max difference routed vs valid-route reference {d:.1e} (same nets expected only if the reference shares the r0-r2 nets)')
print('E2E', 'OK' if nb == 0 else 'FAIL')
