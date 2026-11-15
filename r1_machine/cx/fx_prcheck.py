"""Check of a state-dependent-readout package on saved runs: on every r3 sequence and every stage segment ([99,400), [400,1000), [1000,3000), [3000,20000)) the routed output must
coincide with ONE of the two fixed-readout reference runs; reports which one (routing statistics) and that all other regimes are identical.  Files are fp16.
usage: fx_prcheck.py v2|hold ROUTED REF_VALID REF_TRAIN"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
judge, a, b, c = sys.argv[1:5]; ED = [99, 400, 1000, 3000, 20000]
if judge == 'v2':
    import fbm; pref = fbm.PRED; idx = np.sort(fbm.V2); R = fbm.RV[idx]; sel = idx
else:
    import fx_hj; pref = fx_hj.PH; R = fx_hj.RH; sel = np.arange(400)
A = np.load(pref + a + '.npy', mmap_mode='r'); B = np.load(pref + b + '.npy', mmap_mode='r'); C = np.load(pref + c + '.npy', mmap_mode='r')
cnt = np.zeros((4, 3), int); worst = 0.0; other = 0; nseq = 0
for j, s in enumerate(sel):
    x = np.asarray(A[s], np.float32); y = np.asarray(B[s], np.float32); z = np.asarray(C[s], np.float32)
    if R[j] != 3:
        other += int(not (np.array_equal(x, y) and np.array_equal(x, z))); continue
    nseq += 1
    for k in range(4):
        sl = slice(ED[k], ED[k + 1]); dv = float(np.abs(x[sl] - y[sl]).max()); dt = float(np.abs(x[sl] - z[sl]).max())
        if dv == 0.0 and dt > 0: cnt[k, 0] += 1
        elif dt == 0.0 and dv > 0: cnt[k, 1] += 1
        else: cnt[k, 2] += 1; worst = max(worst, min(dv, dt))
print(f'{judge}: {a} against {b} (valid readout) / {c} (train readout): r3 sequences {nseq}; sequences of other regimes that differ from the references: {other}')
for k in range(4): print(f'  rows [{ED[k]},{ED[k + 1]}): valid readout {cnt[k, 0]} ({cnt[k, 0] / max(nseq, 1):.3f})  train readout {cnt[k, 1]} ({cnt[k, 1] / max(nseq, 1):.3f})  neither/ambiguous {cnt[k, 2]}')
print('  worst distance of an unmatched segment to its nearest reference: %.4f' % worst, '| PRCHECK', 'OK' if cnt[:, 2].sum() == 0 and other == 0 else 'LOOK')
