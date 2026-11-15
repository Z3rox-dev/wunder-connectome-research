import numpy as np, pickle, sys
np.set_printoptions(linewidth=250, precision=5, suppress=True)
S = pickle.load(open('/workspace/cx/qt3/dv_stage1.pkl', 'rb')); r = int(sys.argv[1]); f = int(sys.argv[2]); d = S[r]; s, rep, C, wc = d['fams'][f]; rest = d['rest']
print('regime', r, 'family', f, 'len', len(C)); B = np.floor(C).astype(int)
# consecutive states: cell, counts, dP
for i in range(0, min(len(C) - 1, int(sys.argv[3]) if len(sys.argv) > 3 else 60)):
    dP = C[i + 1] - C[i]; same = B[i + 1] == B[i]
    print(i, C[i].round(4), 'w', wc[i], '| dP', dP.round(5), '| same bin', same.astype(int), '| ratio to col0', (dP / dP[0]).round(5))
