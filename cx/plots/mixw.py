"""V2 score per regime of (1-w) * mean(BASE) + w * mean(ADD) for several w.  python plots/mixw.py BASE_SPEC ADD_SPEC w1,w2,..."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
b, ad, ws = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3].split(',')]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
G = [v2] + [v2[reg[v2] == g] for g in range(4)]
def ld(spec): return sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in spec.split('+')) / len(spec.split('+'))
PB, PA = ld(b), ld(ad)
for w in ws:
    q = [wp(g, (1 - w) * PB + w * PA) for g in G]; print(f'w {w:.2f}  V2 {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
