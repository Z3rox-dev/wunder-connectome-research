"""Cross-set blending on V2: large-tick seqs get (1-a) B + a A, small-tick seqs get (1-b) A + b B. A = VAkr pair, B = L3 trio (caches /dev/shm/q_*)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
exec(open('/workspace/cx/plots/routed_v2.py').read().split('for spec in')[0])
A = ld(['VAkr_s96', 'VAkr_s197']); B = ld(['L3_s300', 'L3_s400', 'L3_s500']); big = (reg == 3)[:, None, None]
G = [v2] + [v2[reg[v2] == g] for g in range(4)]
for a, b in ((0, 0), (0.1, 0), (0.2, 0), (0.3, 0), (0, 0.1), (0, 0.2), (0.2, 0.1)):
    P = np.where(big, (1 - a) * B + a * A, (1 - b) * A + b * B); q = [wp(g, P) for g in G]
    print(f'a(large<-A) {a:.1f} b(small<-B) {b:.1f}: V2 all {q[0]:.5f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
