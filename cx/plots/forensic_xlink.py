"""Are valid sequences continuations of train sequences (train end row 19999 -> valid start row 0)? Proxy for 'test continues valid'.
Key: exact fp16 i0+i1 price columns; confirm with small volume distance. Also valid->valid and train->valid start for reference."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
XT = np.load(D + 'train_x.npy', mmap_mode='r'); XV = np.load(D + 'valid_x.npy', mmap_mode='r')
PC = list(range(0, 22)) + list(range(52, 74)); VC = list(range(22, 44)) + list(range(74, 96))
tend = np.stack([np.asarray(XT[i, -1]) for i in range(len(XT))]); vend = np.stack([np.asarray(XV[i, -1]) for i in range(len(XV))])
vst = np.stack([np.asarray(XV[i, 0]) for i in range(len(XV))]); tst = np.stack([np.asarray(XT[i, 0]) for i in range(len(XT))])
def links(E, S, same=False):
    key = {}
    for i, r in enumerate(E): key.setdefault(r[PC].tobytes(), []).append(i)
    n = 0; good = 0; pairs = []
    for j, r in enumerate(S):
        c = key.get(r[PC].tobytes(), [])
        c = [i for i in c if not (same and i == j)]
        if c:
            n += 1; d = [np.abs(E[i][VC].astype(np.float32) - r[VC].astype(np.float32)).mean() for i in c]
            if min(d) < 0.15: good += 1; pairs.append((c[int(np.argmin(d))], j, min(d)))
    return n, good, pairs
for nm, E, S, same in [('train end -> valid start', tend, vst, False), ('valid end -> valid start', vend, vst, True), ('valid end -> train start', vend, tst, False), ('train end -> train start', tend, tst, True)]:
    n, g, p = links(E, S, same); print(f'{nm}: starts with exact price match {n}, with volume dist<0.15 {g}', flush=True)
