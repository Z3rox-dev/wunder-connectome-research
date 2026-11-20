"""Per-sequence tick unit = smallest non-zero |t0| in the sequence (labels are integer multiples of the tick unit).
Writes data/{train,valid}_unit.npy (float32, one value per sequence). The regime used everywhere is
argmin |unit - [.125, .241, .469, .657]|."""
import sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else '/workspace/cx/data/'
UN = np.array([.125, .241, .469, .657])
for tag in ('train', 'valid'):
    Y = np.load(D + f'{tag}_y.npy', mmap_mode='r')
    u = np.empty(len(Y), np.float32)
    for i in range(len(Y)):
        y = np.asarray(Y[i, :, 0])
        u[i] = np.abs(y[y != 0]).min()
    np.save(D + f'{tag}_unit.npy', u)
    reg = np.argmin(np.abs(u[:, None] - UN[None]), 1)
    print(tag, 'regime counts', np.bincount(reg, minlength=4).tolist(), flush=True)
