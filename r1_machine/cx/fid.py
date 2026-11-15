"""Label-free safety check of production students: |y|-free fidelity to a teacher by quiet cell.
usage: python fid.py REG TEACHER_NPY NAME [NAME ...]   -> per cell: corr(student, teacher) over ALL rows (>= warm-up) of the regime's valid sequences, and rms ratio.
A student that derails in long quiet stretches shows up here without any label (works in-sample)."""
import numpy as np, os, sys
D = '/workspace/cx/data/'; PRED = '/dev/shm/pred/'; UN = np.array([.125, .241, .469, .657]); L = 20000
reg = int(sys.argv[1]); T = np.load(sys.argv[2], mmap_mode='r'); names = sys.argv[3:]
RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); cel = np.load('/dev/shm/tch/valid_cell.npy', mmap_mode='r'); ii = np.flatnonzero(RV == reg)
CN = ['0-20', '20-100', '100-300', '300-1k', '>=1k']
tt = np.concatenate([np.asarray(T[i], np.float32)[99:] for i in ii]); cc = np.concatenate([np.asarray(cel[i])[99:] for i in ii])
print(f'r{reg}: {len(ii)} sequences; rows per cell ' + ' '.join(f'{(cc == c).mean():.3f}' for c in range(5)))
print(f"{'':16s}" + ''.join(f'{c:>16s}' for c in CN) + '   (corr with teacher / rms ratio)')
for n in names:
    P = np.load(PRED + n + '.npy', mmap_mode='r'); pp = np.concatenate([np.asarray(P[i], np.float32)[99:] for i in ii]); line = f'{n:16s}'
    for c in range(5):
        m = cc == c; r = np.mean([np.corrcoef(pp[m, k], tt[m, k])[0, 1] for k in (0, 1)]); q = float(np.sqrt((pp[m] ** 2).mean() / (tt[m] ** 2).mean())); line += f'   {r:.4f} / {q:4.2f}'
    print(line)
