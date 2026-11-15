"""Cell-conditional production teacher CT (11-12, sessione Claude).  Components:
  A  old A-family teacher: train/valid MQU0c = 0.5*(MQS+MQT)            | F (cross-fit on valid): MQUAF (r0 MQAF, else MQUF)
  B  old B-family teacher: 0.5*(MQ3B+MQ3PB)                               | F: MQUBF
  W  WorldLOB members: 0.6 * WL3HZP(x3) + 0.4 * LWLOB2R(x2) (chunks from main) | F: WL3HZV1/V2 cross-fit (valid_w3xf)
Weights by regime x quiet cell (rows since the last i0 quote change: 0-20, 20-100, 100-300, 300-1000, >=1000), old = A on r0-r2, B on r3."""
import numpy as np, sys, os, time, glob
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
O = '/dev/shm/cl_r/'; S = '/dev/shm/'; UN = np.array([.125, .241, .469, .657])
WOLD = np.array([[.35, .35, .65, 1.0, 1.0],      # r0: weight of the OLD teacher per cell (rest = WorldLOB mix)
                 [.35, .35, .35, .35, .50],      # r1
                 [.35, .50, .50, 1.0, 1.0],      # r2
                 [.35, .35, .50, .50, 1.0]], np.float32)      # r3
def ages(X, n, f):
    if os.path.exists(f): return np.load(f, mmap_mode='r')
    a = np.lib.format.open_memmap(f + '.tmp.npy', mode='w+', dtype=np.int8, shape=(n, L)); pos = np.arange(L); t0 = time.time()
    for s in range(n):
        ev = np.asarray(X[s][:, 110]).astype(np.float32) < -5; last = np.maximum.accumulate(np.where(ev, pos, -1)); ag = np.where(last >= 0, pos - last, 99999); a[s] = np.digitize(ag, [20, 100, 300, 1000]).astype(np.int8)
        if s % 2000 == 0: print('ages', f, s, f'{time.time() - t0:.0f}s', flush=True)
    a.flush(); del a; os.rename(f + '.tmp.npy', f); return np.load(f, mmap_mode='r')
TX, TY = load('train'); VX, VY = load('valid')
CT_ = ages(TX, 10607, O + 'train_cell.npy'); CV_ = ages(VX, 1873, O + 'valid_cell.npy'); print('cells ready', flush=True)
if len(sys.argv) > 1 and sys.argv[1] == 'ages': sys.exit(0)
while not os.path.exists(O + 'ct/DONE.txt'): time.sleep(30)
rt = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); rv = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
def assemble(tag, n, reg, cells, A, B, out, wfun):
    o = np.lib.format.open_memmap(out + '.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))
    for c0 in range(0, n, 400):
        i = np.arange(c0, min(n, c0 + 400)); w = wfun(c0, i); r = reg[i]; old = np.where((r == 3)[:, None, None], np.asarray(B[c0:c0 + len(i)], np.float32), np.asarray(A[c0:c0 + len(i)], np.float32))
        wo = WOLD[r[:, None], np.asarray(cells[c0:c0 + len(i)]).astype(np.int64)][..., None]; o[c0:c0 + len(i)] = (wo * old + (1 - wo) * w).astype(np.float16)
    o.flush(); del o; os.rename(out + '.tmp.npy', out); print('built', out, flush=True)
def wchunk(tag, rm=False):
    def f(c0, i):
        fn = O + f'ct/{tag}_{c0:05d}.npz'; z = np.load(fn); w = 0.6 * z['w3'].astype(np.float32) + 0.4 * z['w2'].astype(np.float32); z.close()
        if rm: os.remove(fn)      # tmpfs is nearly full: free each train chunk as soon as it is consumed
        return w
    return f
class Mix2:      # 0.5 * (a + b) lazily
    def __init__(self, a, b): self.a, self.b = a, b
    def __getitem__(self, k): return 0.5 * (np.asarray(self.a[k], np.float32) + np.asarray(self.b[k], np.float32))
assemble('valid', 1873, rv, CV_, np.load(O + 'valid_tchMQU0c.npy', mmap_mode='r'), Mix2(np.load(S + 'valid_tchMQ3B.npy', mmap_mode='r'), np.load(S + 'valid_tchMQ3PB.npy', mmap_mode='r')), O + 'valid_tchCT.npy', wchunk('valid'))
w3xf = np.load(O + 'ct/valid_w3xf.npy', mmap_mode='r')
assemble('valid', 1873, rv, CV_, np.load(O + 'valid_tchMQUAF.npy', mmap_mode='r'), np.load(S + 'valid_tchMQUBF.npy', mmap_mode='r'), O + 'valid_tchCTF.npy', lambda c0, i: np.asarray(w3xf[c0:c0 + len(i)], np.float32))
assemble('train', 10607, rt, CT_, np.load(O + 'train_tchMQU0c.npy', mmap_mode='r'), Mix2(np.load(S + 'train_tchMQ3B.npy', mmap_mode='r'), np.load(S + 'train_tchMQ3PB.npy', mmap_mode='r')), O + 'train_tchCT.npy', wchunk('train', rm=True))
np.save(O + 'train_tchCTF.npy', np.zeros(1, np.float16))
for f in glob.glob(O + 'ct/train_*.npz') + glob.glob(O + 'ct/valid_0*.npz'): os.remove(f)
# sanity: in-sample scores of the assembled valid teachers by regime (CT in-sample, CTF honest)
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); VM[:, :WARM] = 0; yv = np.asarray(VY[:]).astype(np.float32)
for nm in ('valid_tchCT', 'valid_tchCTF', 'valid_tchMQU0c', 'valid_tchMQUAF'):
    p = np.asarray(np.load((O if os.path.exists(O + nm + '.npy') else S) + nm + '.npy', mmap_mode='r')[:]).astype(np.float32); print(nm, 'ALL %.4f' % score(yv, p, VM)[0], ' '.join('r%d %.4f' % (k, score(yv[rv == k], np.ascontiguousarray(p[rv == k]), VM[rv == k])[0]) for k in range(4)), flush=True)
open(O + 'CT_READY', 'w').write('ok'); print('CT_READY', flush=True)
