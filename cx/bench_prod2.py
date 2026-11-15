import time, sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import D
X = np.load(D + 'train_x.npy', mmap_mode='r'); r = np.random.RandomState(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
t = time.perf_counter(); n = 150
for i in range(n): ti = np.sort(r.choice(10607, 16, replace=False)); xs = np.asarray(X[ti])
print('random 16-seq reads: %.0f ms/batch' % ((time.perf_counter() - t) / n * 1000))
