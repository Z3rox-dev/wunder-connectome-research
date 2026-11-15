import numpy as np, hashlib
D='/workspace/cx/data/'
for nm in ('train','valid'):
    X=np.load(D+nm+'_x.npy',mmap_mode='r'); Y=np.load(D+nm+'_y.npy',mmap_mode='r'); S=np.load(D+nm+'_seq.npy')
    h=hashlib.md5()
    for i in (0, 7, len(X)//3, len(X)//2, len(X)-1): h.update(np.asarray(X[i]).tobytes()); h.update(np.asarray(Y[i]).tobytes())
    print(nm, X.shape, X.dtype, Y.dtype, hashlib.md5(S.tobytes()).hexdigest()[:10], h.hexdigest()[:12])
M=np.load(D+'valid_m.npy',mmap_mode='r'); print('mask', M.shape, M.dtype, int(np.asarray(M[:200]).sum()))
