import numpy as np
A=np.load('valid_a.npy',mmap_mode='r')
a=np.asarray(A[:300]).astype(np.float32).reshape(-1,8)
a0=a[:,0]; a7=a[:,7]
u7=np.unique(a7); print('a7 unique first 15',u7[:15].round(3))
# P(a7==min | a0 bin)
bins=np.quantile(a0[a0>-5],np.linspace(0,1,41))
idx=np.digitize(a0,bins)
for b in range(0,42,2):
    s=idx==b
    if s.sum()<100: continue
    print('a0 bin %2d [%.3f] n %7d  P(a7=0) %.3f  meanrank a7 %.3f'%(b,a0[s].mean(),s.sum(),(a7[s]<-5).mean(), a7[s].mean()))
# lagged: a7 count-like vs sum of previous dt
