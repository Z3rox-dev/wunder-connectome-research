import numpy as np
A=np.load('valid_a.npy',mmap_mode='r')
for s in [0,1,2,500,1000]:
    a=np.asarray(A[s]).astype(np.float32)
    print('seq',s,'a1 first 30',a[:30,1].round(2))
    print('   a1 corr lag1 %.3f, corr with a0 %.3f, a4 %.3f; frac changes %.3f'%(np.corrcoef(a[1:,1],a[:-1,1])[0,1],np.corrcoef(a[:,1],a[:,0])[0,1],np.corrcoef(a[:,1],a[:,4])[0,1],(np.diff(a[:,1])!=0).mean()))
    print('   a1 mean by 2000-row block',[round(float(a[i:i+2000,1].mean()),2) for i in range(0,20000,2000)])
