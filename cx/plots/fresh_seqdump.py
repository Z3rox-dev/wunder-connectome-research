import numpy as np, sys
D='/workspace/cx/data/'
X=np.load(D+'valid_x.npy',mmap_mode='r'); Y=np.load(D+'valid_y.npy',mmap_mode='r'); U=np.load(D+'valid_unit.npy')
u=float(sys.argv[1]) if len(sys.argv)>1 else 0.657
ids=np.flatnonzero(np.abs(U-u)<0.01)
s=ids[int(sys.argv[2]) if len(sys.argv)>2 else 0]
x=np.asarray(X[s],np.float32); y=np.round(np.asarray(Y[s])/U[s]).astype(int)
ev=np.flatnonzero(x[:,110]<-5)
chg=np.flatnonzero(np.any(y[1:]!=y[:-1],1))+1
print('seq',s,'events',len(ev),'label changes',len(chg),'label changes on event rows',np.isin(chg,ev).mean(), 'changes at ev+1', np.isin(chg,ev+1).mean())
# per event interval, label
for k in range(5,80):
    a=ev[k]; b=ev[k+1]
    print(a, b-a, tuple(y[a]), tuple(y[a-1]), 'x0..3', np.round(x[a,[0,11,44,45]],2), 'a', np.round(x[a,104:112],2))
