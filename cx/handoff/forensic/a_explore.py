import numpy as np
D='/workspace/cx/data/'
VX=np.load(D+'valid_x.npy',mmap_mode='r')
x=np.asarray(VX[:40,:,104:112],np.float32)
for c in range(8):
    v=x[:,:,c].ravel(); u,cnt=np.unique(v,return_counts=True)
    print('a%d'%c,'nuniq',len(u),'min %.3f max %.3f mean %.3f sd %.3f'%(v.min(),v.max(),v.mean(),v.std()))
    o=np.argsort(-cnt)[:8]; print('   top', [(round(float(u[i]),4),int(cnt[i])) for i in o])
    print('   lowest vals', np.round(u[:10],4))
# row 0 behavior
x0=np.asarray(VX[:,0,104:112],np.float32); print('row0 mean',x0.mean(0).round(3)); print('row0 sd',x0.std(0).round(3))
x1=np.asarray(VX[:,1:200,104:112],np.float32).reshape(-1,8); print('rows1-200 mean',x1.mean(0).round(3))
xe=np.asarray(VX[:,-200:,104:112],np.float32).reshape(-1,8); print('last200 mean',xe.mean(0).round(3))
