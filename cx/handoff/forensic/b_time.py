import numpy as np
D='/workspace/cx/data/'
VX=np.load(D+'valid_x.npy',mmap_mode='r')
A=np.empty((1873,20000,8),np.float16)
for i in range(0,1873,100): A[i:i+100]=VX[i:i+100,:,104:112]
np.save('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/forensic/valid_a.npy',A)
a0=A[:,:,0].astype(np.float32)
mx=a0.max(1); amx=a0.argmax(1)
print('max a0 quantiles',np.quantile(mx,[0,.1,.5,.9,.99,1]).round(3))
print('a0 global quantiles',np.quantile(a0[:,::50],[.5,.9,.99,.999,.9999]).round(3))
U=np.load(D+'valid_unit.npy'); R=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
dt=np.exp(3*a0); dt[a0<-5]=0
dur=dt.sum(1)
for r in range(4):
    s=R==r; print('reg',r,'n',s.sum(),'dur quantiles',np.quantile(dur[s],[.05,.25,.5,.75,.95]).round(0),'maxshare',np.quantile((dt.max(1)/dur)[s],[.5,.9,.99]).round(3))
np.save('dur.npy',dur)
