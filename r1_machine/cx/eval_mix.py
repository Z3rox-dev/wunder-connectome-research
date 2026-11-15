"""Robust evaluation: full-valid score, per-regime scores, and score with regimes re-weighted to the TRAIN mix
(sequence-level importance weights, deterministic), plus train-holdout score with predicted-mask weights."""
import sys, os, numpy as np, torch
from common import *
X,Y=load('train'); VX,VY=load('valid'); VM=np.load(D+'valid_m.npy',mmap_mode='r'); PM=np.load(D+'train_pm.npy',mmap_mode='r'); sp=splits()
UT=np.load(D+'train_unit.npy'); UV=np.load(D+'valid_unit.npy'); US=(0.125,0.241,0.469,0.657)
reg=lambda U: np.argmin(np.abs(U[:,None]-np.array(US)[None]),1)
rv=reg(UV); rt=reg(UT); tm=np.bincount(rt,minlength=4)/len(rt); vm=np.bincount(rv,minlength=4)/len(rv); sw=(tm/vm)[rv]     # per valid sequence weight
yv=np.asarray(VY[:]); mv=np.asarray(VM[:]); mw=mv.astype(np.float32)*sw[:,None]; idh=sp['hold']; yh=np.asarray(Y[idh]); wh=np.asarray(PM[idh]).astype(np.float32)
def get(n):
    f=f'/dev/shm/q_{n}.npz'
    if os.path.exists(f): z=np.load(f); return z['v'].astype(np.float32),z['h'].astype(np.float32)
    ck=torch.load(f'runs/{n}.pt',weights_only=False); m=Net(ck['dscale'],**ck['cfg']).cuda(); m.load_state_dict(ck['sd'])
    v=predict(m,VX,np.arange(1873),bs=32); h=predict(m,X,idh,bs=32); np.savez(f,v=v.astype(np.float16),h=h.astype(np.float16)); return v,h
def rep(name,v,h):
    pr=' '.join('%.3f'%score(yv[rv==k],v[rv==k],mv[rv==k])[0] for k in range(4))
    print(f'{name:28s} valid {score(yv,v,mv)[0]:.4f} | train-mix valid {score(yv,v,mw)[0]:.4f} | train-holdout {score(yh,h,wh)[0]:.4f} | regimes[{pr}]',flush=True)
acc=None
for n in sys.argv[1:]:
    v,h=get(n); rep(n,v,h); acc=(v,h) if acc is None else (acc[0]+v,acc[1]+h)
k=len(sys.argv)-1
if k>1: rep('ENSEMBLE of all',acc[0]/k,acc[1]/k)
