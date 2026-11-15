"""Solo-train judge on ALL valid, with near/far row cells. usage: python cmp_q.py GROUP=NAME1,NAME2,.. ...  (groups computed in memory unless cached in w/q)"""
import numpy as np, sys, os, torch
sys.path.insert(0,'/workspace/cx'); os.chdir('/workspace/cx')
from common import *
Q='/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
VX,VY=load('valid'); VM=np.asarray(np.load(D+'valid_m.npy',mmap_mode='r')[:]); yv=np.asarray(VY[:]); TN=np.load(Q+'tonext.npy')
U=np.load(D+'valid_unit.npy'); rv=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1); C=np.load(D+'lt_cluster_valid.npy'); sp=splits()
v2=np.zeros(1873,bool); v2[sp['v2']]=True
def get(n):
    f=Q+f'q_{n}.npz'
    if os.path.exists(f): return np.load(f)['v'].astype(np.float32)
    if os.path.exists(f'/dev/shm/q_{n}.npz'): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
    ck=torch.load(f'runs/{n}.pt',weights_only=False); m=Net(ck['dscale'],**ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    v=predict(m,VX,np.arange(1873),bs=16); del m; torch.cuda.empty_cache(); return v.astype(np.float16).astype(np.float32)
seqc=[('ALL',np.ones(1873,bool)),('V2',v2),('V1',~v2)]+[(f'r{k}',rv==k) for k in range(4)]+[('r3noc1',(rv==3)&(C!=1))]
rowc=[('sm<5',rv<3,lambda t:t<5),('sm5-20',rv<3,lambda t:(t>=5)&(t<20)),('sm>=20',rv<3,lambda t:t>=20),('r3<20',rv==3,lambda t:t<20),('r3>=20',rv==3,lambda t:t>=20)]
def sc(v):
    out=[score(yv[s],v[s],VM[s])[0] for _,s in seqc]
    for nm,s,fn in rowc: out.append(score(yv[s],v[s],VM[s]&fn(TN[s]))[0])
    return np.array(out)
names=[n for n,_ in seqc]+[n for n,_,_ in rowc]
print(' '*26+' '.join(f'{n:>8s}' for n in names),flush=True)
G={}; E={}; M={}
for a in sys.argv[1:]:
    g,ns=a.split('='); ns=ns.split(','); S=[]; e=0
    for n in ns:
        v=get(n); s=sc(v); S.append(s); e=e+v; print(f'{n:<26s}'+' '.join(f'{x:8.4f}' for x in s),flush=True); del v
    S=np.array(S); G[g]=S; E[g]=e/len(ns); M[g]=sc(E[g])
    print(f'{g+" mean":<26s}'+' '.join(f'{x:8.4f}' for x in S.mean(0))); print(f'{g+" sd":<26s}'+' '.join(f'{x:8.4f}' for x in S.std(0,ddof=1))); print(f'{g+" ENS":<26s}'+' '.join(f'{x:8.4f}' for x in M[g]),flush=True)
gs=list(G); c=gs[0]
for g in gs[1:]:
    d=G[g].mean(0)-G[c].mean(0); print(f'{g+" - "+c+" singles":<26s}'+' '.join(f'{x:+8.4f}' for x in d)); print(f'{"   in sd of mean":<26s}'+' '.join(f'{x:+8.1f}' for x in d/(G[c].std(0,ddof=1)*np.sqrt(1/len(G[g])+1/len(G[c])))))
    print(f'{"ENS "+g+" - ENS "+c:<26s}'+' '.join(f'{x:+8.4f}' for x in M[g]-M[c])); print(f'{"("+c+"+"+g+")/2 - "+c:<26s}'+' '.join(f'{x:+8.4f}' for x in sc((E[c]+E[g])/2)-M[c]),flush=True)
for i in range(1,len(gs)):
    for j in range(i+1,len(gs)):
        a,b=gs[i],gs[j]; print(f'{b+" - "+a+" singles":<26s}'+' '.join(f'{x:+8.4f}' for x in G[b].mean(0)-G[a].mean(0))); print(f'{"ENS "+b+" - ENS "+a:<26s}'+' '.join(f'{x:+8.4f}' for x in M[b]-M[a]))
