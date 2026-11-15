"""In-period judge: models trained on train + V1x3, scored on V2 only (never seen). usage: python eval_inp.py CTL1,CTL2,.. NEW1,NEW2,.. [NEAR1,.. GATE1,..]
If NEAR/GATE lists are given: mixture  w*a*NEAR + (1-w)*FAR  with FAR = ensemble of the CTL models, coefficients from the train-only fit, plus the hazard models' own predictions."""
import numpy as np, sys, os, torch
sys.path.insert(0,'/workspace/cx'); os.chdir('/workspace/cx')
from common import *
Q='/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
VX,VY=load('valid'); sp=splits(); I2=sp['v2']; VM=np.array(np.load(D+'valid_m.npy',mmap_mode='r')[:])[I2]; yv=np.asarray(VY[I2]); TN=np.load(Q+'tonext.npy')[I2]
U=np.load(D+'valid_unit.npy')[I2]; rv=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1); C=np.load(D+'lt_cluster_valid.npy')[I2]
@torch.no_grad()
def get(n, gate=False):
    f=Q+f'v2_{n}.npz'
    if os.path.exists(f): z=np.load(f); return (z['v'].astype(np.float32), z['g'].astype(np.float32) if 'g' in z.files else None)
    ck=torch.load(f'runs/{n}.pt',weights_only=False); qtd_=ck['cfg'].get('qtd', 0 if ('feat.um.W0' in ck['sd'] or ck['cfg'].get('unmix')!=1) else 1); m=Net(ck['dscale'],**{**ck['cfg'],'qtd':qtd_}).cuda(); m.load_state_dict(ck['sd']); m.eval(); H=getattr(m,'hz',0); nb=m.dist; RALL=np.argmin(np.abs(np.load(D+'valid_unit.npy')[:,None]-np.array([.125,.241,.469,.657])[None]),1)
    v=np.zeros((len(I2),L,2),np.float16); g=np.zeros((len(I2),L,H),np.float16) if H else None
    for i in range(0,len(I2),16):
        x=torch.from_numpy(np.asarray(VX[I2[i:i+16]])).cuda().float(); st=None; ps=[]
        if qtd_: m.feat.um.reg_r=torch.from_numpy(RALL[I2[i:i+16]]).cuda()
        for t in range(0,L,5000):
            with torch.autocast('cuda',dtype=torch.bfloat16): o,st=Net.forward(m,x[:,t:t+5000],st)
            ps.append(o.float())
        o=torch.cat(ps,1); v[i:i+16]=o[...,:2].cpu().numpy().astype(np.float16)
        if H: g[i:i+16]=o[...,2+2*nb+H*2*nb:].softmax(-1).cpu().numpy().astype(np.float16)
    if os.environ.get('CX_NOSAVEQ'): pass
    elif H: np.savez(f,v=v,g=g)
    else: np.savez(f,v=v)
    del m; torch.cuda.empty_cache(); return v.astype(np.float32), (g.astype(np.float32) if H else None)
seqc=[('V2',rv>=0)]+[(f'r{k}',rv==k) for k in range(4)]+[('r3noc1',(rv==3)&(C!=1)),('c0',(rv==3)&(C==0)),('c1',(rv==3)&(C==1)),('c2',(rv==3)&(C==2))]
rowc=[('r3<20',3,lambda t:t<20),('r3>=20',3,lambda t:t>=20),('sm<5',-1,lambda t:t<5),('sm>=20',-1,lambda t:t>=20)]
def sc(v):
    out=[score(yv[s],v[s],VM[s])[0] for _,s in seqc]
    for nm,g_,fn in rowc:
        s=(rv==3) if g_==3 else (rv<3); out.append(score(yv[s],v[s],VM[s]&fn(TN[s]))[0])
    return np.array(out)
names=[n for n,_ in seqc]+[n for n,_,_ in rowc]
ctl=[n for n in sys.argv[1].split(',') if n]; new=[n for n in sys.argv[2].split(',') if n]
print('                        '+' '.join(f'{n:>8s}' for n in names))
PC={n:get(n)[0] for n in ctl}; SC={n:sc(v) for n,v in PC.items()}
for n in ctl: print(f'{n:<24s}'+' '.join(f'{x:8.4f}' for x in SC[n]))
cm=np.mean(list(SC.values()),0); csd=np.std(list(SC.values()),0,ddof=1); print(f'{"CTL mean":<24s}'+' '.join(f'{x:8.4f}' for x in cm)); print(f'{"CTL sd":<24s}'+' '.join(f'{x:8.4f}' for x in csd))
PN={}
for n in new:
    PN[n]=get(n)[0]; s_=sc(PN[n]); print(f'{n:<24s}'+' '.join(f'{x:8.4f}' for x in s_)); print(f'{"   - CTL mean":<24s}'+' '.join(f'{x:+8.4f}' for x in s_-cm))
far=sum(PC.values())/len(PC); sf=sc(far); print(f'{"ENS CTL (FAR)":<24s}'+' '.join(f'{x:8.4f}' for x in sf))
if len(new)>1:
    en=sum(PN.values())/len(PN); print(f'{"ENS NEW":<24s}'+' '.join(f'{x:8.4f}' for x in sc(en))); print(f'{"ENS NEW - ENS CTL":<24s}'+' '.join(f'{x:+8.4f}' for x in sc(en)-sf))
    sn=np.array([sc(v) for v in PN.values()]); print(f'{"NEW mean - CTL mean":<24s}'+' '.join(f'{x:+8.4f}' for x in sn.mean(0)-cm)); print(f'{"   in sd of the mean":<24s}'+' '.join(f'{x:+8.1f}' for x in (sn.mean(0)-cm)/(csd*np.sqrt(1/len(new)+1/len(ctl)))))
    print(f'{"(ENS CTL+ENS NEW)/2-CTL":<24s}'+' '.join(f'{x:+8.4f}' for x in sc((far+en)/2)-sf))
if len(sys.argv)>4:
    nears=sys.argv[3].split(','); gates=sys.argv[4].split(',')
    pn=sum(get(n)[0] for n in nears)/len(nears); g=sum(get(n)[1] for n in gates)/len(gates)
    CA=np.array([1.25,1.25,1.0,.85]); CB=np.array([.25,.5,0,.75])
    for amp in (1.0,1.2):
        w=np.clip(CA[rv][:,None]*g[...,0]+CB[rv][:,None]*(g[...,1] if g.shape[-1]>2 else 0),0,1)[...,None]; mx=w*amp*pn+(1-w)*far
        ratio=np.array([np.sqrt((mx[rv==k][VM[rv==k]]**2).mean()/(far[rv==k][VM[rv==k]]**2).mean()) for k in range(4)]); mx=mx/ratio[rv][:,None,None]
        print(f'{"MIX amp %.1f - FAR"%amp:<24s}'+' '.join(f'{x:+8.4f}' for x in sc(mx)-sf))
    print(f'{"ENS NEAR - FAR":<24s}'+' '.join(f'{x:+8.4f}' for x in sc(pn)-sf))
