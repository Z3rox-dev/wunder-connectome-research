"""Actual frozen-backbone sparse joint-support experiment. Confirmatory r3-only test: chosen from fit support counts before reviewing first outer results. Outer V2 scored only after r3_selection.json committed."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[k]='1'
import ast,copy,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
ROOT=Path('/workspace/cx');OUT=Path(__file__).resolve().parent
EDGES=np.array([-1.9,-1.4,-1.,-.7,-.45,-.2,-1e-6,1e-6,.2,.45,.7,1.,1.4,1.9],np.float32)
UNITS=np.array([.125,.241,.469,.657],np.float32)
DEVICE='cuda';torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.35)

def score(y,p,rw):
    y=np.clip(np.asarray(y,np.float64),-2,2);p=np.clip(np.asarray(p,np.float64),-2,2)
    w=np.abs(y)*np.asarray(rw,np.float64)[:,None];s=w.sum(0)
    yc=y-(w*y).sum(0)/s;pc=p-(w*p).sum(0)/s
    c=(w*yc*pc).sum(0)/np.sqrt((w*yc*yc).sum(0)*(w*pc*pc).sum(0))
    return float(c.mean())

def moment(y,p,rw):
    y=np.clip(y.astype(np.float64),-2,2);p=np.clip(p.astype(np.float64),-2,2);w=np.abs(y)*rw[:,None]
    return np.stack([w.sum(0),(w*y).sum(0),(w*p).sum(0),(w*y*y).sum(0),(w*p*p).sum(0),(w*y*p).sum(0)],-1)
def ms(s):
    a,b,c,d,e,f=s.T
    return float(((f-b*c/a)/np.sqrt((d-b*b/a)*(e-c*c/a))).mean())

def prepare():
    meta=json.loads((OUT/'cache_ready.json').read_text());raw={k:np.load(OUT/f'{k}.npy',mmap_mode='r') for k in ['h','logits','pred','y','weight','regime','split','seq']}
    nseq,K=raw['weight'].shape
    split=np.repeat(raw['split'],K);reg=np.repeat(raw['regime'],K).astype(np.int64)
    y=np.clip(np.asarray(raw['y']).reshape(-1,2).copy(),-2,2);rw=np.asarray(raw['weight']).reshape(-1).copy()
    fit=np.flatnonzero((split<=1)&(rw>0));tune=np.flatnonzero((split==2)&(rw>0))
    train_w=rw.copy();train_w[split==1]*=3
    hh=np.asarray(raw['h']).reshape(-1,192).astype(np.float32)
    mu=hh[fit].mean(0);sd=hh[fit].std(0).clip(.05)
    h=np.clip((hh-mu)/sd,-8,8)
    lg=np.asarray(raw['logits']).reshape(-1,2,15).astype(np.float32)
    # Tables and sparse support depend only on the head's fitting partition.
    i_m1=np.zeros((4,2,15),np.float32);i_m0=np.full((4,2,15),.001,np.float32)
    supports=np.zeros((4,96,2),np.float32);active=np.zeros((4,96),bool)
    j_m1=np.zeros((4,96,2),np.float32);j_m0=np.full((4,96,2),.001,np.float32)
    classes=np.zeros(len(y),np.int64);coverage={}
    for r in range(4):
        ids=fit[reg[fit]==r];yr=y[ids];wr=train_w[ids];wr=wr/wr.mean()
        for k in range(2):
            lab=np.searchsorted(EDGES,yr[:,k],side='left')
            cnt=np.bincount(lab,weights=wr,minlength=15)
            s1=np.bincount(lab,weights=wr*np.abs(yr[:,k])*yr[:,k],minlength=15)
            s0=np.bincount(lab,weights=wr*np.abs(yr[:,k]),minlength=15)
            i_m1[r,k]=s1/np.maximum(cnt,1);i_m0[r,k]=np.maximum(s0/np.maximum(cnt,1),.001)
        q=np.rint(yr/UNITS[r]).astype(np.int16)
        uq,inv=np.unique(q,axis=0,return_inverse=True)
        mass=np.bincount(inv,weights=wr);order=np.argsort(-mass)[:96];sup=uq[order].astype(np.float32)
        kc=len(sup);supports[r,:kc]=sup;active[r,:kc]=True
        # Empty padded logits always masked; all scored labels assigned to nearest fit-supported tick pair.
        cls=np.zeros(len(ids),int)
        for i in range(0,len(ids),4096):
            d=((yr[i:i+4096,None]/UNITS[r]-sup[None])**2).sum(2);cls[i:i+4096]=d.argmin(1)
        classes[ids]=cls
        cnt=np.bincount(cls,weights=wr,minlength=kc)
        for k in range(2):
            prior=np.clip(sup[:,k]*UNITS[r],-2,2)
            s1=np.bincount(cls,weights=wr*np.abs(yr[:,k])*yr[:,k],minlength=kc)
            s0=np.bincount(cls,weights=wr*np.abs(yr[:,k]),minlength=kc)
            # 20 effective observations shrinking rare classes to their actual pair-template support.
            j_m1[r,:kc,k]=(s1+20*np.abs(prior)*prior)/(cnt+20)
            j_m0[r,:kc,k]=np.maximum((s0+20*np.abs(prior))/(cnt+20),.001)
        coverage[str(r)]={'classes':kc,'unique_quantized_pairs':len(uq),'exact_pair_fit_mass':float(mass[order].sum()/mass.sum()),'fit_rows':len(ids)}
    np.savez(OUT/'fit_tables.npz',ind_m1=i_m1,ind_m0=i_m0,joint_m1=j_m1,joint_m0=j_m0,support_tick_pairs=supports,active=active,h_mu=mu,h_sd=sd)
    # Product-of-marginals base logits on sparse per-regime actual pair support.
    b0=np.searchsorted(EDGES,np.clip(supports[:,:,0]*UNITS[:,None],-2,2),side='left')
    b1=np.searchsorted(EDGES,np.clip(supports[:,:,1]*UNITS[:,None],-2,2),side='left')
    arrays={'h':torch.tensor(h,device=DEVICE),'lg':torch.tensor(lg,device=DEVICE),
            'y':torch.tensor(y,device=DEVICE),'r':torch.tensor(reg,device=DEVICE),
            'rw':torch.tensor(train_w/train_w[fit].mean(),device=DEVICE),
            'cls':torch.tensor(classes,device=DEVICE),
            'yb':torch.tensor(np.searchsorted(EDGES,y,side='left'),device=DEVICE)}
    tables={k:torch.tensor(v,device=DEVICE) for k,v in {'i1':i_m1,'i0':i_m0,'j1':j_m1,'j0':j_m0,'active':active,'b0':b0,'b1':b1}.items()}
    return raw,arrays,tables,fit,tune,split,reg,y,rw,coverage

class Head(nn.Module):
    def __init__(self,kind,tables):
        super().__init__();self.kind=kind;self.tables=tables;self.outputs=30 if kind=='independent' else 96
        self.w=nn.Parameter(torch.zeros(4,192,self.outputs,device=DEVICE));self.b=nn.Parameter(torch.zeros(4,self.outputs,device=DEVICE))
    def forward(self,h,lg,r):
        # Group by regime avoids materializing [batch,192,96] parameter copies.
        res=torch.empty((len(h),self.outputs),device=h.device)
        for k in range(4):
            idx=torch.where(r==k)[0]
            if len(idx):res[idx]=h[idx]@self.w[k]+self.b[k]
        if self.kind=='independent':
            logits=lg+res.reshape(-1,2,15);pr=logits.softmax(-1)
            p=(pr*self.tables['i1'][r]).sum(-1)/((pr*self.tables['i0'][r]).sum(-1)+1e-4)
        else:
            base=torch.gather(lg[:,0],1,self.tables['b0'][r])+torch.gather(lg[:,1],1,self.tables['b1'][r])
            logits=(base+res).masked_fill(~self.tables['active'][r],-1e4);pr=logits.softmax(-1)
            p=(pr[:,:,None]*self.tables['j1'][r]).sum(1)/((pr[:,:,None]*self.tables['j0'][r]).sum(1)+1e-4)
        return p,logits

@torch.no_grad()
def predict(model,a,ids):
    result=[]
    for i in range(0,len(ids),8192):
        ix=torch.as_tensor(ids[i:i+8192],device=DEVICE);p,_=model(a['h'][ix],a['lg'][ix],a['r'][ix]);result.append(p.cpu().numpy())
    return np.concatenate(result)

def loss(model,a,ix):
    y=a['y'][ix];rw=a['rw'][ix];p,lg=model(a['h'][ix],a['lg'][ix],a['r'][ix]);p=p.clamp(-2,2)
    w=y.abs()*rw[:,None];sw=w.sum(0).clamp_min(1e-6)
    yc=y-(w*y).sum(0)/sw;pc=p-(w*p).sum(0)/sw
    corr=(w*yc*pc).sum(0)/torch.sqrt((w*yc*yc).sum(0)*(w*pc*pc).sum(0)+1e-8)
    mse=(w*(p-y)**2).sum(0)/sw
    if model.kind=='independent':
        ce=F.cross_entropy(lg.reshape(-1,15),a['yb'][ix].reshape(-1),reduction='none').reshape(-1,2).sum(1)
    else:ce=F.cross_entropy(lg,a['cls'][ix],reduction='none')
    return (1-corr).mean()+.1*mse.mean()+.35*(ce*rw).sum()/rw.sum()+.001*model.w.square().sum()/4

def main():
    t0=time.time();raw,a,tables,fit,tune,split,reg,y,rw,coverage=prepare()
    orig=np.asarray(raw['pred']).reshape(-1,2)
    fit=fit[reg[fit]==3]
    baseline_tune=score(y[tune],orig[tune],rw[tune]);print('BASE TUNE',baseline_tune,'support',coverage,flush=True)
    epochs=[0,1,2,4,8,12,20];history={};selections={};states={};seeds=[701,1701]
    # SAME row samples, objective, lr, steps and independent per-regime residual setup for both forms.
    for kind in ['independent','sparse_joint']:
        accum={e:[] for e in epochs};kindstates={}
        for seed in seeds:
            torch.manual_seed(seed);model=Head(kind,tables);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1)
            for ep in range(21):
                if ep>0:
                    perm=torch.as_tensor(fit,device=DEVICE)[torch.randperm(len(fit),device=DEVICE)]
                    for j in range(0,len(fit),4096):
                        ix=perm[j:j+4096];ll=loss(model,a,ix);opt.zero_grad();ll.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                if ep in epochs:
                    pr=predict(model,a,tune);pr[reg[tune]!=3]=orig[tune][reg[tune]!=3];accum[ep].append(pr)
                    kindstates[(seed,ep)]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    print('HEAD',kind,'seed',seed,'epoch',ep,'tune',score(y[tune],pr,rw[tune]),'elapsed',round(time.time()-t0,1),flush=True)
            del model,opt
        options=[]
        for ep in epochs:
            pr=np.mean(accum[ep],0)
            for alpha in [0.,.1,.25,.5,1.]:
                s=score(y[tune],(1-alpha)*orig[tune]+alpha*pr,rw[tune]);options.append({'epoch':ep,'alpha':alpha,'tune_score':s})
        # Deterministic tie preference: baseline, then earlier epoch/smaller alpha.
        best=max(options,key=lambda x:(x['tune_score'],-x['alpha'],-x['epoch']))
        history[kind]=options;selections[kind]=best
        states[kind]=[kindstates[(seed,best['epoch'])] for seed in seeds]
        print('SELECTED',kind,best,flush=True)
    selection={'baseline_tune':baseline_tune,'selections':selections,'support':coverage,'seeds':seeds,'tune_history':history,
               'selection_uses':'V1 inner tune312 sequences only; r3-only head refit; other regimes exactly original','outer_v2_scored':False,
               'matched':'independent CE is SUM of both marginal CE, joint CE one joint-label likelihood; same backbone,data,weightedBayes,optimizer,loss,steps,regime specialization; sparse joint has more head parameters (74,112 vs23,160)',
               'fit_rows':len(fit),'tune_rows':len(tune),'fixed_epochs':epochs,'fixed_blends':[0,.1,.25,.5,1.]}
    (OUT/'matched_r3_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    torch.save({'states':states,'selection':selection,'tables':{k:v.cpu() for k,v in tables.items()}},OUT/'matched_r3_heads_selected.pt')
    # Outer evaluation starts only after the above choice has been frozen on disk.
    test=np.flatnonzero((split==3)&(rw>0));preds={'original':orig[test]}
    for kind in states:
        pp=[]
        for sd in states[kind]:
            model=Head(kind,tables);model.load_state_dict(sd);pp.append(predict(model,a,test))
        pure=np.mean(pp,0);pure[reg[test]!=3]=orig[test][reg[test]!=3];alpha=selections[kind]['alpha']
        preds[kind]=(1-alpha)*orig[test]+alpha*pure
        # Pure-head result is a diagnostic of a preselected epoch, not a separately selected submission.
        preds[kind+'_pure']=pure
    result={'selection':selection,'v2':{},'wall_seconds':time.time()-t0,'gpu_peak_bytes':torch.cuda.max_memory_allocated()}
    rng=np.random.RandomState(818);nseq=len(raw['split']);row_seq=np.repeat(np.arange(nseq),160)[test];unique=np.unique(row_seq)
    for name,p in preds.items():
        ss={'global':score(y[test],p,rw[test]),'regimes':{str(r):score(y[test][reg[test]==r],p[reg[test]==r],rw[test][reg[test]==r]) for r in range(4)}}
        pm=np.array([moment(y[test][row_seq==s],p[row_seq==s],rw[test][row_seq==s]) for s in unique])
        base=np.array([moment(y[test][row_seq==s],preds['original'][row_seq==s],rw[test][row_seq==s]) for s in unique])
        bs=[]
        for b in range(1000):
            ix=rng.randint(0,len(unique),len(unique));bs.append(ms(pm[ix].sum(0))-ms(base[ix].sum(0)))
        ss['delta_original']=ss['global']-score(y[test],preds['original'],rw[test]);ss['paired_sequence_bootstrap95']=np.quantile(bs,[.025,.975]).tolist()
        result['v2'][name]=ss
    np.savez_compressed(OUT/'matched_r3_v2_sample_predictions.npz',**preds,y=y[test],weight=rw[test],regime=reg[test],cache_seq=row_seq)
    (OUT/'matched_r3_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESULT',json.dumps(result['v2']),flush=True)
    print('FINISHED',round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()
