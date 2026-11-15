"""Research-only causal conditional ensemble. All family models must themselves
be causal and reset per sequence. This readout does not call the family models,
read labels, or use the evaluation mask. Intended first as a teacher-side
experiment; CPU submission runtime has not been established.
"""
import json
import numpy as np
from pathlib import Path

class CausalFamilyReadout:
    def __init__(self,config_path=None,classifier_path='/workspace/cx/runs/regime_clf.npz'):
        self.config=json.load(open(config_path or Path(__file__).with_name('readout_v1.json')))
        with np.load(classifier_path) as z:self.clf={k:z[k].copy() for k in z.files}
        self.reset()
    def reset(self):
        self.step=-1;self.last_event=0;self.ema256=0.;self.ema2048=0.;self.regime=None;self.warm=[]
    def readout(self,predictions,context,regime):
        p=np.asarray(predictions,dtype=np.float32)
        if p.shape!=(3,2) or not np.isfinite(p).all():raise ValueError('expected 3 family predictions, each with 2 finite targets')
        st=self.config['static'];kind=st['kind']
        if kind=='minGRU':base=p[0].copy()
        elif kind=='uniform_members':base=np.einsum('kt,k->t',p,np.array([8,3,1])/12).astype('f')
        elif kind=='uniform_families':base=p.mean(0)
        else:
            base=np.empty(2,np.float32)
            for t in range(2):
                a=np.r_[p[:,t],1.] if kind=='same_target' else np.r_[p.ravel(),1.]
                base[t]=a@np.array(st['coefficients'][regime][t])
        cfg=self.config['conditional']
        if cfg['kind']=='identity':return base
        out=base.copy()
        for t in range(2):
            mean=p[:,t].mean();std=p[:,t].std()
            confidence=np.array([abs(mean),std,std/(.1+abs(mean)),np.mean(np.sign(p[:,t])!=np.sign(mean)),abs(p[:,0].mean()-p[:,1].mean())])
            f=confidence if cfg['kind']=='confidence' else np.asarray(context) if cfg['kind']=='context' else np.r_[confidence,context]
            d=cfg['parameters'][regime][t];z=np.clip((f-np.array(d['mu']))/np.array(d['sd']),-5,5)
            a=((p[1:,t]-p[0,t])[:,None]*z[None,:]).ravel()
            out[t]+=a@np.array(d['beta'])
        return out
    def update(self,state,family_predictions=None):
        x=np.asarray(state,dtype=np.float32)
        if x.shape!=(112,) or not np.isfinite(x).all():raise ValueError('expected112 finite features')
        self.step+=1;event=float(x[110]<-5)
        if event:self.last_event=self.step
        self.ema256=self.ema256*(255/256)+event/256;self.ema2048=self.ema2048*(2047/2048)+event/2048
        if self.step<99:
            self.warm.append(x.copy())
            if self.step==98:
                w=np.array(self.warm,dtype=np.float32);dw=np.abs(np.diff(w,axis=0));f=np.r_[w.mean(0),w.std(0),dw.mean(0),(dw>1e-6).mean(0)]
                self.regime=int(np.argmax(((f-self.clf['mu'])/self.clf['sd'])@self.clf['coef'].T+self.clf['b']));self.warm=[]
            return None
        ctx=np.array([np.log1p(self.step-self.last_event),self.ema256,self.ema2048],dtype=np.float32)
        return self.readout(family_predictions,ctx,self.regime)
