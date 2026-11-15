"""Research-only causal reference for V1-fitted calibration; no deployment claim.
Call update(state, base_prediction) on EVERY row, including warmup. Call reset()
at every new sequence. No labels, scoring mask, or future data are accepted.
Parameter files contain coefficients fitted on V1, not on V2. This pure NumPy
reference has not been integrated into or optimized for the submission runtime.
"""
import json
import numpy as np

class CausalCalibration:
    def __init__(self, parameter_path, regime_classifier_path='/workspace/cx/runs/regime_clf.npz'):
        self.config = json.load(open(parameter_path))
        with np.load(regime_classifier_path) as z:
            self.clf = {k:z[k].copy() for k in z.files}
        self.reset()

    def reset(self):
        self.step = -1
        self.previous = None
        self.warmup = []
        self.regime = None
        self.warm_features = None
        self.emas = np.zeros(4,dtype=np.float64)

    def update(self, state, prediction):
        x=np.asarray(state,dtype=np.float32)
        if x.shape!=(112,) or not np.isfinite(x).all():
            raise ValueError('expected 112 finite features')
        self.step+=1
        if self.previous is None:
            d0=d1=0.0
        else:
            d0=float(np.abs(x[:22]-self.previous[:22]).mean())
            d1=float(np.abs(x[52:74]-self.previous[52:74]).mean())
        self.previous=x.copy()
        event=float(x[110]<-5)
        self.emas[:3]=(255/256)*self.emas[:3]+np.array([d0,d1,event])/256
        self.emas[3]=(2047/2048)*self.emas[3]+event/2048
        if self.step<99:
            self.warmup.append(x.copy())
            if self.step==98:
                w=np.array(self.warmup,dtype=np.float32);dw=np.abs(np.diff(w,axis=0))
                fc=np.r_[w.mean(0),w.std(0),dw.mean(0),(dw>1e-6).mean(0)]
                self.regime=int(np.argmax(((fc-self.clf['mu'])/self.clf['sd'])@self.clf['coef'].T+self.clf['b']))
                self.warm_features=np.array([np.log1p(dw[:,:22].mean(1).mean()),np.log1p(dw[:,52:74].mean(1).mean()),(w[:,110]<-5).mean(),(dw[:,22:44]>1e-6).mean()])
                self.warmup=[]
            return None
        p=np.asarray(prediction,dtype=np.float32)
        if p.shape!=(2,) or not np.isfinite(p).all():
            raise ValueError('expected two finite base predictions after warmup')
        kind=self.config['kind']
        if kind=='identity':return p.copy()
        d=self.config['parameters'][self.regime]
        f=np.r_[self.warm_features,np.log1p(self.emas[:2]),self.emas[2:]].astype(np.float32)
        cols=np.array(d['cols'],dtype=int)
        z=np.clip((f[cols]-np.array(d['mu'])[cols])/np.array(d['sd'])[cols],-5,5)
        beta=np.array(d['beta']);q=np.empty(2,dtype=np.float32)
        for t in range(2):
            a=np.array([p[t]]) if kind=='scale' else np.r_[p[t],1,p[t]*z]
            q[t]=a@beta[t]
        return q
