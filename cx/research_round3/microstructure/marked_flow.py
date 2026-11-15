"""Causal adaptation of conditional trade-flow ideas to anonymous LOB features.

Events are observable proxies, not claimed true buy/sell transaction labels.
Co-occurrence uses rows t-8..t-1 only. No future neighbourhood is inspected.
The baseline and conditional versions share marks, time scales and context.
"""
import numpy as np
from scipy.signal import lfilter

TAUS = (4., 32., 256.)
RECENT = 8
TRADE = ((44,52),(96,104))
VOL = ((22,33,33,44),(74,85,85,96))


def event_marks(x, scale, previous=None):
    x=np.asarray(x,np.float32)
    prev=x[:1] if previous is None else np.asarray(previous,np.float32)[None]
    d=x-np.concatenate([prev,x[:-1]],axis=0)
    events=np.column_stack([x[:,109] < -5,(d[:,96:104]!=0).any(1)])
    marks=[]
    for lo,hi in TRADE:
        marks.append(np.clip(d[:,lo:hi]*scale[lo:hi],-5,5))
    return events, np.stack(marks,axis=1)


def context(x, scale, previous=None):
    x=np.asarray(x,np.float32)
    out=[x[:,104:112]]
    for a,b,c,d in VOL:
        bid=x[:,a:b].mean(1); ask=x[:,c:d].mean(1)
        out.append(np.column_stack([bid,ask,bid-ask]))
    return np.concatenate(out,axis=1).astype(np.float32)


def batch_features(x,scale):
    x=np.asarray(x,np.float32); n=len(x)
    ev,marks=event_marks(x,scale)
    prior=np.zeros_like(ev)
    for i in range(2):
        count=np.concatenate([[0],np.cumsum(ev[:,i],dtype=np.int64)])
        prior[:,i]=count[np.arange(n)]-count[np.maximum(0,np.arange(n)-RECENT)]>0
    raw=np.zeros((n,2,4,8),np.float32)
    for i in range(2):
        cls=prior[:,i].astype(int)+2*prior[:,1-i].astype(int)
        raw[np.arange(n),i,cls]=marks[:,i]*ev[:,i,None]
    ordinary=raw.sum(2).reshape(n,-1)
    cond=raw.reshape(n,-1)
    cf=[]; uf=[]
    for tau in TAUS:
        cf.append(lfilter([1/tau],[1,-(1-1/tau)],cond,axis=0).astype(np.float32))
        uf.append(lfilter([1/tau],[1,-(1-1/tau)],ordinary,axis=0).astype(np.float32))
    ctx=context(x,scale)
    return np.concatenate([ctx]+uf,axis=1),np.concatenate([ctx]+cf,axis=1)


class MarkedFlow:
    """Single-row implementation; call reset for every independent sequence."""
    def __init__(self,scale):
        self.scale=np.asarray(scale,np.float32);self.reset()
    def reset(self):
        self.prev=None;self.history=np.zeros((RECENT,2),bool);self.pos=0
        self.states=np.zeros((len(TAUS),2,4,8),np.float64)
    def update(self,row):
        row=np.asarray(row,np.float32)
        ev,marks=event_marks(row[None],self.scale,self.prev)
        ev=ev[0];marks=marks[0];prior=self.history.any(0)
        raw=np.zeros((2,4,8),np.float64)
        for i in range(2):
            cls=int(prior[i])+2*int(prior[1-i]);raw[i,cls]=marks[i]*ev[i]
        for j,tau in enumerate(TAUS):self.states[j]=(1-1/tau)*self.states[j]+raw/tau
        self.history[self.pos]=ev;self.pos=(self.pos+1)%RECENT
        self.prev=row.copy();ctx=context(row[None],self.scale)[0]
        ordinary=np.concatenate([ctx]+[s.sum(1).reshape(-1).astype(np.float32) for s in self.states])
        conditional=np.concatenate([ctx]+[s.reshape(-1).astype(np.float32) for s in self.states])
        return ordinary,conditional
