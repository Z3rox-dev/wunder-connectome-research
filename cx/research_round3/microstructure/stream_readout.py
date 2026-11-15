"""Reference causal residual readout for frozen models, not a submission package.

Caller updates features every row, passes current backbone hidden/prediction on
prediction rows, and resets this state plus backbone state at every sequence.
"""
import json
from pathlib import Path
import numpy as np
import lightgbm as lgb
from marked_flow import MarkedFlow

class ResidualReadout:
    def __init__(self,folder,scale,kind='conditional'):
        folder=Path(folder);lock=json.loads((folder/'selection_lock.json').read_text())
        self.kind=kind;self.feature_state=MarkedFlow(scale)
        self.spec=lock['matched_gbm_control'] if kind=='matched_gbm' else lock['selection'][kind]
        self.feature_kind='ordinary' if kind=='matched_gbm' else kind
        if self.spec['method']=='lgb':
            self.models=[lgb.Booster(model_file=str(folder/f'{self.feature_kind}_target{k}.txt')) for k in range(2)]
        else:self.ridge=dict(np.load(folder/f'{self.feature_kind}_ridge_selected.npz'))
        self.current=None
    def reset(self):self.feature_state.reset();self.current=None
    def update(self,row):self.current=self.feature_state.update(row)
    def correct(self,prediction,hidden,regime):
        if self.current is None:raise RuntimeError('update current row before prediction')
        p=np.asarray(prediction,np.float32);h=np.asarray(hidden,np.float16).astype(np.float32)
        if p.shape!=(2,) or h.shape!=(192,):raise ValueError('expected two predictions and hidden192')
        if regime!=3:return p.copy()
        x=[p,h]
        if self.feature_kind!='hidden':x.append(self.current[0 if self.feature_kind=='ordinary' else 1].astype(np.float16).astype(np.float32))
        x=np.concatenate(x)[None]
        if self.spec['method']=='lgb':
            d=np.array([m.predict(x,num_iteration=self.spec['rounds'],num_threads=1)[0] for m in self.models],np.float32)*self.spec['alpha']
        else:
            r=self.ridge;z=np.clip((x-r['mu'])/r['sd'],-6,6).astype(np.float64)
            d=(np.c_[np.ones(1),z]@r['beta'].T*float(r['alpha']))[0].astype(np.float32)
        return p+d
