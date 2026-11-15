"""Small inference reference for an already-selected frozen blend.

Both base and candidate must be causal predictions computed for the current row.
The caller supplies a causal regime estimate, resets all backbone states per
sequence, and handles the 99-row warmup. No labels or scoring mask are accepted.
The baseline is the strong three-family static readout frozen with the bundle.
"""
import json
from pathlib import Path
import numpy as np

class FrozenBlend:
    def __init__(self,selection_lock_path,kind='delta'):
        path=Path(selection_lock_path);lock=json.loads(path.read_text());self.spec=dict(lock['selection'][kind]);self.alpha=float(self.spec['alpha']);self.route=self.spec['route']
        if self.route not in ['global','r3_only'] or not 0<=self.alpha<=1:raise ValueError('invalid frozen blend')
    def __call__(self,base,candidate,regime):
        base=np.asarray(base,np.float32);candidate=np.asarray(candidate,np.float32)
        if base.shape!=(2,) or candidate.shape!=(2,) or not np.isfinite(base).all() or not np.isfinite(candidate).all():raise ValueError('expected two finite predictions from each component')
        if self.route=='r3_only' and regime!=3:return base.copy()
        return ((1-self.alpha)*base+self.alpha*candidate).astype(np.float32)
