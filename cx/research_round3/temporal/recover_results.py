"""Reconstruct completed evaluation results from immutable moments after serialization-only failure."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
from evaluate import ms

def main():
 z=np.load(P/'full_v2_moments.npz');stats=z['moments'];names=z['names'].tolist();ids=z['seq'];reg=z['regime'];route=z['route'];lock=json.loads((P/'selection_lock.json').read_text());mask=np.load('/workspace/cx/data/valid_m.npy',mmap_mode='r')
 result={'selection':lock['selection'],'scores':{},'differences':{},'scored_rows':int(mask[ids,99:].sum()),'sequences':len(ids),'causal_regime_mismatches':int(np.sum(reg!=route)),'sha256':lock['sha256'],'note':'Frozen V1 choices. All moments saved after complete V2 inference. Original evaluator failed only while writing prediction row index due same name as row-memory predictions; reconstructed scores/CI here without re-inference or new selections. V2 historically explored; bootstrap conditional on chosen models.'}
 for k,n in enumerate(names):result['scores'][n]={'global':ms(stats[k].sum(0)),'by_regime':{str(r):ms(stats[k,reg==r].sum(0)) for r in range(4)}}
 rng=np.random.RandomState(75103)
 for ai,bi in [(2,1),(3,1),(4,1),(4,2),(4,3)]:
  dd=[]
  for _ in range(3000):
   ii=rng.randint(len(ids),size=len(ids));dd.append(ms(stats[ai,ii].sum(0))-ms(stats[bi,ii].sum(0)))
  result['differences'][f'{names[ai]}_minus_{names[bi]}']={'delta':ms(stats[ai].sum(0))-ms(stats[bi].sum(0)),'ci95':np.quantile(dd,[.025,.975]).tolist()}
 (P/'full_v2_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
