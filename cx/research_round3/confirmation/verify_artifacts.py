"""Verify frozen files, row alignment and final scores directly with official metric."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['TORCH_NT']='1'
from pathlib import Path
import sys,json
import numpy as np
P=Path(__file__).resolve().parent;sys.path[:0]=[str(P),'/workspace/cx']
from evaluate import sha
from common import wcorr_np,splits
W=P/'matched_finetune'
def main():
 s=json.loads((W/'selection_lock.json').read_text());f=json.loads((W/'final_checkpoint_lock.json').read_text());u=json.loads((W/'supplemental_checkpoint_lock.json').read_text())
 assert sha(W/'selection_lock.json')==f['selection_lock_sha256']==u['selection_lock_sha256']
 assert sha(W/'final_checkpoint_lock.json')==u['primary_checkpoint_lock_sha256']
 for lock in [s,f,u]:
  for p,h in lock['asset_sha256'].items():assert sha(p)==h
  for group in lock['groups'].values():
   for m in group:assert sha(m['frozen'])==m['sha256']
 assert set(s['training_ids']).isdisjoint(s['selection_ids'])
 assert set(f['fit_ids'])==set(splits()['v1']) and set(f['fit_ids']).isdisjoint(splits()['v2'])
 primary=json.loads((W/'v2_results.json').read_text());supp=json.loads((W/'supplemental/v2_results.json').read_text())
 with np.load('/workspace/cx/research_round2/delta_eval/baseline_v2.npz')as z:y=np.array(z['y']);seq=np.array(z['seq']);row=np.array(z['row'])
 err=0.;count=0
 for n in ['head_only','combined','full_ft','b2p']:
  for kind in ['pair','blend']:
   path=W/f'v2_{n}_{kind}_predictions.npz'
   if not path.exists():path=W/'supplemental'/f'v2_{n}_{kind}_predictions.npz'
   with np.load(path)as z:
    assert np.array_equal(z['seq'],seq) and np.array_equal(z['row_index'],row);p=np.array(z['prediction']);assert np.isfinite(p).all()
   score=.5*(wcorr_np(y[:,0],p[:,0])+wcorr_np(y[:,1],p[:,1]))
   err=max(err,abs(score-supp['scores'][n+'_'+kind]['mean']));count+=1
 assert err<1e-11,err
 out={'prediction_artifacts_checked':count,'official_metric_max_error':err,'frozen_file_hashes_valid':True,'source_train624_excludes_selection312':True,'refit936_excludes_V2':True,'scored_rows':len(seq),'V2_sequences':len(np.unique(seq)),'primary_and_supplemental_base_score_identical':primary['scores']['static']==supp['scores']['static'],'no_new_inference':True}
 (W/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
