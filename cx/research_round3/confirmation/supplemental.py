"""Pre-V2 extension: teacher blend B2P vs ordinary-FT blend, with two endpoints.

The immutable primary selection remains combined-pair vs head-only-pair.
This sidecar freezes only additional full-V1 refits; no V2-informed choices.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import evaluate as shared
PROTOCOL=HERE/'extension_protocol.json'


def freeze(args,work):
 assert not list(work.glob('v2*')),'Supplemental checkpoint choice must precede ALL current V2 outputs'
 selection_path=work/'selection_lock.json';selection=json.loads(selection_path.read_text());primary_path=work/'final_checkpoint_lock.json';primary=json.loads(primary_path.read_text())
 assert shared.sha(selection_path)==primary['selection_lock_sha256'];shared.verify_assets(primary['asset_sha256'])
 protocol=json.loads(PROTOCOL.read_text());assert protocol['selection_lock_sha256']==shared.sha(selection_path)
 config=shared.configuration(args.config);assert set(config)=={'b2p','full_ft'}
 fit,tune=shared.training_ids();groups=shared.freeze_groups(config,work,'supplement',np.sort(np.concatenate((fit,tune))),selection)
 assert not (work/'supplemental_checkpoint_lock.json').exists(),'Supplement already frozen'
 lock={'groups':groups,'selection':{n:selection['selection'][n]for n in config},
       'selection_lock_sha256':shared.sha(selection_path),'primary_checkpoint_lock_sha256':shared.sha(primary_path),
       'asset_sha256':{**primary['asset_sha256'],str(Path(__file__)):shared.sha(__file__),str(PROTOCOL):shared.sha(PROTOCOL)},
       'extension_protocol':protocol,'V2_opened':False}
 shared.write_json(work/'supplemental_checkpoint_lock.json',lock)
 print(json.dumps({'supplemental_frozen':list(groups),'alphas':lock['selection'],'V2_opened':False},indent=2))


def run(args,work):
 assert args.allow_v2,'V2 requires explicit root authorization flag'
 lock=json.loads((work/'supplemental_checkpoint_lock.json').read_text())
 assert shared.sha(work/'selection_lock.json')==lock['selection_lock_sha256']
 assert shared.sha(work/'final_checkpoint_lock.json')==lock['primary_checkpoint_lock_sha256']
 shared.verify_assets(lock['asset_sha256'])
 primary=json.loads((work/'final_checkpoint_lock.json').read_text())
 assert (work/'v2_results.json').exists(),'Complete immutable primary endpoint first'
 resultdir=work/'supplemental';resultdir.mkdir(exist_ok=True)
 assert not (resultdir/'two_endpoint_results.json').exists(),'Supplemental endpoint already evaluated'
 for members in lock['groups'].values():
  for m in members:assert shared.sha(m['frozen'])==m['sha256']
 data=shared.baseline('v2');preds=shared.group_predictions(lock['groups'],data,work,'v2',args.bs)
 selection=dict(lock['selection'])
 for n in primary['groups']:
  with np.load(work/f'v2_{n}_pair_predictions.npz') as z:
   assert str(z['layout_sha256'])==data['layout_sha256'];assert np.array_equal(z['seq'],data['seq']);assert np.array_equal(z['row_index'],data['row'])
   assert z['member_sha256'].tolist()==[m['sha256']for m in primary['groups'][n]]
   preds[n]=np.array(z['prediction'])
  selection[n]=primary['selection'][n]
 shared.compare(data,preds,selection,resultdir,'v2','full_ft')
 z=np.load(resultdir/'v2_moments.npz');nseq=len(z['seq']);rng=np.random.RandomState(82103)
 ep={'primary_pair':('combined_pair','head_only_pair'),'teacher_blend':('b2p_blend','full_ft_blend')};draws={n:[]for n in ep}
 for start in range(0,3000,100):
  ix=rng.randint(nseq,size=(min(100,3000-start),nseq))
  for n,(a,b) in ep.items():
   draws[n].extend((shared.correlations(z[a][ix].sum(1)).mean(-1)-shared.correlations(z[b][ix].sum(1)).mean(-1)).tolist())
 result={'endpoints':{},'scored_rows':len(data['seq']),'sequences':nseq,
   'extension':'Endpointteacher selected on V1 only before any new V2, alongside unchanged primary endpoint; all fullV1 checkpoints and alphas fixed before V2.',
   'multiplicity':'95% descriptive intervals plus97.5% per-endpoint intervals: nominal Bonferroni95% for the two newly specified endpoints only. Does not correct historical project search or include training variability.',
   'selection_lock_sha256':lock['selection_lock_sha256'],'supplemental_checkpoint_lock_sha256':shared.sha(work/'supplemental_checkpoint_lock.json')}
 for n,(a,b) in ep.items():
  av=float(shared.correlations(z[a].sum(0)).mean());bv=float(shared.correlations(z[b].sum(0)).mean())
  result['endpoints'][n]={'candidate':a,'control':b,'candidate_score':av,'control_score':bv,'delta':av-bv,'ci95':np.quantile(draws[n],[.025,.975]).tolist(),'ci97_5_bonferroni_two_endpoints':np.quantile(draws[n],[.0125,.9875]).tolist()}
 shared.write_json(resultdir/'two_endpoint_results.json',result);print(json.dumps(result,indent=2),flush=True)


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['freeze','v2'],required=True);ap.add_argument('--tag',required=True);ap.add_argument('--config',type=Path);ap.add_argument('--allow-v2',action='store_true');ap.add_argument('--bs',type=int,default=8);args=ap.parse_args();work=HERE/args.tag
 if args.phase=='freeze':assert args.config is not None;freeze(args,work)
 else:run(args,work)

if __name__=='__main__':main()
