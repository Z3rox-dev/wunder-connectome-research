"""Fixed DAE comparison. Default/--prepare is CPU only.

--predict is an explicit GPU action and must wait for the parent's go-ahead.
--report uses only completed, guarded scored arrays. No tuning or partial-arm
reporting. Historical baselines are always read-only from Nov 9 results.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[key]='1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path('/workspace/cx')
OUT=Path(__file__).resolve().parent
DAE=OUT.parent
OLD=ROOT/'handoff/nov09/results'
PIPE=ROOT/'handoff/nov09_pipeline'
sys.path.insert(0,str(PIPE))
sys.path.insert(0,str(DAE))
from source_lock_guard import verify_lock, LOCK_PATH
import evaluate_precision as ep
from cache_guard import expected_provenance, validate_cache, fingerprint

SEEDS=(300,400,500,600)
LEGACY_SEEDS=(300,400,500,600,700,800,900,1000)
VARIANTS=('own','export')
NAMES=tuple(f'LITDAE{a}_s{s}' for a in (0,1) for s in SEEDS)
BS=4
CHUNK=1000
BOOTSTRAP=5000
BOOTSTRAP_SEED=9110901
MANIFEST=OUT/'preregistered_manifest.json'
LOCK=OUT/'completed_checkpoints.json'
CODE_FILES=[ROOT/'common.py',PIPE/'evaluate_precision.py',PIPE/'cache_guard.py',PIPE/'precision.py',Path(__file__),DAE/'source_lock.json',DAE/'source_lock_guard.py']

DESIGN={
    'mechanism':'Same input noise .03527936123679956, recurrent-state decoder and recipe; reconstruction coefficient 1 vs 0. Decoder is training-only.',
    'arms':{'alpha0':[f'LITDAE0_s{s}' for s in SEEDS],
            'alpha1':[f'LITDAE1_s{s}' for s in SEEDS]},
    'selection':'All four fixed seeds in each arm; .pt chosen by existing V1 protocol; no V2 selection or blend.',
    'primary':'Equal-weight alpha1 ensemble minus equal-weight alpha0 ensemble on V2; both precision readouts reported without selecting the better one.',
    'inference':{'bs':BS,'chunk':CHUNK,'own':'BF16 autocast, control frontend','export':'FP32 with TF32 disabled, control frontend','input':'existing float16 Valid cache','scored_storage':'float32'},
    'baseline4':'LE8T_s300/400/500/600 canonical own/export caches at bs4/chunk1000, reused read-only with historical code hashes.',
    'baseline8':'Eight LE8T historical BF16 scored caches, float16 storage, historical batch/chunk: supplementary heterogeneous reference.',
    'comparisons':['alpha1_vs_alpha0','alpha1_vs_homogeneous_LE8T4','alpha0_vs_homogeneous_LE8T4','alpha1_vs_legacy_LE8T8','alpha0_vs_legacy_LE8T8'],
    'bootstrap':{'replicates':BOOTSTRAP,'seed':BOOTSTRAP_SEED,'unit':'whole sequence, paired counts','confidence':0.95,'multiplicity':'Unadjusted diagnostic intervals; no winner chosen between precisions or slices.'},
    'bootstrap_slices':['all_valid','V2','V2_clean737','r0','r1','r2','r3','V2_r0','V2_r1','V2_r2','V2_r3'],
    'metric':'Average raw predictions before clipping, then target/prediction clip ±2 and global Pearson weighted by abs(clipped target), mean of two targets. Never average member or sequence scores.',
    'clean737':'Descriptive historical slice excluding the 200 V2 mask-probe sequences; not a fresh final test.',
    'stop_on_missing':'No final report unless all eight training statuses are complete and all sixteen new scored arrays pass provenance validation.',
}

def stamp(): return datetime.now(timezone.utc).isoformat()
def atomic_json(path,value):
    tmp=Path(str(path)+'.partial');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)
def codes(): return {str(p):fingerprint(p) for p in CODE_FILES}
def snapshot(path):
    path=Path(path)
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':fingerprint(path)}
def assert_snapshot(record):
    assert snapshot(record['path'])==record, f'Frozen artifact changed: {record["path"]}'

def load_layout():
    yf=OUT/'valid_scored_y.npy';lf=OUT/'valid_scored_layout.npz'
    if not yf.exists() and not lf.exists():
        ep.layout_cache(OUT,ROOT/'handoff/nov09_eval/selection_features.npz')
    assert yf.exists() and lf.exists(), 'Incomplete layout creation; preserve artifacts and inspect.'
    with np.load(lf) as z: layout={k:np.asarray(z[k]) for k in z.files}
    v1,v2=ep.splits()
    assert np.array_equal(np.flatnonzero(layout['v1']),v1)
    assert np.array_equal(np.flatnonzero(layout['v2']),v2)
    with np.load(ROOT/'handoff/nov09_eval/selection_features.npz') as z: excluded=np.asarray(z['te'])
    clean=layout['v2'].copy();clean[excluded]=False
    assert len(excluded)==200 and clean.sum()==737
    assert np.array_equal(layout['v2_clean'],clean)
    with np.load(OLD/'valid_scored_layout.npz') as z:
        for key in ('offsets','regime','cluster','v1','v2'):
            assert np.array_equal(layout[key],z[key]), f'Historical layout differs: {key}'
    y=np.load(yf,mmap_mode='r')
    assert y.shape==(int(layout['offsets'][-1]),2) and y.dtype==np.float32
    assert fingerprint(yf)==fingerprint(OLD/'valid_scored_y.npy'), 'Targets or scored ordering differ from canonical controls.'
    return y,layout

def old_expected(name,variant,offsets):
    expected=expected_provenance(ROOT,name,variant,BS,CHUNK,offsets)
    # Old arrays are frozen numerical artifacts; their original code hashes
    # remain recorded, never replaced with the current inference code hashes.
    expected.pop('common_sha256');expected.pop('precision_patch_sha256')
    return expected

def historical_snapshot(layout):
    result={'canonical4':{},'legacy8':{}}
    for variant in VARIANTS:
        for seed in SEEDS:
            name=f'LE8T_s{seed}';key=f'{name}.{variant}'
            path=OLD/f'{key}.scored.npy'
            arr=validate_cache(path,old_expected(name,variant,layout['offsets']))
            assert not arr.flags.writeable
            sidecar=Path(str(path)+'.provenance.json')
            result['canonical4'][key]={'array':snapshot(path),'sidecar':snapshot(sidecar),'historical_provenance':json.loads(sidecar.read_text())}
    for seed in LEGACY_SEEDS:
        name=f'LE8T_s{seed}';path=OLD/f'{name}.legacy.scored.npy'
        arr=np.load(path,mmap_mode='r')
        assert arr.shape==(int(layout['offsets'][-1]),2) and arr.dtype==np.float16
        result['legacy8'][name]=snapshot(path)
    return result

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    y,layout=load_layout()
    current={'design':DESIGN,'source_hashes':codes(),'historical_controls':historical_snapshot(layout),
             'target':snapshot(OUT/'valid_scored_y.npy'),'layout':snapshot(OUT/'valid_scored_layout.npz'),
             'split':{'V1':int(layout['v1'].sum()),'V2':int(layout['v2'].sum()),'V2_clean737':int(layout['v2_clean'].sum()),'scored_rows':len(y)}}
    if MANIFEST.exists():
        saved=json.loads(MANIFEST.read_text())
        assert {k:saved[k] for k in current}==current, 'Preregistered design, source or control cache changed; do not silently overwrite.'
    else:
        atomic_json(MANIFEST,{'created_utc':stamp(),**current})
    print(json.dumps({'event':'prepared_cpu_only','out':str(OUT),'models':list(NAMES),'gpu_started':False}),flush=True)
    return current,y,layout

def completed_checkpoints():
    records={}
    for name in NAMES:
        status_file=DAE/'results'/f'{name}.status.json'
        assert status_file.exists(), f'Training status missing: {name}'
        status=json.loads(status_file.read_text())
        assert status['state']=='complete' and status.get('exit_code')==0, f'Training not complete: {name}'
        assert status['source_lock_sha256']==fingerprint(LOCK_PATH)
        research=json.loads((ROOT/'runs'/f'{name}.research.json').read_text())
        assert research['source_lock_sha256']==fingerprint(LOCK_PATH)
        assert research['alpha']==int(name[len('LITDAE')])
        meta_path=ROOT/'runs'/f'{name}.precision.json'
        meta=json.loads(meta_path.read_text())
        assert meta['mode']=='control' and meta['eval_amp'] is True
        records[name]={'checkpoint':snapshot(ROOT/'runs'/f'{name}.pt'),
                       'precision':snapshot(meta_path),'research':snapshot(ROOT/'runs'/f'{name}.research.json'),
                       'status':snapshot(status_file),
                       'auxiliary_training_only':snapshot(DAE/'checkpoints'/f'{name}_aux_last.pt')}
    if LOCK.exists(): assert json.loads(LOCK.read_text())['models']==records, 'Completed checkpoints changed.'
    else: atomic_json(LOCK,{'locked_utc':stamp(),'models':records})
    return records

def all_metrics(mm,layout):
    result=ep.metrics(mm,layout)
    for r in range(4):
        mask=layout['v2']&(layout['regime']==r)
        result[f'V2_r{r}']=float(ep.score_moments(mm[mask].sum(0)))
    return result

def slices(layout):
    return {'all_valid':None,'V2':layout['v2'],'V2_clean737':layout['v2_clean'],
            **{f'r{r}':layout['regime']==r for r in range(4)},
            **{f'V2_r{r}':layout['v2']&(layout['regime']==r) for r in range(4)}}

def controls(y,layout):
    offsets=layout['offsets'];mm={}
    arrays=[np.load(OLD/f'LE8T_s{s}.legacy.scored.npy',mmap_mode='r') for s in LEGACY_SEEDS]
    mm['legacy8']=ep.moments(y,ep.mean_pred(arrays),offsets)
    for variant in VARIANTS:
        arrays=[validate_cache(OLD/f'LE8T_s{s}.{variant}.scored.npy',old_expected(f'LE8T_s{s}',variant,offsets)) for s in SEEDS]
        mm[f'homogeneous4.{variant}']=ep.moments(y,ep.mean_pred(arrays),offsets)
    # Exact regression against existing results establishes unchanged metric,
    # order, member averaging, clipping and float64 accumulation.
    prior=json.loads((OLD/'baseline_precision_final.json').read_text())
    checks={}
    for key,reference in [('legacy8',prior['baseline']['ensemble8'])]+[(f'homogeneous4.{v}',prior['ensembles'][f'LE8T.{v}']['metrics']) for v in VARIANTS]:
        met=all_metrics(mm[key],layout)
        error=max(abs(met[k]-value) for k,value in reference.items())
        assert error<1e-12, (key,error)
        checks[key]={'metrics':met,'max_difference_from_historical_report':error}
    atomic_json(OUT/'baseline_readonly_check.json',checks)
    return mm,checks

def comparisons(a,b,layout):
    ma=all_metrics(a,layout);mb=all_metrics(b,layout)
    return {'delta_by_slice':{k:ma[k]-mb[k] for k in ma},
            'paired_sequence_bootstrap':{k:ep.bootstrap_delta(a,b,reps=BOOTSTRAP,seed=BOOTSTRAP_SEED,subset=mask) for k,mask in slices(layout).items()}}

def predict_new(layout):
    locked=completed_checkpoints()
    mask=np.load(ROOT/'data/valid_m.npy',mmap_mode='r')
    for name in NAMES:
        for variant in VARIANTS:
            assert codes()==json.loads(MANIFEST.read_text())['source_hashes'], 'Inference code changed after preparation.'
            assert_snapshot(locked[name]['checkpoint'])
            # New OUT after the AMP core fix; historical arrays are never
            # passed to the mutating branch of checkpoint_prediction.
            ep.checkpoint_prediction(OUT,mask,layout['offsets'],name,variant,True,BS,CHUNK)
            assert_snapshot(locked[name]['checkpoint'])
    print(json.dumps({'event':'all_sixteen_new_predictions_complete'}),flush=True)

def final_report(manifest,y,layout,control_moments,control_checks):
    locked=completed_checkpoints()
    missing=[str(OUT/f'{n}.{v}.scored.npy') for n in NAMES for v in VARIANTS if not (OUT/f'{n}.{v}.scored.npy').exists()]
    if missing: raise FileNotFoundError('No partial-arm report: '+', '.join(missing))
    report={'created_utc':stamp(),'design':DESIGN,'manifest_sha256':fingerprint(MANIFEST),
            'checkpoint_lock_sha256':fingerprint(LOCK),'baselines':control_checks,
            'historical_controls':manifest['historical_controls'],'predictions':{},'individual_models':{},
            'ensembles':{},'comparisons':{},'paired_seed_deltas':{},
            'limitations':['Historically reused V2; bootstrap is conditional on fitted models and fixed choices.',
                          'Whole-sequence resampling does not measure training-seed uncertainty or correct all historical multiple testing.',
                          'Legacy8 is BF16 with historical shape and float16 cache storage; export comparisons to it are mixed precision.',
                          'V2_clean737 is descriptive, not a newly untouched holdout.',
                          'No seed, precision, blend or slice is selected using these results.']}
    for variant in VARIANTS:
        group={};individual={}
        for alpha in (0,1):
            arr=[]
            for seed in SEEDS:
                name=f'LITDAE{alpha}_s{seed}';key=f'{name}.{variant}';path=OUT/f'{key}.scored.npy'
                p=validate_cache(path,expected_provenance(ROOT,name,variant,BS,CHUNK,layout['offsets']))
                assert np.isfinite(p).all()
                arr.append(p)
                report['predictions'][key]={'array':snapshot(path),'provenance':json.loads(Path(str(path)+'.provenance.json').read_text())}
                individual[(alpha,seed)]=ep.moments(y,p,layout['offsets'])
                report['individual_models'][key]=all_metrics(individual[(alpha,seed)],layout)
            group[alpha]=ep.moments(y,ep.mean_pred(arr),layout['offsets'])
            np.save(OUT/f'alpha{alpha}.{variant}.sequence_moments.npy',group[alpha])
            report['ensembles'][f'alpha{alpha}.{variant}']={'members':[f'LITDAE{alpha}_s{s}' for s in SEEDS],'metrics':all_metrics(group[alpha],layout)}
        report['paired_seed_deltas'][variant]={str(s):{k:report['individual_models'][f'LITDAE1_s{s}.{variant}'][k]-report['individual_models'][f'LITDAE0_s{s}.{variant}'][k] for k in ('all_valid','V2','V2_clean737','V2_r0','V2_r1','V2_r2','V2_r3')} for s in SEEDS}
        pairs={'alpha1_vs_alpha0':(group[1],group[0]),
               'alpha1_vs_homogeneous_LE8T4':(group[1],control_moments[f'homogeneous4.{variant}']),
               'alpha0_vs_homogeneous_LE8T4':(group[0],control_moments[f'homogeneous4.{variant}']),
               'alpha1_vs_legacy_LE8T8':(group[1],control_moments['legacy8']),
               'alpha0_vs_legacy_LE8T8':(group[0],control_moments['legacy8'])}
        report['comparisons'][variant]={}
        for tag,(candidate,baseline) in pairs.items():
            report['comparisons'][variant][tag]=comparisons(candidate,baseline,layout)
            print(json.dumps({'event':'comparison','variant':variant,'comparison':tag,'V2':report['comparisons'][variant][tag]['paired_sequence_bootstrap']['V2']}),flush=True)
    atomic_json(OUT/'dae_final.json',report)
    lines=['DAE — CONFRONTO FISSATO PRIMA DELLE PREDIZIONI',
           'Media delle previsioni dei quattro semi, poi metrica globale. Nessuna selezione di semi o blend.',
           'IC95%: bootstrap appaiato per sequenza, 5000 repliche; non corretto per ricerca multipla.']
    for variant in VARIANTS:
        lines.append('\n'+variant.upper()+(' — BF16' if variant=='own' else ' — FP32, TF32 disabilitato'))
        for alpha in (0,1):
            m=report['ensembles'][f'alpha{alpha}.{variant}']['metrics']
            lines.append(f'alpha{alpha}: ALL {m["all_valid"]:.9f}, V2 {m["V2"]:.9f}, clean737 {m["V2_clean737"]:.9f}')
        for tag,c in report['comparisons'][variant].items():
            b=c['paired_sequence_bootstrap']['V2'];lo,hi=b['ci95']
            lines.append(f'{tag}, V2: delta {b["delta"]:+.9f}, IC95% [{lo:+.9f}; {hi:+.9f}]')
        lines.append('Delta per seme alpha1-alpha0 V2: '+', '.join(f'{s}: {report["paired_seed_deltas"][variant][str(s)]["V2"]:+.7f}' for s in SEEDS))
    lines+=['\nLIMITI']+report['limitations']
    lines+=['\nReport dettagliato: dae_final.json; include regimi, bootstrap per slice e provenienza completa.']
    (OUT/'dae_final.txt').write_text('\n'.join(lines)+'\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--predict',action='store_true',help='GPU; execute only after explicit parent go-ahead.')
    parser.add_argument('--report',action='store_true',help='CPU only; requires all sixteen guarded scored arrays.')
    args=parser.parse_args()
    verify_lock()
    manifest,y,layout=prepare()
    cm,cc=controls(y,layout)
    if args.predict: predict_new(layout)
    if args.report: final_report(manifest,y,layout,cm,cc)
    if not args.predict and not args.report:
        print(json.dumps({'event':'awaiting_parent_gpu_go_ahead','baseline_check':'PASS','gpu_started':False}),flush=True)

if __name__=='__main__':main()
