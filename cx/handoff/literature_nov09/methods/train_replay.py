"""Opt-in trainer: CX_REPLAY_GRAD=1 or 0, both with256-row prefix replay.

No live core files are edited. Checkpoints use standard Net config/state dict.
The first new1000 rows have no prefix; all20 updates per20000-row batch remain.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(HERE),str(ROOT/'handoff/nov09_pipeline')];os.chdir(ROOT)
from replay_step import build_replay_step,private_pool_source
from precision import install_precision
install_precision('control',True)

path=ROOT/'train.py';source=private_pool_source(path.read_text())
gradient=os.environ.get('CX_REPLAY_GRAD','1')
assert gradient in ('0','1');gradient=bool(int(gradient))
screen=os.environ.get('CX_REPLAY_SCREEN','0')=='1'
smoke=int(os.environ.get('CX_REPLAY_SMOKE_BATCHES','0'))
if smoke:
    assert 1<=smoke<=16
    anchor='GM = {}';assert source.count(anchor)==1
    source=source.replace(anchor,'nb = '+str(smoke)+'; total = nb * nch\n'+anchor)
    anchor='def evaluate(mdl=None):';assert source.count(anchor)==1
    source=source.replace(anchor,anchor+'\n    return dict(v1=0.0, v2=0.0, smoke_stub=True)')
parse='a = ap.parse_args()';assert source.count(parse)==1
source=source.replace(parse,parse+"\nassert a.graph == 1 and a.amp == 1 and a.opt == 'adamw' and a.kd == 0 and a.chunk == 1000 and a.cell == 'mingru-H192' and not (a.swa or a.swalr or a.tick or a.period or a.dro), 'Replay audit requires LE8T label-only BF16 graph recipe.'")
if screen:
    source=source.replace(parse,parse+"\nassert a.epochs == 1 and a.evals == 1 and a.lr == 0.0001 and a.init and a.vrep == 0 and a.addvalid == 'v1', 'Locked one-epoch adaptation screen.'")
    old="    for k in ('v1', 'v2'):";assert source.count(old)==1
    source=source.replace(old,"    for k in ('v1',):")
    old='P = predict(mdl, VX, idx, ridx=';assert source.count(old)==1
    source=source.replace(old,'P = predict(mdl, VX, idx, bs=4, chunk=1000, ridx=')
    old="        out[k] = score(y, P, m)[0];";assert source.count(old)==1
    source=source.replace(old,"        _replay_screen_cache(a.name, P, m, idx)\n"+old)
old='    GS = GraphStep()';assert source.count(old)==1
source=source.replace(old,'    GS = build_replay_step(GraphStep, globals(), rows=256, gradient='+repr(gradient)+')')
finish="print('DONE best v1', best)";assert source.count(finish)==1
source=source.replace(finish,"assert GS.actual_steps == nb * nch, (GS.actual_steps, nb * nch)\nprint('REPLAY_AUDIT', json.dumps(dict(gradient=GS.replay_grad, actual_steps=GS.actual_steps, expected_steps=nb*nch, batches=GS.batches, new_rows=GS.new_rows, replayed_rows=GS.replayed_rows)), flush=True)\n"+finish)
name=sys.argv[sys.argv.index('--name')+1]
if smoke:assert name.startswith('SMOKE_'), 'Smoke must not overwrite research checkpoints.'
metadata=dict(mode='control',train_amp=1,eval_amp=True,unmix_fp32=False,
    eval_bs=int(os.environ.get('CX_EVAL_BS','64')),
    replay_rows=256,replay_gradient=gradient,new_rows_per_update=1000,
    new_forward_partition=[744,256],smoke_batches=smoke,adaptation_screen=screen,
    cuda_graph_pools='private_per_first_continuing',
    clear_last_o_before_backward=True,
    source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    common_sha256=hashlib.sha256((ROOT/'common.py').read_bytes()).hexdigest(),
    transformed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    replay_method_sha256=hashlib.sha256((HERE/'replay_step.py').read_bytes()).hexdigest())
if os.environ.get('CX_REPLAY_VALIDATE_ONLY','0')=='1':
    compile(source,str(path)+':prefix-replay-validation','exec')
    assert not screen or "for k in ('v1',):" in source
    assert not screen or 'bs=4, chunk=1000' in source
    print('REPLAY_COMPILE_ONLY '+json.dumps(metadata),flush=True)
    raise SystemExit(0)
(ROOT/'runs'/f'{name}.precision.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('REPLAY_CONFIGURATION '+json.dumps(metadata),flush=True)
def screen_cache(name,pred,mask,ids):
    import numpy as np
    folder=HERE/'results';folder.mkdir(exist_ok=True)
    destination=folder/(name+'.v1.scored.npy')
    assert not destination.exists(),'Refusing overwrite of screen prediction '+str(destination)
    scored=pred[:,99:][np.asarray(mask[:,99:],dtype=bool)].astype(np.float32)
    with Path(str(destination)+'.partial').open('wb') as f:np.save(f,scored)
    Path(str(destination)+'.partial').replace(destination)
    provenance=dict(name=name,split='V1',sequence_ids=ids.tolist(),scored_shape=list(scored.shape),
        amp=True,bs=4,chunk=1000,precision='BF16 autocast; FP32 stored',warmup=99,
        fastscan=True,tf32=False,input_dtype='float16',
        source_sha256=metadata['source_sha256'],common_sha256=metadata['common_sha256'],
        replay_gradient=gradient,checkpoint='final fixed epoch; written immediately after evaluation')
    provenance['cuda_graph_pools']=metadata['cuda_graph_pools']
    Path(str(destination)+'.provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

namespace=dict(__name__='__main__',__file__=str(path),build_replay_step=build_replay_step,
    _replay_screen_cache=screen_cache)
if screen:
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
exec(compile(source,str(path)+':prefix-replay','exec'),namespace)
if screen and not smoke:
    destination=HERE/'results'/(name+'.v1.scored.npy.provenance.json')
    provenance=json.loads(destination.read_text())
    provenance['checkpoint_sha256']=hashlib.sha256((ROOT/'runs'/(name+'_last.pt')).read_bytes()).hexdigest()
    destination.write_text(json.dumps(provenance,indent=2)+'\n')
