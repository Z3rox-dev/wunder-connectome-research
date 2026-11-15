"""Opt-in interleaved TBPTT launcher. No production files are modified.

CX_INTERLEAVE_K defaults to 8. The first full batch uses the original GraphStep
to capture graphs. Then K independent cohorts are advanced one chunk each.
Pending cohorts flush before every validation/checkpoint and at the end. Total
optimizer steps, sequence pool, chunks, LR schedule and reset semantics match
the original trainer. K=1 is the exact implementation control.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(HERE)];os.chdir(ROOT)
from interleave_step import build_interleaved_step
from precision import install_precision
install_precision('control',True)
path=ROOT/'train.py';source=path.read_text()
k=int(os.environ.get('CX_INTERLEAVE_K','8'))
assert 1<=k<=16
smoke_batches=int(os.environ.get('CX_INTERLEAVE_SMOKE_BATCHES','0'))
if smoke_batches:
    assert 1<=smoke_batches<=16
    anchor='GM = {}'
    assert source.count(anchor)==1
    source=source.replace(anchor,'nb = '+str(smoke_batches)+'; total = nb * nch\n'+anchor)
    anchor='def evaluate(mdl=None):'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+"\n    return dict(v1=0.0, v2=0.0, smoke_stub=True) # no full validation in the explicit smoke mode")
parse='a = ap.parse_args()'
assert source.count(parse)==1
source=source.replace(parse,parse+"\nassert a.graph == 1 and a.amp == 1 and a.opt == 'adamw' and not (a.swa or a.swalr or a.tick or a.period or a.dro), 'Interleaving audit requires bf16 graph AdamW, price-grid head, and no SWA/period/DRO.'")
old='    GS = GraphStep()'
assert source.count(old)==1
source=source.replace(old,'    GS = build_interleaved_step(GraphStep, globals(), cohorts='+str(k)+')')
finish="print('DONE best v1', best)"
assert source.count(finish)==1
source=source.replace(finish,"assert not GS.pending and GS.actual_steps == nb * nch, (len(GS.pending), GS.actual_steps, nb * nch)\nprint('INTERLEAVE_AUDIT', json.dumps(dict(cohorts_seen=GS.cohorts_seen, actual_steps=GS.actual_steps, expected_steps=nb*nch, flush_sizes=GS.flush_sizes)), flush=True)\n"+finish)
name=sys.argv[sys.argv.index('--name')+1]
metadata=dict(mode='control',train_amp=1,eval_amp=True,unmix_fp32=False,
    interleave_cohorts=k,first_batch_original=True,smoke_batches=smoke_batches,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(ROOT/'runs'/f'{name}.precision.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('INTERLEAVE_CONFIGURATION '+json.dumps(metadata),flush=True)
namespace=dict(__name__='__main__',__file__=str(path),build_interleaved_step=build_interleaved_step)
exec(compile(source,str(path)+':interleaved','exec'),namespace)
