"""Wait for all three predeclared confirmation runs, then execute V1 only."""
import json,time,subprocess,sys
from pathlib import Path
from evaluate_delta_blends import DELTA,KINDS,completed_pair,matching_training_process
start=time.monotonic();last=-100
while True:
 ready=True;status={}
 for kind in KINDS:
  path=DELTA/f'{kind}_n4096_s71103/history.json'
  try:hist=json.loads(path.read_text())
  except (FileNotFoundError,json.JSONDecodeError):hist=[]
  running=matching_training_process(kind,4096,71103);status[kind]={'epochs':len(hist),'running':bool(running)}
  ready &= len(hist)==4 and not running
 if ready:
  completed_pair(DELTA,4096,71103,4)
  print('All three runs complete; freezing checkpoints and starting FULL V1 only.',flush=True)
  raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).with_name('evaluate_delta_blends.py')),'--phase','v1','--nseq','4096','--seed','71103','--epochs','4']))
 if time.monotonic()-start-last>=60:
  print('Waiting',json.dumps(status),flush=True);last=time.monotonic()-start
 if time.monotonic()-start>3600:raise RuntimeError('Readiness timed out; no V2 evaluated')
 time.sleep(10)
