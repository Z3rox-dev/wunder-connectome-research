"""Bounded replacement workers for the Nov 9 interleaving experiment.

Lane um runs seeds300/400 only after N9UM_s600 completes. Lane mask runs
seeds500/600 only after N9MASK_s600 completes. Upstream PID/start-tick bindings
are captured for review in il_upstream_bindings.json; upstream jobs are read only.
Only this runner's own children may be terminated on timeout or service stop.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

ROOT=Path('/workspace/cx')
HERE=ROOT/'handoff/nov09'
PIPE=ROOT/'handoff/nov09_pipeline'
LOGS=HERE/'logs';RESULTS=HERE/'results'
PY='/venv/main/bin/python'
BASE=['--addvalid','v1','--vrep','0','--cell','mingru-H192','--layers','2',
      '--hid','192','--bs','16','--chunk','1000','--epochs','8','--kd','0',
      '--unmix','1','--sside','48','--hier','128','--lr','0.001','--dist','1.0',
      '--fast','1','--graph','1','--maskw','data/train_pm.npy','--evals','4']
STOP=threading.Event()
LOCK=threading.Lock()
ACTIVE={}
MAX_STALL=1200
MAX_JOB=10800
MAX_WAIT=21600

def stamp():return datetime.now(timezone.utc).isoformat()

def atomic_json(path,value):
    path=Path(path);tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def event(*parts):
    line=stamp()+' '+' '.join(str(v) for v in parts)
    with LOCK:
        print(line,flush=True)
        with (LOGS/'interleave_runner.log').open('a') as f:f.write(line+'\n')

def read_json(path):
    for attempt in range(3):
        try:return json.loads(Path(path).read_text())
        except (json.JSONDecodeError,FileNotFoundError):
            if attempt==2:raise
            time.sleep(.1) # Upstream runners write status files non-atomically.

def proc_identity(pid):
    try:
        text=(Path('/proc')/str(pid)/'stat').read_text()
        fields=text.rsplit(')',1)[1].split()
        return dict(state=fields[0],start_ticks=int(fields[19]))
    except (FileNotFoundError,ProcessLookupError):return None

def training_identity(pid,name):
    ident=proc_identity(pid)
    if ident is None or ident['state']=='Z':return None
    try:args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:return None
    marker=b'--name'
    if marker not in args:return None
    index=args.index(marker)
    if index+1>=len(args) or args[index+1].decode(errors='replace')!=name:return None
    return ident

class TransitionError(RuntimeError):pass

def inspect_dependency(binding):
    directory=Path(binding['status_directory'])
    states=[]
    for seed in (300,400,500,600):
        name=binding['model_prefix']+'_s'+str(seed)
        path=directory/(name+'.status.json')
        if not path.exists():continue
        state=read_json(path)
        assert state.get('name')==name,(path,state.get('name'))
        if state.get('state')=='failed':raise RuntimeError('Upstream training failed: '+name)
        states.append(state)
    final=next((s for s in states if s['name']==binding['model_prefix']+'_s600'),None)
    if final is not None and final.get('state')=='complete':
        if len(states)!=4 or any(s.get('state')!='complete' or s.get('exit_code')!=0 for s in states):
            raise RuntimeError('Final upstream status conflicts with earlier job statuses')
        if training_identity(final['pid'],final['name']) is not None:
            raise TransitionError('Upstream final status is complete but its training process is still alive')
        for state in states:
            for suffix in ('.pt','_last.pt'):
                path=ROOT/'runs'/(state['name']+suffix)
                if not path.exists() or path.stat().st_size==0:raise RuntimeError('Missing completed upstream checkpoint '+str(path))
        return dict(ready=True,final=final)
    identity=proc_identity(binding['runner_pid'])
    if identity is None or identity['state']=='Z' or identity['start_ticks']!=binding['runner_start_ticks']:
        raise TransitionError('Upstream runner died or its PID was reused before completion')
    running=[s for s in states if s.get('state')=='running']
    now=time.time()
    for state in running:
        ident=training_identity(state['pid'],state['name'])
        if ident is None:raise TransitionError('Upstream training process ended before completed status: '+state['name'])
        begin=datetime.fromisoformat(state['start']).timestamp()
        if now-begin>MAX_JOB:raise RuntimeError('Upstream job exceeded 3 hours: '+state['name'])
        log=Path(state['log'])
        if not log.exists() or now-log.stat().st_mtime>MAX_STALL:
            raise RuntimeError('Upstream progress stalled for 20 minutes: '+state['name'])
    if not running and states:
        newest=max((directory/(s['name']+'.status.json')).stat().st_mtime for s in states)
        if now-newest>MAX_STALL:raise RuntimeError('Upstream queue has made no transition for 20 minutes')
    return dict(ready=False,running=[s['name'] for s in running])

def wait_dependency(lane,binding):
    started=time.monotonic();transitions=0;last_notice=0
    while not STOP.is_set():
        if time.monotonic()-started>MAX_WAIT:raise RuntimeError('Upstream wait exceeded 6 hours')
        try:
            status=inspect_dependency(binding);transitions=0
        except TransitionError as exc:
            transitions+=1
            if transitions>=3:raise RuntimeError(str(exc)) from exc
            status=dict(ready=False,transition=str(exc))
        if status['ready']:
            event('SLOT_READY',lane,status['final']['name'])
            return status['final']
        if time.monotonic()-last_notice>=60:
            event('WAIT',lane,json.dumps(status));last_notice=time.monotonic()
        STOP.wait(10)
    raise RuntimeError('Service stop requested while waiting')

def stop_owned(proc,start_ticks):
    if proc.poll() is not None:return
    identity=proc_identity(proc.pid)
    if identity is None or identity['start_ticks']!=start_ticks:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        identity=proc_identity(proc.pid)
        if identity and identity['start_ticks']==start_ticks:os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()

def train(lane,seed,donor):
    name='N9IL_s'+str(seed);log=LOGS/(name+'.log');path=RESULTS/(name+'.status.json')
    for suffix in ('.pt','_last.pt'):
        if (ROOT/'runs'/(name+suffix)).exists():raise RuntimeError('Refusing checkpoint overwrite '+name)
    if path.exists():raise RuntimeError('Refusing status overwrite '+str(path))
    env=os.environ.copy()
    for key in ('CX_PRECISION_MODE','CX_INTERLEAVE_SMOKE_BATCHES'):env.pop(key,None)
    env.update(CX_INTERLEAVE_K='8',CX_EVAL_AMP='1',CX_EVAL_BS='16',TORCH_NT='2',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',CX_FASTSCAN='1',CX_NOPIN='1')
    cmd=[PY,str(PIPE/'train_interleave.py'),'--name',name,'--seed',str(seed),'--amp','1']+BASE
    state=dict(name=name,seed=seed,lane=lane,mode='interleave8',start=stamp(),state='running',
        command=cmd,log=str(log),slot_released_by=donor['name'],exit_code=None)
    proc=None;ticks=None;started=time.monotonic()
    try:
        with log.open('w') as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            identity=proc_identity(proc.pid)
            if identity is None:raise RuntimeError('Training child exited before PID binding')
            ticks=identity['start_ticks'];state.update(pid=proc.pid,start_ticks=ticks)
            with LOCK:ACTIVE[name]=(proc,ticks)
            atomic_json(path,state);event('START',name,'pid',proc.pid)
            while proc.poll() is None:
                if STOP.wait(10):
                    state['failure']='Service stop requested';stop_owned(proc,ticks);break
                elapsed=time.monotonic()-started
                if elapsed>MAX_JOB or time.time()-log.stat().st_mtime>MAX_STALL:
                    state['failure']='Runtime exceeded 3 hours' if elapsed>MAX_JOB else 'Progress stalled for 20 minutes'
                    stop_owned(proc,ticks);break
            rc=proc.wait()
        text=log.read_text(errors='replace')
        audit=[]
        for line in text.splitlines():
            if line.startswith('INTERLEAVE_AUDIT '):audit.append(json.loads(line.split(' ',1)[1]))
        success=(rc==0 and any(line.startswith('DONE best v1 ') for line in text.splitlines())
            and len(audit)==1 and audit[0]['actual_steps']==audit[0]['expected_steps']
            and (ROOT/'runs'/(name+'.pt')).exists() and (ROOT/'runs'/(name+'_last.pt')).exists())
        state.update(state='complete' if success else 'failed',exit_code=rc,end=stamp(),
            seconds=time.monotonic()-started,interleave_audit=audit[0] if audit else None)
        atomic_json(path,state);event('DONE' if success else 'FAIL',name,'seconds',round(state['seconds']))
        if not success:raise RuntimeError(name+' failed; see '+str(log))
        return name
    except BaseException as exc:
        if proc is not None and ticks is not None:stop_owned(proc,ticks)
        if state.get('state')!='complete':
            state.update(state='failed',failure=state.get('failure',repr(exc)),end=stamp(),seconds=time.monotonic()-started,
                exit_code=(proc.returncode if proc is not None else None))
            atomic_json(path,state)
        raise
    finally:
        with LOCK:ACTIVE.pop(name,None)

def lane_run_locked(lane,binding):
    lane_path=RESULTS/('IL_lane_'+lane+'.status.json')
    state=dict(lane=lane,state='waiting',start=stamp(),upstream=binding)
    atomic_json(lane_path,state)
    try:
        donor=wait_dependency(lane,binding)
        state.update(state='running',dependency_complete=stamp());atomic_json(lane_path,state)
        names=[train(lane,seed,donor) for seed in binding['seeds']]
        state.update(state='complete',models=names,end=stamp());atomic_json(lane_path,state)
        return names
    except BaseException as exc:
        state.update(state='failed',failure=repr(exc),end=stamp());atomic_json(lane_path,state)
        raise

def lane_run(lane,binding):
    with (RESULTS/('IL_lane_'+lane+'.lock')).open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError('Another launcher already owns lane '+lane) from exc
        return lane_run_locked(lane,binding)

def request_stop(signum,frame):
    STOP.set()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bindings',type=Path,default=PIPE/'il_upstream_bindings.json')
    ap.add_argument('--lane',choices=['both','um','mask'],default='both')
    ap.add_argument('--check',action='store_true',help='Inspect dependencies once; never start or wait on training.')
    args=ap.parse_args()
    bindings=read_json(args.bindings)
    chosen=['um','mask'] if args.lane=='both' else [args.lane]
    assert bindings['um']['seeds']==[300,400] and bindings['mask']['seeds']==[500,600]
    if args.check:
        print(json.dumps({lane:inspect_dependency(bindings[lane]) for lane in chosen},indent=2));return
    LOGS.mkdir(parents=True,exist_ok=True);RESULTS.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    completed={};failures={}
    with ThreadPoolExecutor(max_workers=len(chosen)) as pool:
        tasks={pool.submit(lane_run,lane,bindings[lane]):lane for lane in chosen}
        for task in as_completed(tasks):
            lane=tasks[task]
            try:completed[lane]=task.result()
            except BaseException as exc:
                failures[lane]=repr(exc)
                atomic_json(RESULTS/'IL_FAIL.json',dict(time=stamp(),failures=failures,completed=completed))
                event('LANE_FAILED',lane,repr(exc))
    if failures:
        atomic_json(RESULTS/'IL_FAIL.json',dict(time=stamp(),failures=failures,completed=completed))
        raise RuntimeError('Interleaving lanes failed: '+repr(failures))
    atomic_json(RESULTS/'IL_DONE.json',dict(time=stamp(),completed=completed))
    event('ALL_INTERLEAVING_COMPLETE')

if __name__=='__main__':main()
