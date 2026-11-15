"""Bounded, opt-in prefix-replay queue. Prepared for root review; no auto-launch.

Default one worker fits beside the two R-Drop workers. Root may select two only
when another slot is free. Signals/timeouts affect only this runner's children.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

ROOT=Path('/workspace/cx');HERE=Path(__file__).resolve().parent
PY='/venv/main/bin/python';STOP=threading.Event();ACTIVE={};LOCK=threading.Lock()
BASE=['--addvalid','v1','--vrep','0','--cell','mingru-H192','--layers','2',
      '--hid','192','--bs','16','--chunk','1000','--epochs','1','--kd','0',
      '--unmix','1','--sside','48','--hier','128','--lr','0.0001','--dist','1.0',
      '--fast','1','--graph','1','--maskw','data/train_pm.npy','--evals','1','--amp','1']
FILES=[ROOT/'common.py',ROOT/'train.py',HERE/'replay_step.py',HERE/'train_replay.py',
       ROOT/'handoff/nov09_pipeline/precision.py',HERE/'run_replay.py',
       HERE/'SCREEN_PROTOCOL.txt',HERE/'evaluate_replay_screen.py']

def stamp():return datetime.now(timezone.utc).isoformat()
def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}
def atomic(path,value):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def stop_child(proc):
    if proc.poll() is not None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait(timeout=20)
def on_signal(signum,frame):STOP.set()

def run(gradient,seed,expected,resume):
    if STOP.is_set():raise RuntimeError('Runner stopped or another lane failed.')
    assert hashes()==expected,'Source changed after reviewed launch manifest.'
    name=f'LITRP{gradient}_s{seed}'
    statusfile=HERE/'results'/f'{name}.status.json';logfile=HERE/'logs'/f'{name}.log'
    paths=[ROOT/'runs'/f'{name}{suffix}' for suffix in ('.pt','_last.pt','.json','.precision.json')]
    if statusfile.exists():
        prior=json.loads(statusfile.read_text())
        if resume and prior.get('state')=='complete' and prior.get('exit_code')==0:
            assert prior['source_hashes']==expected
            assert paths[0].is_file() and paths[1].is_file()
            print(stamp(),'SKIP_COMPLETED',name,flush=True);return name
        raise RuntimeError('Existing job status requires review: '+str(statusfile))
    assert not logfile.exists() and not any(p.exists() for p in paths),'Refusing overwrite: '+name
    env=os.environ.copy()
    env.update(CX_REPLAY_GRAD=str(gradient),CX_REPLAY_SCREEN='1',CX_REPLAY_SMOKE_BATCHES='0',CX_EVAL_BS='4',
        TORCH_NT='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        CX_FASTSCAN='1',CX_NOPIN='1')
    parent=ROOT/'runs'/f'LE8T_s{seed}.pt';assert parent.is_file()
    parent_hash=hashlib.sha256(parent.read_bytes()).hexdigest()
    cmd=[PY,str(HERE/'train_replay.py'),'--name',name,'--seed',str(seed),'--init',str(parent)]+BASE
    started=time.monotonic();proc=None
    state=dict(name=name,gradient=gradient,seed=seed,start=stamp(),state='starting',
        command=cmd,source_hashes=expected,log=str(logfile),exit_code=None,
        parent_checkpoint=str(parent),parent_sha256=parent_hash,protocol='SCREEN_PROTOCOL.txt')
    atomic(statusfile,state)
    try:
        with logfile.open('x') as out:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,
                stderr=subprocess.STDOUT,start_new_session=True)
            with LOCK:ACTIVE[name]=proc
            state.update(state='running',pid=proc.pid);atomic(statusfile,state)
            print(stamp(),'START',name,'pid',proc.pid,flush=True)
            while proc.poll() is None:
                if STOP.wait(5):
                    state['failure']='runner interrupted or peer failed';stop_child(proc);break
                elapsed=time.monotonic()-started
                if elapsed>14400 or time.time()-logfile.stat().st_mtime>1200:
                    state['failure']='4-hour job limit' if elapsed>14400 else '20-minute log stall'
                    stop_child(proc);break
            rc=proc.wait()
        text=logfile.read_text(errors='replace')
        audits=[json.loads(line.split('REPLAY_AUDIT ',1)[1]) for line in text.splitlines()
            if line.startswith('REPLAY_AUDIT ')]
        success=(rc==0 and 'DONE best v1' in text and paths[0].exists() and paths[1].exists()
                 and len(audits)==1 and audits[0]['actual_steps']==audits[0]['expected_steps']
                 and audits[0]['gradient']==bool(gradient)
                 and (HERE/'results'/(name+'.v1.scored.npy.provenance.json')).is_file())
        assert hashlib.sha256(parent.read_bytes()).hexdigest()==parent_hash,'Parent checkpoint changed.'
        assert hashes()==expected,'Source drift during job; result invalid.'
        state.update(state='complete' if success else 'failed',exit_code=rc,
            end=stamp(),seconds=time.monotonic()-started,audit=audits)
        atomic(statusfile,state)
        print(stamp(),state['state'],name,round(state['seconds']),flush=True)
        if not success:raise RuntimeError('Training failed: '+name)
        return name
    except BaseException as exc:
        STOP.set()
        if proc is not None:stop_child(proc)
        state.update(state='failed',failure=repr(exc),end=stamp(),
            exit_code=(proc.returncode if proc is not None else None),seconds=time.monotonic()-started)
        atomic(statusfile,state);raise
    finally:
        with LOCK:ACTIVE.pop(name,None)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,choices=[1,2],default=1)
    ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    for p in ('logs','results'):(HERE/p).mkdir(exist_ok=True)
    with (HERE/'results/runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        qa=json.loads((HERE/'replay_check_private.json').read_text())
        assert qa['status']=='passed' and qa['cuda_graph_pools']=='private_per_first_continuing'
        assert qa['clear_last_o_before_backward'] is True
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in qa['source_hashes'].items()),'Private-pool QA source mismatch.'
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,on_signal)
        expected=hashes();manifest=HERE/'results/launch_manifest.json'
        if manifest.exists():
            prior=json.loads(manifest.read_text());assert args.resume,'Use --resume after reviewing statuses.'
            assert prior['source_hashes']==expected and prior['base']==BASE
        else:
            atomic(manifest,dict(start=stamp(),source_hashes=expected,workers=args.workers,
                seeds=[300,400,500,600],gradient=[0,1],base=BASE))
        try:
            if args.workers==1:
                completed=[run(g,s,expected,args.resume) for s in (300,400,500,600) for g in (0,1)]
            else:
                def lane(g):return [run(g,s,expected,args.resume) for s in (300,400,500,600)]
                with ThreadPoolExecutor(max_workers=2) as executor:
                    jobs=[executor.submit(lane,g) for g in (0,1)]
                    completed=[name for j in jobs for name in j.result()]
            atomic(HERE/'results/DONE.json',dict(end=stamp(),models=completed))
            print(stamp(),'ALL_REPLAY_COMPLETE',flush=True)
        except BaseException as exc:
            STOP.set();atomic(HERE/'results/FAIL.json',dict(end=stamp(),error=repr(exc)));raise

if __name__=='__main__':main()
