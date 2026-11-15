"""CPU-only dependency failure checks; uses only temporary fake job files."""
from datetime import datetime,timezone
import json
import fcntl
import os
from pathlib import Path
import tempfile
import time
import run_interleave as runner

checks=[]

def must_fail(label,kind,fn):
    try:fn()
    except kind:checks.append(label)
    else:raise AssertionError(label+' did not reject the invalid dependency')

with tempfile.TemporaryDirectory(prefix='interleave_wait_test_') as tmp:
    tmp=Path(tmp);oldroot=runner.ROOT;runner.ROOT=tmp
    with (tmp/'lane.lock').open('a') as first,(tmp/'lane.lock').open('a') as second:
        fcntl.flock(first,fcntl.LOCK_EX|fcntl.LOCK_NB)
        must_fail('duplicate lane launcher lock rejected',BlockingIOError,
            lambda:fcntl.flock(second,fcntl.LOCK_EX|fcntl.LOCK_NB))
        fcntl.flock(first,fcntl.LOCK_UN)
        fcntl.flock(second,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checks.append('lane lock released when owner exits')
    statuses=tmp/'statuses';statuses.mkdir();(tmp/'runs').mkdir()
    binding=dict(model_prefix='TEST',status_directory=str(statuses),runner_pid=123,runner_start_ticks=456)
    runner.proc_identity=lambda pid:dict(state='S',start_ticks=456)
    runner.training_identity=lambda pid,name:dict(state='S',start_ticks=789)
    name='TEST_s300';log=tmp/'train.log';log.write_text('progress\n')
    state=dict(name=name,state='running',pid=234,start=datetime.now(timezone.utc).isoformat(),log=str(log))
    runner.atomic_json(statuses/(name+'.status.json'),state)
    assert runner.inspect_dependency(binding)==dict(ready=False,running=[name]);checks.append('live running dependency waits')
    bad=dict(state,state='failed');runner.atomic_json(statuses/(name+'.status.json'),bad)
    must_fail('intermediate failure aborts',RuntimeError,lambda:runner.inspect_dependency(binding))
    runner.atomic_json(statuses/(name+'.status.json'),state)
    runner.proc_identity=lambda pid:dict(state='S',start_ticks=999)
    must_fail('reused upstream runner PID detected',runner.TransitionError,lambda:runner.inspect_dependency(binding))
    runner.proc_identity=lambda pid:None
    must_fail('dead upstream runner detected',runner.TransitionError,lambda:runner.inspect_dependency(binding))
    runner.proc_identity=lambda pid:dict(state='S',start_ticks=456)
    runner.training_identity=lambda pid,name:None
    must_fail('dead training child detected',runner.TransitionError,lambda:runner.inspect_dependency(binding))
    runner.training_identity=lambda pid,name:dict(state='S',start_ticks=789)
    os.utime(log,(time.time()-1201,time.time()-1201))
    must_fail('20 minute log stall detected',RuntimeError,lambda:runner.inspect_dependency(binding))
    os.utime(log,None)
    past=dict(state,start=datetime.fromtimestamp(time.time()-10801,timezone.utc).isoformat())
    runner.atomic_json(statuses/(name+'.status.json'),past)
    must_fail('3 hour upstream runtime detected',RuntimeError,lambda:runner.inspect_dependency(binding))
    for seed in (300,400,500,600):
        n='TEST_s'+str(seed)
        runner.atomic_json(statuses/(n+'.status.json'),dict(state,name=n,state='complete',exit_code=0))
        for suffix in ('.pt','_last.pt'):(tmp/'runs'/(n+suffix)).write_bytes(b'checkpoint')
    runner.proc_identity=lambda pid:None
    runner.training_identity=lambda pid,name:None
    assert runner.inspect_dependency(binding)['ready'];checks.append('completed donor ready after runner exit')
    (tmp/'runs/TEST_s600_last.pt').unlink()
    must_fail('complete status without checkpoint rejected',RuntimeError,lambda:runner.inspect_dependency(binding))
    runner.ROOT=oldroot

result=dict(checks=checks,count=len(checks),gpu_used=False,external_processes_modified=False)
Path(__file__).with_name('interleave_runner_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
