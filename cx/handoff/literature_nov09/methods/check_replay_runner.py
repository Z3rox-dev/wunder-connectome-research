"""CPU-only runner guards; no subprocess is actually started."""
import fcntl
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import run_replay as q

results={}
with tempfile.TemporaryDirectory() as temporary:
    root=Path(temporary);here=root/'probe';here.mkdir()
    for p in (here/'logs',here/'results',root/'runs'):p.mkdir()
    (root/'runs/LE8T_s300.pt').write_bytes(b'parent fixture')
    expected={'fixture':'frozen'}
    with patch.object(q,'ROOT',root),patch.object(q,'HERE',here),patch.object(q,'hashes',lambda:expected):
        with (here/'results/runner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with patch.object(sys,'argv',['run_replay.py']):
                try:q.main()
                except BlockingIOError:results['duplicate_launcher_rejected']=True
                else:raise AssertionError('Second launcher acquired lock')
        with patch.object(sys,'argv',['run_replay.py']):
            try:q.main()
            except FileNotFoundError:results['missing_private_pool_qa_rejected']=True
            else:raise AssertionError('Unverified private-pool runner was allowed')
        with patch.object(q.subprocess,'Popen',side_effect=OSError('intentional CPU fixture failure')):
            try:q.run(0,300,expected,False)
            except OSError:pass
            else:raise AssertionError('Expected simulated startup failure')
        status=json.loads((here/'results/LITRP0_s300.status.json').read_text())
        assert status['state']=='failed' and 'exit_code' in status and status['exit_code'] is None
        results['startup_failure_recorded']=True;q.STOP.clear()
        for suffix in ('.pt','_last.pt'):(root/'runs'/('LITRP0_s300'+suffix)).write_bytes(b'child fixture')
        status.update(state='complete',exit_code=0,source_hashes=expected)
        (here/'results/LITRP0_s300.status.json').write_text(json.dumps(status))
        assert q.run(0,300,expected,True)=='LITRP0_s300'
        results['explicit_complete_resume_skips']=True
        try:q.run(0,300,expected,False)
        except RuntimeError:results['implicit_overwrite_rejected']=True
        else:raise AssertionError('Overwrite accepted')
        with patch.object(q,'hashes',lambda:{'fixture':'modified'}):
            try:q.run(1,300,expected,False)
            except AssertionError:results['source_drift_rejected']=True
            else:raise AssertionError('Source drift accepted')
q.STOP.clear()
results.update(status='passed',gpu_used=False,subprocess_started=False)
(Path(__file__).resolve().parent/'replay_runner_checks.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
