"""Root-owned completion journal. Does not start/stop jobs or inspect V2 scores."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/workspace/cx')
HERE = Path(__file__).resolve().parent
STATE = HERE/'journaled_completions.json'
seen = json.loads(STATE.read_text()) if STATE.exists() else {}
new = []
for folder, prefix in [('methods','LITRP'),('rdrop','LITRD'),('dae','LITDAE')]:
    for p in sorted((HERE/folder/'results').glob(prefix+'*.status.json')):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if d.get('state') != 'complete':
            continue
        key = d['name'] + ':' + d['end']
        if key in seen:
            continue
        ck = ROOT/'runs'/(d['name']+'.pt')
        assert ck.is_file() and d['exit_code'] == 0
        digest = hashlib.sha256(ck.read_bytes()).hexdigest()
        label = 'screen1ep, soloV1' if folder == 'methods' else 'training8ep, confronto completo in attesa'
        entry = (f"\n{d['end'][:10]} | letteratura {d['name']} | completo exit0; "
                 f"{round(d['seconds'])} secondi; {label}. "
                 f"Checkpoint SHA256 {digest[:16]}; stato {p.relative_to(ROOT)}.\n")
        for dest in ('LIBRO_NERO.md','PLAN.md'):
            with (ROOT/dest).open('a') as out:
                out.write(entry)
        seen[key] = dict(name=d['name'],status=str(p),checkpoint_sha256=digest)
        new.append(d['name'])
tmp = STATE.with_suffix('.json.partial')
tmp.write_text(json.dumps(seen,indent=2)+'\n')
tmp.replace(STATE)
print(json.dumps(dict(new_completions=new,total_journaled=len(seen))))
