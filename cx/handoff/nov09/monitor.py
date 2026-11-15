"""Read-only process progress; append each completed experiment result once."""
from pathlib import Path
import json
import re
ROOT=Path('/workspace/cx')
HERE=ROOT/'handoff/nov09'
seen_path=HERE/'results/journaled.json'
seen=set(json.loads(seen_path.read_text())) if seen_path.exists() else set()
paths=list((HERE/'results').glob('N9*.status.json'))+list((ROOT/'handoff/nov09_eval').glob('N9*.status.json'))
for path in sorted(paths):
    s=json.loads(path.read_text());p=Path(s['log'])
    lines=p.read_text(errors='replace').splitlines() if p.exists() else []
    ev=[json.loads(line[5:]) for line in lines if line.startswith('EVAL ')]
    steps=[line for line in lines if line.startswith('b ')]
    state=s['state']; name=s['name']
    metric=f"V1={ev[-1]['v1']:.6f} V2={ev[-1]['v2']:.6f}" if ev else 'nessuna valutazione ancora'
    print(name,state,steps[-1].split(' loss ')[0] if steps else '',metric)
    if state in ('complete','failed') and name not in seen:
        if state=='complete':
            best=max(ev,key=lambda x:x['v1'])
            line=f"- 11-09 risultato singolo {name}: V1 {best['v1']:.8f}, V2 {best['v2']:.8f} (checkpoint scelto su V1), tempo {s['seconds']:.0f}s. Dato intermedio: nessun verdetto prima del confronto ensemble su quattro semi.\n"
        else:
            line=f"- 11-09 {name}: job fallito (exit {s.get('exit_code', 'non disponibile')}); vedere {p}. Nessun punteggio accettato.\n"
        for target in ('LIBRO_NERO.md','PLAN.md'):
            with (ROOT/target).open('a') as f:f.write(line)
        seen.add(name)
seen_path.write_text(json.dumps(sorted(seen),indent=2)+'\n')
