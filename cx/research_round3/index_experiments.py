"""Inventory completed round3 fine-tuning runs without loading GPU weights.
Counts executions, not epochs, evaluations, copied checkpoints or frozen heads.
"""
import hashlib, json, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    dst=ROOT/'EXPERIMENT_INDEX.json';old=ROOT/'EXPERIMENT_INDEX.stage1.json'
    if dst.exists() and not old.exists():old.write_bytes(dst.read_bytes())
    records=[];pending=[]
    for family in ('finetune','global_correlation','adapters','function_anchor','supervised_unmix'):
        for mf in sorted((ROOT/family).rglob('manifest.json')):
            work=mf.parent;checkpoint=work/'epoch3.pt';histpath=work/'history.json'
            # Final evaluators store manifests too, but no training history.
            if not histpath.exists():continue
            hist=json.loads(histpath.read_text())
            complete=(checkpoint.exists() and hist and hist[-1].get('epoch')==3 and
                      ((work/'selection.json').exists() or (work/'result.json').exists()))
            if not complete:
                pending.append(str(work.relative_to(ROOT)));continue
            meta=json.loads(mf.read_text());record={
                'path':str(work.relative_to(ROOT)),'family':family,
                'fit_count':len(meta.get('fit_indices',[])),
                'source':meta.get('source_checkpoint',meta.get('source')),
                'training_seed':meta.get('seed'),'last_epoch':3,
                'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
                'manifest_sha256':sha(mf),'history_sha256':sha(histpath),
                'final_diagnostic':hist[-1],
                'score_caveat':'Interpret using local protocol: some full-V1 refit diagnostics are in-sample.'}
            records.append(record)
    assert len({r['path'] for r in records})==len(records)
    result={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'completed_runs':len(records),'pending_runs':pending,
            'note':'Completed fine-tuning executions including controls/replicas/refits; excludes six frozen temporal heads, CPU regressors, eval/export runs and failed-before-training launches.',
            'counts_by_family':{f:sum(r['family']==f for r in records) for f in sorted({r['family'] for r in records})},
            'runs':records}
    dst.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2))


if __name__=='__main__':main()
