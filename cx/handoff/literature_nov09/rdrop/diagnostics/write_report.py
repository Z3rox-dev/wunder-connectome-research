"""Summarize diagnostic artifacts without selecting a predictive result."""
from pathlib import Path
import json, re
HERE=Path(__file__).resolve().parent
RD=HERE.parent

def read(name):
    return json.loads((HERE/name).read_text())
pat=re.compile(r'b (\d+)/5571 loss ([\d.]+) lr (\S+)')
paths={'failed':RD/'logs/LITRD0_s300.log','original_sync':HERE/'original_sync_churn.log','private_async':HERE/'private_async_churn.log'}
logs={k:{int(b):(float(l),lr) for b,l,lr in pat.findall(p.read_text())} for k,p in paths.items()}
comparisons={}
for a,b in [('failed','original_sync'),('original_sync','private_async')]:
    ii=sorted(logs[a].keys() & logs[b].keys())
    comparisons[f'{a}_vs_{b}']={'printed_batches':len(ii),'first':min(ii),'last':max(ii),
        'maximum_rounded_loss_difference':max(abs(logs[a][i][0]-logs[b][i][0]) for i in ii),
        'printed_lr_identical':all(logs[a][i][1]==logs[b][i][1] for i in ii),
        'limitation':'Loss comparison is at four decimal places, not an all-parameter comparison.'}
report={
    'conclusion':'Original illegal-address cause remains unidentified. Private pools are a bounded, numerically neutral hardening measure, not a proven fix.',
    'failed_run':{
        'name':'LITRD0_s300','log':str(paths['failed']),
        'last_successful_print_batch_index':880,'error_reported_by':'float(tl) in the next progress print, transformed train.py:rdrop line643',
        'possible_origin_batch_indices':[881,900],
        'first_scheduled_evaluation_after_batch_count':1392,
        'observation':'Failure preceded every validation call. Alpha1 with the same input seed passed this region; this weakens, but does not exclude, deterministic input-based explanations.',
        'predictive_evidence':False},
    'tests':{
        'original_sync_churn':read('original_sync_churn/result.json'),
        'private_pool_40_update_parity':read('pool_parity.json'),
        'private_async_churn':read('private_async_churn/result.json')},
    'printed_loss_comparisons':comparisons,
    'static_review':[
        'No evident out-of-bounds index in linscan forward/backward for B16,T1000,H192; final64-row tile is masked. This is code review, not a memory-sanitizer proof.',
        'Graph state crosses graph boundaries through preallocated, detached copies. Per-graph gradient references remain live and the eager optimizer consumes them before another replay.',
        'The baseline also shares graph pools, and previous campaigns completed. PyTorch documentation permits independent shared-pool graphs when outputs are consumed or cloned before the next replay. Therefore shared pool use alone does not establish misuse.',
        'model.last_o retains an unused autograd reference for this graph-supported recipe. The AccumulateGrad stream warning occurs in successful runs too. Neither its presence nor removal establishes the original illegal-address cause.',
        'Two-process slowdown is consistent with CUDA context overhead but does not establish that concurrency caused memory corruption.'
    ],
    'limits':[
        'The original reproduction adds synchronization after load, graph replay and optimizer and may mask an asynchronous race.',
        'The private-pool stress has no added per-chunk synchronization, but changes pool ownership, includes allocator churn, omits validation/checkpointing, and uses one diagnostic process. It is not a reproduction of all original runtime conditions.',
        'The 40-update parity starts from an existing checkpoint with a fixed data/RNG stream; it proves only those tested updates. Long stress uses a fresh model with the original seed/data/LR schedule.',
        'No test here estimates predictive performance; the failed run must not be treated as an ensemble member or scored result.',
        'Successful bounded stress cannot rule out a rare driver/runtime/kernel/lifetime defect.'
    ],
    'operational_recommendation':'If parent elects to resume, use one worker and isolated per-graph pools in the R-Drop wrapper, preserving all failed artifacts. This keeps the objective and tested numerics unchanged and avoids unnecessary pool coupling. Do not claim identified root cause.',
    'sources':[
        {'url':'https://docs.pytorch.org/docs/2.15/notes/cuda.html#graph-memory-management','supports':'CUDA graph virtual-address lifetime and shared-pool safety conditions; independent-output exception.'},
        {'url':'https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/input_buffer.cpp','supports':'Meaning of stale autograd capture-stream warning; latest source does not guarantee identical behavior in installed torch2.14.0+cu130.'}
    ]}
if (HERE/'lifetime_parity.json').exists():
    z=read('lifetime_parity.json')
    report['tests']['unused_last_o_40_update_parity']=z
    report['lifetime_interpretation']='Clearing model.last_o immediately after ns=detach(ns) and before loss.backward removes the unused strong autograd reference. Under forced repeated warnings, AccumulateGrad warnings fell from 120 to 0, with exact 40-update parity. This establishes the warning mechanism in this probe, not the illegal-address cause. The combined private-pool+clear_last_o variant has 40-update coverage; the 30000-update async stress tested private pools without clearing.'
    report['operational_recommendation']+=' Clearing this unused reference in the isolated R-Drop body is also supported by exact 40-update parity and warning removal; auxiliary-head recipes are outside this validation.'
(HERE/'DIAGNOSTIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
s=report['tests']['original_sync_churn'];p=report['tests']['private_async_churn'];q=report['tests']['private_pool_40_update_parity']
text=f'''R-DROP CUDA ILLEGAL ADDRESS: BOUNDED DIAGNOSTIC REVIEW

Conclusion: {report['conclusion']}

Failure evidence
LITRD0_s300 last printed batch 880; the stack points to float(tl) in the next print, an asynchronous synchronization point. The originating operation can be in batches 881-900. First evaluation was scheduled after 1392 batches, so evaluation is not a plausible trigger for this failure. The failed run supplies no predictive evidence.

Completed tests
1. Original shared pools, original seed/data/LR, fresh model, synchronization after load/replay/optimizer plus deterministic 1–16 MiB allocator churn: {s['status']}, {s['optimizer_steps']} updates / {s['batches']} full batches, {s['elapsed_s']:.1f}s, peakallocated{s['peak_allocated_gb']:.3f}GB. All 45 printed losses through 880 agree with the failed run at four decimals. Synchronization can hide a race.
2. Shared vs private pools over 40 updates (two full batches, new sequences after 20): pass={q['pass']}. All losses, parameter arrays, gradients and final recurrent state agree exactly; final CUDA RNG state is identical. Peakallocated shared/private={q['arms']['shared']['peak_allocated_gb']:.3f}/{q['arms']['private']['peak_allocated_gb']:.3f}GB, peakreserved={q['arms']['shared']['peak_reserved_gb']:.3f}/{q['arms']['private']['peak_reserved_gb']:.3f}GB. These peakreserved values include process caching/JIT history, not isolated steady-state estimates. Timing includes unequal first-use overhead, so is not a performance comparison.
3. Private pools, original seed/data/LR, fresh model, no added chunk synchronization, same allocator churn: {p['status']}, {p['optimizer_steps']} updates / {p['batches']} full batches, {p['elapsed_s']:.1f}s, peakallocated{p['peak_allocated_gb']:.3f}GB. Printed loss comparison: {json.dumps(comparisons['original_sync_vs_private_async'])}.

Static review and limits
'''+''.join('- '+x+'\n' for x in report['static_review'])+'\n'+''.join('- '+x+'\n' for x in report['limits'])+'\nRecommendation\n'+report['operational_recommendation']+'\n\nSources\n'+''.join(x['url']+'\n'+x['supports']+'\n' for x in report['sources'])
if 'unused_last_o_40_update_parity' in report['tests']:
    z=report['tests']['unused_last_o_40_update_parity']
    text+='\nUnused last_o lifetime control\n'+report['lifetime_interpretation']+'\n'+json.dumps(z,indent=2)+'\n'
(HERE/'DIAGNOSTIC_REPORT.txt').write_text(text)
print(str(HERE/'DIAGNOSTIC_REPORT.json'))
