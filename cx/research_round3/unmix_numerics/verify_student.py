"""Input-only replication on an existing student and longer sequences.

The initial source/combo check used the same architecture. This independent
stage exercises slow-context state, 20k-row histories and 127-row chunks.
"""
import probe as p
import json, time, types
import numpy as np
import torch


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p.os.sched_setaffinity(0,{max(p.os.sched_getaffinity(0))})
    path=p.ROOT/'runs/STETT_s96_last.pt'
    proto={'source':str(path),'checkpoint_sha256':p.sha(path),'probe_sha256':p.sha(p.__file__),
           'stable_C_sha256':p.sha(p.HERE/'mgu16x_stable.c'),
           'inputs':'Train36..39, full20000rows; no labels/masks/Valid',
           'new_training':False,'new_hyperparameters':False,'GPU':False,
           'tolerance_C_vs_torch_max':.01,'tolerance_torch_batch_vs_stream':.001}
    (p.HERE/'student_protocol.json').write_text(json.dumps(proto,indent=2))
    x=np.asarray(np.load(p.ROOT/'data/train_x.npy',mmap_mode='r')[36:40],np.float32)
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=p.common.Net(ck['dscale'],**ck['cfg']).eval();model.load_state_dict(ck['sd'])
    model.feat.um.forward=types.MethodType(p.stable_forward,model.feat.um)
    packed=p.pack16x(str(path))
    engines={v:p.CMinGRU16X(str(p.HERE/f'{v}.so'),[packed]) for v in ('original','stable')}
    started=time.perf_counter();stream=p.tstream(model,x)
    with torch.inference_mode():
        batch=model(torch.from_numpy(x),None)[0][...,:2].numpy()
        st=None;parts=[]
        for lo in range(0,x.shape[1],127):
            pr,st=model(torch.from_numpy(x[:,lo:lo+127]),st);parts.append(pr[...,:2].numpy())
        chunk=np.concatenate(parts,1)
    cs={k:p.cstream(v,x) for k,v in engines.items()}
    reset=p.err(p.cstream(engines['stable'],x[:1,:1000]),cs['stable'][:1,:1000])['max_abs']
    times={k:[] for k in engines}
    for i in range(5):
        for k in (('original','stable') if i%2==0 else ('stable','original')):
            t=time.perf_counter();p.cstream(engines[k],x)
            times[k].append((time.perf_counter()-t)*1e6/(x.shape[0]*x.shape[1]))
    result={'protocol':proto,'cfg':ck['cfg'],'rows':int(x.shape[0]*x.shape[1]),
            'torch_batch_vs_stream':p.err(batch,stream),'torch_chunk127_vs_stream':p.err(chunk,stream),
            'C_vs_torch_stream':p.err(cs['stable'],stream),'C_new_vs_original':p.err(cs['stable'],cs['original']),
            'reset_error':reset,'timing_us':{k:dict(median=float(np.median(v)),values=v) for k,v in times.items()},
            'paired_ratio':float(np.median(np.asarray(times['stable'])/times['original'])),
            'seconds':time.perf_counter()-started}
    result['passed']=result['torch_batch_vs_stream']['max_abs']<.001 and result['torch_chunk127_vs_stream']['max_abs']<.001 and result['C_vs_torch_stream']['max_abs']<.01 and reset==0
    (p.HERE/'student_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
