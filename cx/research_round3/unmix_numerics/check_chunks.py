"""Compare C streaming with the production-like 1000-row Torch evaluator.
Input-only follow-up to the 20k full-batch numerical stress-test failure.
"""
import probe as p
import json, types
import numpy as np
import torch


@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p.os.sched_setaffinity(0,{max(p.os.sched_getaffinity(0))})
    path=p.ROOT/'runs/STETT_s96_last.pt'
    ck=torch.load(path,map_location='cpu',weights_only=False)
    m=p.common.Net(ck['dscale'],**ck['cfg']).eval();m.load_state_dict(ck['sd'])
    orig=m.feat.um.forward
    x=np.asarray(np.load(p.ROOT/'data/train_x.npy',mmap_mode='r')[36:40],np.float32)
    packed=p.pack16x(str(path));result={}
    for variant in ('original','stable'):
        m.feat.um.forward=orig if variant=='original' else types.MethodType(p.stable_forward,m.feat.um)
        engine=p.CMinGRU16X(str(p.HERE/f'{variant}.so'),[packed])
        c=p.cstream(engine,x);parts=[];st=None
        for lo in range(0,20000,1000):
            pred,st=m(torch.from_numpy(x[:,lo:lo+1000]),st);parts.append(pred[...,:2].numpy())
        pred=np.concatenate(parts,1)
        result[variant]=p.err(c,pred)
    result['scope']='80k Train36..39 inputs, no labels/Valid; fixed1000-row chunk; no tolerance change or selection'
    result['source_sha256']=p.sha(path);result['script_sha256']=p.sha(__file__)
    result['probe_sha256']=p.sha(p.__file__)
    (p.HERE/'chunk1000_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
