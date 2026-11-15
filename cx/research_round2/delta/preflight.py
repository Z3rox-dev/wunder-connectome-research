"""Check FLA recurrence, gradients and chunked LOB state before training."""
import json, time
from pathlib import Path
import numpy as np
from delta_model import torch, F, chunk_gated_delta_rule, build
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.15)
torch.manual_seed(61103)
B, T, H, K, V = 2, 128, 3, 32, 64
q = F.normalize(torch.randn(B,T,H,K,device='cuda'),dim=-1).bfloat16().requires_grad_()
k = F.normalize(torch.randn(B,T,H,K,device='cuda'),dim=-1).bfloat16().requires_grad_()
v = torch.randn(B,T,H,V,device='cuda').bfloat16().requires_grad_()
g = F.logsigmoid(torch.randn(B,T,H,device='cuda')+4).detach().requires_grad_()
beta = torch.rand(B,T,H,device='cuda',requires_grad=True)
inputs = [q,k,v,g,beta]
t0=time.perf_counter()
o,s=chunk_gated_delta_rule(q,k,v,g,beta,scale=1.,output_final_state=True)
loss=o.float().square().mean()+s.square().mean()*.01
grads=torch.autograd.grad(loss,inputs)
qr,kr,vr,gr,br=[a.detach().float().requires_grad_() for a in inputs]
ref,rs=naive_recurrent_gated_delta_rule(qr,kr,vr,br,gr,scale=1.,output_final_state=True)
rl=ref.square().mean()+rs.square().mean()*.01
rgrads=torch.autograd.grad(rl,[qr,kr,vr,gr,br])
relative=lambda a,b: float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-8))
report={'kernel_output_relative_l2':relative(o,ref),'kernel_state_relative_l2':relative(s,rs),
        'kernel_gradient_relative_l2':[relative(a,b) for a,b in zip(grads,rgrads)]}
assert report['kernel_output_relative_l2'] < .025
assert report['kernel_state_relative_l2'] < .025
assert max(report['kernel_gradient_relative_l2']) < .05
del o,s,loss,grads,ref,rs,rl,rgrads,inputs,q,k,v,g,beta,qr,kr,vr,gr,br
model=build('delta',np.ones(112,np.float32)).cuda().eval()
x=torch.randn(2,256,112,device='cuda')*.3
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    model.m1.copy_(torch.linspace(-1.,1.,15)[None].expand(2,-1).cuda())
    full,_=model(x)
    first,h=model(x[:,:128]); second,_=model(x[:,128:],h)
    replay,_=model(x[:,:128]); chunked=torch.cat([first,second],1)
report['lob_chunk_logits_max_abs']=float((chunked[...,2:]-full[...,2:]).abs().max())
report['lob_prefix_logits_max_abs']=float((first[...,2:]-full[:,:128,2:]).abs().max())
report['lob_reset_exact']=bool(torch.equal(replay,first))
assert report['lob_chunk_logits_max_abs'] < .08
assert report['lob_prefix_logits_max_abs'] < .03
assert report['lob_reset_exact']
model.train()
x=torch.randn(4,1000,112,device='cuda')*.3
torch.cuda.reset_peak_memory_stats()
t=time.perf_counter()
for _ in range(3):
    model.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):out,_=model(x)
    out[...,2:].float().square().mean().backward()
torch.cuda.synchronize()
report['forward_backward_seconds_per_4000_rows_including_compile']=(time.perf_counter()-t)/3
report['peak_cuda_allocated_MB']=torch.cuda.max_memory_allocated()/2**20
report['elapsed_seconds']=time.perf_counter()-t0
(Path(__file__).parent/'preflight.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
