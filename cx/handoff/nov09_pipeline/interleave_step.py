"""Isolated CUDA-graph TBPTT scheduler; no state crosses sequence cohorts."""
import torch


def build_interleaved_step(base_class, namespace, cohorts=8, verify=False):
    assert 1 <= cohorts <= 16
    a=namespace['a']; tmap=namespace['_tmap']; dev=namespace['dev']
    opt=namespace['opt'];sched=namespace['sched']
    # Production train.py defines _swalr after GS is instantiated.
    # Resolve it only when optimizer updates actually begin.
    def swalr():return namespace['_swalr']()

    class InterleavedGraphStep(base_class):
        def __init__(self):
            super().__init__()
            self.pending=[];self.actual_steps=0;self.cohorts_seen=0
            self.flush_sizes=[];self.order=[];self.state_checks=0
            self.max_state_error=0.;self.checked_pointers=0
            self.last_report_loss=None

        def _eval_boundary(self):
            b=namespace['b'];nb=namespace['nb']
            every=max(1,nb//(a.evals or int(max(4,a.epochs*2))))
            return (b+1)%every==0 or b==nb-1

        def batch(self,x,y,w,M2,tch,rbl,kdr,yce=None):
            cohort_id=self.cohorts_seen;self.cohorts_seen+=1
            if not self.ok:
                # Keep original graph warm-up/capture and the entire first
                # cohort unchanged, including its two real warm-up updates.
                result=super().batch(x,y,w,M2,tch,rbl,kdr,yce=yce)
                self.last_report_loss=result.detach()
                steps=x.shape[1]//a.chunk;self.actual_steps+=steps
                if verify:self.order.extend((cohort_id,c) for c in range(steps))
                return result
            B,Lb=x.shape[:2]
            m2=(a.maskfloor+M2) if M2 is not None else torch.ones(B,Lb,device=dev)
            F=dict(x=x,y=(yce if yce is not None else y),w=w,
                yt=(y if rbl is None else a.rba*rbl.clamp(-2,2)+(1-a.rba)*y),
                rw=m2*(torch.arange(Lb,device=dev)>=99)[None].float())
            kd=tch is not None and a.kd>0
            assert kd==self.kd
            if kd:
                F['tt']=tch.clamp(-2,2)
                F['wk']=((a.kdmf+M2) if (a.kdmf>=0 and M2 is not None) else m2)*(kdr[:,None] if kdr is not None else 1.)
            self.pending.append((cohort_id,F))
            if len(self.pending)<cohorts and not self._eval_boundary():
                return self.last_report_loss
            return self.flush()

        def flush(self):
            if not self.pending:return torch.zeros((),device=dev)
            batch_shape=self.pending[0][1]['x'].shape
            assert all(F['x'].shape==batch_shape for _,F in self.pending)
            chunks=batch_shape[1]//a.chunk
            banks=[None]*len(self.pending)
            total=torch.zeros((),device=dev)
            self.flush_sizes.append(len(banks))
            for c in range(chunks):
                for j,(cohort_id,F) in enumerate(self.pending):
                    if c>0:tmap(lambda d,v:d.copy_(v),self.state,banks[j])
                    self._load(c,F)
                    expected=None
                    if verify and c in (0,1,chunks-1):
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                            _,expected=namespace['model'](self.sx,None if c==0 else banks[j])
                        expected=tmap(lambda v:v.detach().clone(),expected)
                    graph,loss,grads=self.g[c==0]
                    graph.replay()
                    if expected is not None:
                        errors=[]
                        tmap(lambda u,v:errors.append(float((u.float()-v.float()).abs().max())),self.state,expected)
                        self.max_state_error=max(self.max_state_error,max(errors,default=0.))
                        assert max(errors,default=0.)<1e-5, errors
                        self.state_checks+=1
                    for p,g in zip(self.params,grads):p.grad=g
                    opt.step();sched.step();swalr();total+=loss
                    if banks[j] is None:banks[j]=tmap(lambda v:v.detach().clone(),self.state)
                    else:tmap(lambda d,v:d.copy_(v),banks[j],self.state)
                    if verify:
                        self.order.append((cohort_id,c))
                        static=[];owned=[]
                        tmap(lambda v:static.append(v.data_ptr()),self.state)
                        for bank in banks:
                            if bank is not None:
                                def check(v):
                                    assert not v.requires_grad
                                    owned.append(v.data_ptr())
                                tmap(check,bank)
                        assert len(set(owned))==len(owned)
                        assert not set(static)&set(owned)
                        grad_pointers={p.grad.data_ptr() for p in self.params if p.grad is not None}
                        assert not set(owned)&grad_pointers
                        self.checked_pointers+=len(owned)
                    self.actual_steps+=1
            self.last_report_loss=(total/len(self.pending)).detach()
            self.pending.clear()
            return self.last_report_loss

    return InterleavedGraphStep()
