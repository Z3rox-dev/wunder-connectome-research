"""Isolated fixed-stride prefix replay; production train/common stay untouched.

Both arms replay the preceding R rows at current parameters and execute each new
chunk in [C-R,R] pieces. Only gradient connectivity across replay differs.
The returned state is at C-R, ready to replay the trailing R rows next update.
"""
from __future__ import annotations
import ast
import inspect
import textwrap
import types
from pathlib import Path
import torch
import common


def private_pool_source(source):
    """Give first/continuing captures independent allocator pools, in memory."""
    old='s.g = {}; pool = torch.cuda.graph_pool_handle()'
    assert source.count(old)==1,'GraphStep pool initialization changed; review.'
    source=source.replace(old,'s.g = {}  # isolated first/continuing graph pools')
    old="torch.cuda.graph(g, pool=pool, capture_error_mode='thread_local')"
    assert source.count(old)==1,'GraphStep capture changed; review.'
    return source.replace(old,"torch.cuda.graph(g, capture_error_mode='thread_local')")


def connect_recurrent_state(model):
    assert isinstance(model.rnn,common.MinGRUNet)
    assert not model.rnn.K and model.rnn.E<=1
    source=textwrap.dedent(inspect.getsource(common.MinGRUNet.forward))
    assert source.count('hs.append(hT.detach())')==1
    source=source.replace('hs.append(hT.detach())','hs.append(hT)')
    namespace=dict(common.__dict__)
    exec(compile(source,'<isolated-connected-MinGRUNet-forward>','exec'),namespace)
    model.rnn.forward=types.MethodType(namespace['forward'],model.rnn)


def transformed_body(source,clear_last_o=True):
    tree=ast.parse(source)
    cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='GraphStep')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_body')
    body=textwrap.dedent('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]))
    old='        o, ns = model(s.sx, None if first else s.state)'
    new='''        if first:
            replay_state = None
        else:
            with torch.set_grad_enabled(s.replay_grad):
                _, replay_state = model(s.srx, s.state)
            if not s.replay_grad: replay_state = detach(replay_state)
        left, middle = model(s.sx[:, :s.split], replay_state)
        right, _ = model(s.sx[:, s.split:], middle)
        o = torch.cat((left, right), dim=1)
        ns = middle'''
    assert body.count(old)==1, 'GraphStep forward changed; review integration.'
    body=body.replace(old,new)
    if clear_last_o:
        old='    ns = detach(ns); o = o.float();'
        assert body.count(old)==1
        body=body.replace(old,'    ns = detach(ns); model.last_o = None; o = o.float();')
    return body


def build_replay_step(Original,namespace,rows=256,gradient=True,clear_last_o=True):
    a=namespace['a'];model=namespace['model']
    assert a.chunk==1000 and rows==256
    assert not (model.tick or model.period or model.reset or model.hskip or model.rcond)
    assert model.dist==15 and not model.joint
    connect_recurrent_state(model)
    source=Path('/workspace/cx/train.py').read_text()
    local={}
    exec(compile(transformed_body(source,clear_last_o),'<isolated-replay-GraphStep-body>','exec'),namespace,local)

    class ReplayStep(Original):
        _body=local['_body']

        def __init__(s):
            super().__init__();s.replay_rows=rows;s.split=a.chunk-rows
            s.replay_grad=bool(gradient);s.actual_steps=0;s.batches=0
            s.new_rows=0;s.replayed_rows=0

        def _load(s,c,F):
            super()._load(c,F)
            if c:
                at=c*a.chunk
                s.srx.copy_(F['x'][:,at-rows:at])
            else:s.srx.zero_()

        def batch(s,x,y,w,M2,tch,rbl,kdr,yce=None):
            assert x.shape[1]%a.chunk==0
            if not hasattr(s,'srx'):
                s.srx=torch.zeros(x.shape[0],rows,x.shape[2],device=x.device,dtype=x.dtype)
            # Original GraphStep resets chunk0 through its first=True graph.
            result=super().batch(x,y,w,M2,tch,rbl,kdr,yce=yce)
            chunks=x.shape[1]//a.chunk
            s.actual_steps+=chunks;s.batches+=1
            s.new_rows+=x.shape[0]*x.shape[1]
            s.replayed_rows+=x.shape[0]*(chunks-1)*rows
            return result

    return ReplayStep()
