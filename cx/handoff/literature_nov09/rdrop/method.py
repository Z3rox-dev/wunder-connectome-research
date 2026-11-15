"""R-Drop adaptation; no change to inference or recurrent state semantics.

Liang et al., NeurIPS 2021, https://arxiv.org/abs/2106.14448.
Independently implemented from the two-view objective in the paper.
Only the existing locked OUTPUT dropout is used. Both views therefore have
identical recurrent states. We keep the first view's state, not an average.
"""
import torch


def symmetric_kl(logits_a, logits_b):
    """Sum over classes and two targets, retaining each row (FP32)."""
    la = logits_a.float().log_softmax(-1)
    lb = logits_b.float().log_softmax(-1)
    return (0.5 * ((la.exp() - lb.exp()) * (la - lb)).sum(-1)).sum(-1)


def supervised(output, y, w, row_weight, edges, wcorr, ce, wcw=1., mse=.1, dist=1.):
    out = output.float().reshape(-1, output.shape[-1])
    pred = out[:, :2]
    logits = out[:, 2:].reshape(-1, 2, 15)
    y = y.reshape(-1, 2)
    w = w.reshape(-1, 2)
    rw = row_weight.reshape(-1)
    loss = wcw * wcorr(pred, y, w)
    loss = loss + mse * (w * (pred-y).square()).sum() / (w.sum() + 1e-8)
    loss = loss + dist * (ce(logits, y, edges) * rw).sum() / rw.sum()
    return loss, logits


def two_view_loss(a, b, y, w, row_weight, edges, wcorr, ce, alpha=1., wcw=1., mse=.1, dist=1.):
    la, za = supervised(a, y, w, row_weight, edges, wcorr, ce, wcw, mse, dist)
    lb, zb = supervised(b, y, w, row_weight, edges, wcorr, ce, wcw, mse, dist)
    rw = row_weight.reshape(-1)
    kl = (symmetric_kl(za, zb) * rw).sum() / rw.sum()
    return .5 * (la + lb) + alpha * kl, kl


GRAPH_BODY = '''        def _body(s, first):
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):
                o1, ns = model(s.sx, None if first else s.state)
                o2, _ = model(s.sx, None if first else s.state)
            loss, kl = two_view_loss(o1, o2, s.sy, s.sw, s.srw, edges,
                _wcl, _cel, alpha=RD_ALPHA, wcw=a.wcw, mse=a.mse, dist=a.dist)
            ns = detach(ns)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            return loss.detach(), ns

'''
