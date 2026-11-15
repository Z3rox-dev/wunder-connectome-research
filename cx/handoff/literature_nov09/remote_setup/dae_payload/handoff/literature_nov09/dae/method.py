"""Training-only current-input denoising reconstruction; independent implementation.

Inspired by Yirun Zhang's Jane Street 2020 supervised AE. This recurrent adaptation
keeps Net unchanged at inference; it is not a literal replication of AE-MLP.
"""
import json
from pathlib import Path

import torch

NOISE = 0.03527936123679956


def make_decoder(model, stats_path, device):
    """Separate module: never registered on model or included in its checkpoint."""
    stats = json.loads(Path(stats_path).read_text())
    assert len(stats['mean']) == len(stats['scale']) == 112
    assert stats['split'] == 'canonical fit excludes hold400'
    assert stats['seed'] == 20261109 and len(stats['seq_ids']) == 64
    # Initializing the auxiliary layer must not shift later model/noise RNG draws.
    with torch.random.fork_rng(devices=[]):
        decoder = torch.nn.Linear(192, 112)
    decoder = decoder.to(device)
    mean = torch.tensor(stats['mean'], dtype=torch.float32, device=device)
    scale = torch.tensor(stats['scale'], dtype=torch.float32, device=device)
    assert bool(torch.isfinite(mean).all()) and bool((scale > 0).all())
    return decoder, mean, scale


def reconstruction_loss(reconstructed, clean_x, row_weight, mean, scale):
    """FP32, equal feature weights after frozen train-only standardization.

    The clean target has no gradient and no corruption. row_weight equals CE's
    predicted-scoring mass plus floor, with warmup zero. It excludes |y| on purpose:
    changing the supervised weight definition would be a separate experiment.
    """
    target = ((clean_x.float() - mean) / scale).detach()
    per_row = (reconstructed.float() - target).square().mean(-1).reshape(-1)
    w = row_weight.reshape(-1).float()
    return (per_row * w).sum() / w.sum().clamp_min(1e-8)


GRAPH_BODY = '''        def _body(s, first):
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):
                o, ns = model(s.sx, None if first else s.state)
                reconstructed = dae_decoder(model.last_o)
                model.last_o = None  # decoder/autograd retain what backward needs; release Python's cross-step reference
            ns = detach(ns); o = o.float(); oa = o[..., 2:]; oo = o[..., :2].reshape(-1, 2)
            yy = s.sy.reshape(-1, 2); yt = s.syt.reshape(-1, 2); ww = s.sw.reshape(-1, 2)
            loss = a.wcw * _wcl(oo, yt, ww) + a.mse * (ww * (oo - yt) ** 2).sum() / (ww.sum() + 1e-8)
            lg = oa.reshape(-1, 2, a.nb)
            loss = loss + a.dist * (_cel(lg, yy, edges) * s.srw).sum() / s.srw.sum()
            rec = reconstruction_loss(reconstructed, s.sx, s.srw, dae_mean, dae_scale)
            loss = loss + DAE_ALPHA * rec
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dae_params, 1.0)
            return loss.detach(), ns

'''
