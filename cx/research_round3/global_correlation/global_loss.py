"""Weighted population-Pearson pseudo-loss with detached raw-moment sketches.

Inspired by B2P-Corr (arXiv:2610.38171). This implementation extends the
population derivative to different fixed weights per target and clipping.
The gradient is EXACT when supplied exact current global moments. An EMA
sketch during SGD is an approximation, not exact full-dataset optimization.
"""
import torch


@torch.no_grad()
def raw_moments(p, y, w):
    p = p.detach().clamp(-2, 2).double()
    y, w = y.detach().double(), w.detach().double()
    return torch.stack((w.sum(0), (w*y).sum(0), (w*p).sum(0),
                        (w*y*y).sum(0), (w*p*p).sum(0), (w*y*p).sum(0)), -1)


def population_loss(p, y, w, mean_raw):
    """mean_raw is sum of moments / total row count, including zero-weight rows.

    Normalization uses estimated population mass, not current batch mass.
    This preserves global target/regime contributions in expectation under
    uniform row sampling. Each of the two targets has its own normalization.
    """
    s, sy, sp, syy, spp, syp = mean_raw.detach().to(p.dtype).unbind(-1)
    s = s.clamp_min(1e-12)
    my, mp = sy/s, sp/s
    vy = (syy/s-my.square()).clamp_min(1e-8)
    vp = (spp/s-mp.square()).clamp_min(1e-8)
    den = (vy*vp).sqrt()
    rho = (syp/s-my*mp)/den
    pc = p.clamp(-2, 2)-mp
    phi = .5*rho/vp*pc.square()-(y-my)/den*pc
    return ((w*phi).mean(0)/s).mean()


class MomentSketch:
    def __init__(self, mean_raw, alpha):
        self.mean_raw = mean_raw.detach().clone().double()
        self.alpha = float(alpha)
        self.steps = 0

    def loss(self, p, y, w):
        # Coefficients come from previous batches / exact refresh, preventing
        # a current row from changing its own normalization within this call.
        return population_loss(p, y, w, self.mean_raw)

    @torch.no_grad()
    def update(self, p, y, w):
        current = raw_moments(p, y, w)/len(p)
        self.mean_raw.lerp_(current, self.alpha)
        self.steps += 1

    @torch.no_grad()
    def refresh(self, mean_raw):
        self.mean_raw.copy_(mean_raw)
