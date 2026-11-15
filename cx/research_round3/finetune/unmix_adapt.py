"""Supervised Unmix adaptation, exported to the unchanged legacy buffer layout."""
import types
import torch


def effective_spline(um, i, K, a, b):
    sl0, cum0 = getattr(um, f'sl{i}'), getattr(um, f'cum{i}')
    delta = getattr(um, f'log_slope_delta{i}')
    sl = sl0 * delta.exp()[None, :]
    change = torch.cat([torch.zeros_like(sl[:, :1]), (sl - sl0).cumsum(1)], 1)
    return sl, cum0 + change * ((b - a) / K)


def spline_g(um, i, z, K, a, b):
    sl, cum = effective_spline(um, i, K, a, b)
    u = ((z - a) / (b - a) * K).clamp(0, K - 1e-4)
    j = u.floor().long()
    ar = torch.arange(z.shape[-1], device=z.device).expand_as(j)
    # Preserve the source's exact floating-point operation order.
    return cum[ar, j] + (u - j) * sl[ar, j] * (b - a) / K


def promote(model, mode):
    assert mode in ('w', 'w_spline')
    um = model.feat.um
    for i, _, K, _, _ in um.blocks:
        value = um._buffers.pop(f'W{i}')
        um.register_parameter(f'W{i}', torch.nn.Parameter(value.clone()))
        if mode == 'w_spline':
            um.register_parameter(f'log_slope_delta{i}', torch.nn.Parameter(value.new_zeros(K)))
    if mode == 'w_spline':
        um.g = types.MethodType(spline_g, um)
    return model


def export_state(model, mode):
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if mode == 'w_spline':
        um = model.feat.um
        for i, _, K, a, b in um.blocks:
            sl, cum = effective_spline(um, i, K, a, b)
            sd[f'feat.um.sl{i}'], sd[f'feat.um.cum{i}'] = sl.detach().clone(), cum.detach().clone()
            del sd[f'feat.um.log_slope_delta{i}']
    return sd
