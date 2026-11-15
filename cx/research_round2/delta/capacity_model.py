"""Capacity-matched control: d192 residual stream, minGRU state H256.

Front end, output head, dataset, loss and schedule match the other two arms.
"""
from delta_model import torch, F, HERE
from common import Net


def build(kind, dscale, seed=300):
    if kind != 'mingru256':
        raise ValueError(kind)
    torch.manual_seed(seed)
    return Net(dscale, hid=192, layers=2, cell='mingru-H256', unmix=1,
               sside=48, hier=128, dist=15)
