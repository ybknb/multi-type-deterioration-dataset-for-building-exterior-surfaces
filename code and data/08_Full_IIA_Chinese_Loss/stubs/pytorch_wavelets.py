"""Local stub for pytorch_wavelets, needed only to import RHDWT / MWPT; it is never used in practice."""
import torch.nn as nn


class _Unused(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError('pytorch_wavelets stub: not used by this model')


class DWTForward(_Unused):
    pass


class DWTInverse(_Unused):
    pass
