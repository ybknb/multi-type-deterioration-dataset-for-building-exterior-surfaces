#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
C3k2-IIA feature enhancement module
Replaces the bottleneck inside the native C3k2 block with a bottleneck that contains interaction information attention (IIA)
Used at every C3k2 position of the backbone and the neck

Core module of the method.

Author: the authors of this package
Version: 1.0
"""

import torch
import torch.nn as nn
from iiattention import IIA


class Bottleneck_IIA(nn.Module):
    """
    Bottleneck with interaction information attention (IIA)

    This module adds the IIA attention mechanism to the standard bottleneck,
    modelling vertical and horizontal attention weights to strengthen the response to directional weak-texture targets.

    Structure: Conv -> BN -> Act -> Conv -> BN -> Act -> IIA -> (+ residual)

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
        shortcut (bool): use a residual connection, default True
        g (int): convolution groups, default 1
        k (tuple): kernel size, default (3, 3)
        e (float): expansion ratio, default 0.5
    """

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super(Bottleneck_IIA, self).__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, c_, k[0], 1, padding=k[0] // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.act1 = nn.SiLU()
        self.cv2 = nn.Conv2d(c_, c2, k[1], 1, padding=k[1] // 2, groups=g)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()
        self.iia = IIA(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """
        Forward pass

        Args:
            x (torch.Tensor): input tensor

        Returns:
            torch.Tensor: enhanced feature tensor
        """
        out = self.act1(self.bn1(self.cv1(x)))
        out = self.act2(self.bn2(self.cv2(out)))
        out = self.iia(out)
        if self.add and out.shape == x.shape:
            return x + out
        return out


class Bottleneck_IIA_V2(nn.Module):
    """
    Bottleneck with interaction information attention (IIA) V2  (enhanced)

    Adds adaptive weight adjustment and feature enhancement on top of Bottleneck_IIA.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
        shortcut (bool): use a residual connection, default True
        g (int): convolution groups, default 1
        k (tuple): kernel size, default (3, 3)
        e (float): expansion ratio, default 0.5
    """

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super(Bottleneck_IIA_V2, self).__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, c_, k[0], 1, padding=k[0] // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.act1 = nn.SiLU()

        self.cv2 = nn.Conv2d(c_, c_, k[1], 1, padding=k[1] // 2, groups=g)
        self.bn2 = nn.BatchNorm2d(c_)
        self.act2 = nn.SiLU()

        self.cv3 = nn.Conv2d(c_, c2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)
        self.act3 = nn.SiLU()

        self.iia = IIA(c2)
        self.add = shortcut and c1 == c2
        self.alpha = nn.Parameter(torch.ones(1))

    def forward(self, x):
        out = self.act1(self.bn1(self.cv1(x)))
        out = self.act2(self.bn2(self.cv2(out)))
        out = self.act3(self.bn3(self.cv3(out)))
        out = self.iia(out)
        if self.add and out.shape == x.shape:
            return x + self.alpha * out
        return out


class C3k2_IIA(nn.Module):
    """
    C3k2-IIA feature enhancement module

    Replaces the bottleneck of the native C3k2 block with the IIA version,
    used at every C3k2 position of the backbone and the neck.

    The IIA mechanism adaptively strengthens the response to directional weak-texture targets such as cracks,
    while suppressing background wall texture and noise.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
        n (int): number of Bottleneck_IIA blocks, default 1
        c3k (bool): use the C3k structure, default False
        e (float): expansion ratio, default 0.5
        g (int): convolution groups, default 1
        shortcut (bool): use a residual connection, default True
        attn (bool): use the attention mechanism, default False
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True, attn=False):
        super(C3k2_IIA, self).__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
        self.bn1 = nn.BatchNorm2d(2 * self.c)
        self.act1 = nn.SiLU()
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

        self.m = nn.ModuleList(
            Bottleneck_IIA(self.c, self.c, shortcut, g) for _ in range(n)
        )

    def forward(self, x):
        """
        Forward pass

        Args:
            x (torch.Tensor): input tensor

        Returns:
            torch.Tensor: enhanced feature tensor
        """
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.act2(self.bn2(self.cv2(torch.cat(y, 1))))


class C3k2_IIA_V2(nn.Module):
    """
    C3k2-IIA feature enhancement module V2  (enhanced)

    Uses the enhanced Bottleneck_IIA_V2 on top of the original C3k2_IIA,
    which further improves feature extraction.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
        n (int): number of Bottleneck_IIA blocks, default 1
        c3k (bool): use the C3k structure, default False
        e (float): expansion ratio, default 0.5
        g (int): convolution groups, default 1
        shortcut (bool): use a residual connection, default True
        attn (bool): use the attention mechanism, default False
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True, attn=False):
        super(C3k2_IIA_V2, self).__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
        self.bn1 = nn.BatchNorm2d(2 * self.c)
        self.act1 = nn.SiLU()
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

        self.m = nn.ModuleList(
            Bottleneck_IIA_V2(self.c, self.c, shortcut, g) for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.act2(self.bn2(self.cv2(torch.cat(y, 1))))


def test_c3k2_iia_module():
    """Smoke test for the C3k2-IIA module."""
    print("=" * 60)
    print("testing the C3k2-IIA (feature enhancement) module")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\ndevice: {device}")

    print("\n1. Bottleneck_IIA module:")
    bottleneck = Bottleneck_IIA(64, 64).to(device)
    x = torch.randn(1, 64, 32, 32, device=device)
    out = bottleneck(x)
    print(f"   input: (1, 64, 32, 32) -> output: {out.shape}")
    assert out.shape == x.shape, "Bottleneck_IIA output shape mismatch"

    param_count = sum(p.numel() for p in bottleneck.parameters())
    print(f"   parameters: {param_count:,}")

    print("\n2. C3k2-IIA module:")
    c3k2_iia = C3k2_IIA(64, 128, n=1).to(device)
    out = c3k2_iia(x)
    print(f"   input: (1, 64, 32, 32) -> output: {out.shape}")
    assert out.shape[0] == 1 and out.shape[1] == 128, "C3k2_IIA output channel mismatch"

    param_count = sum(p.numel() for p in c3k2_iia.parameters())
    print(f"   parameters: {param_count:,}")

    print("\n" + "=" * 60)
    print("C3k2-IIA module test passed")
    print("=" * 60)

    return True


if __name__ == "__main__":
    test_c3k2_iia_module()
