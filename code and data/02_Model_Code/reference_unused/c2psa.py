#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
C2PSA top-level semantic enhancement module (C2PSA with multi-dimensional collaborative attention)
Further strengthens top-level feature interaction and fusion; cascaded with MCALayer it forms the top-level semantic enhancement unit

Core module of the method.

Author: the authors of this package
Version: 1.0
"""

import torch
import torch.nn as nn
from mca_layer import MCALayer, MCALayerPlus


class C2PSA(nn.Module):
    """
    C2PSA top-level semantic enhancement module

    This module further strengthens top-level feature interaction and fusion,
    and cascaded with MCALayer forms the top-level semantic enhancement unit.

    Structure: Split -> MCALayer -> Concat -> Conv

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels; None means the same as c1
        n (int): number of MCALayer blocks, default 1
        g (int): convolution groups, default 1
        e (float): expansion ratio, default 0.5
    """

    def __init__(self, c1, c2=None, n=1, g=1, e=0.5):
        super(C2PSA, self).__init__()
        c2 = c2 or c1
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
        self.bn1 = nn.BatchNorm2d(2 * self.c)
        self.act1 = nn.SiLU()

        self.cv2 = nn.Conv2d(2 * self.c, c2, 1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

        self.m = nn.ModuleList(
            MCALayer(self.c, self.c, ratio=8) for _ in range(n)
        )

    def forward(self, x):
        """
        Forward pass

        Args:
            x (torch.Tensor): input tensor [B, C, H, W]

        Returns:
            torch.Tensor: enhanced feature tensor [B, C, H, W]
        """
        x = self.bn1(self.cv1(x))
        x = self.act1(x)
        a, b = x.chunk(2, 1)

        a = self.m[0](a) if len(self.m) > 0 else a
        b = self.m[0](b) if len(self.m) > 0 else b

        out = torch.cat([a, b], dim=1)
        return self.act2(self.bn2(self.cv2(out)))


class C2PSA_V2(nn.Module):
    """
    C2PSA top-level semantic enhancement module V2  (enhanced)

    Uses the enhanced MCALayerPlus on top of the original C2PSA,
    which further improves top-level feature interaction and fusion.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels; None means the same as c1
        n (int): number of MCALayer blocks, default 1
        g (int): convolution groups, default 1
        e (float): expansion ratio, default 0.5
    """

    def __init__(self, c1, c2=None, n=1, g=1, e=0.5):
        super(C2PSA_V2, self).__init__()
        c2 = c2 or c1
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
        self.bn1 = nn.BatchNorm2d(2 * self.c)
        self.act1 = nn.SiLU()

        self.cv2 = nn.Conv2d(2 * self.c, c2, 1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

        self.m = nn.ModuleList(
            MCALayerPlus(self.c, self.c, ratio=8) for _ in range(n)
        )

    def forward(self, x):
        x = self.bn1(self.cv1(x))
        x = self.act1(x)
        a, b = x.chunk(2, 1)

        a = self.m[0](a) if len(self.m) > 0 else a
        b = self.m[0](b) if len(self.m) > 0 else b

        out = torch.cat([a, b], dim=1)
        return self.act2(self.bn2(self.cv2(out)))


class TopSemanticEnhancement(nn.Module):
    """
    Top-level semantic enhancement unit: MCALayer + C2PSA

    The native SPPF multi-scale pooling module at the top of the backbone is replaced by MCALayer,
    which is cascaded with C2PSA to form the top-level semantic enhancement unit.

    This provides higher-quality semantic guidance for the top-down fusion in the neck,
    improving the recall and localisation stability of small targets such as cracks and mold spots.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
    """

    def __init__(self, c1, c2):
        super(TopSemanticEnhancement, self).__init__()
        self.mca = MCALayer(c1, c1, ratio=8)
        self.c2psa = C2PSA(c1, c2, n=1)

    def forward(self, x):
        """
        Forward pass

        Args:
            x (torch.Tensor): input tensor [B, C, H, W]

        Returns:
            torch.Tensor: enhanced feature tensor [B, C, H, W]
        """
        x = self.mca(x)
        x = self.c2psa(x)
        return x


class TopSemanticEnhancementV2(nn.Module):
    """
    Top-level semantic enhancement unit V2 (enhanced)

    Uses the enhanced MCALayerPlus and C2PSA_V2,
    which further improves top-level semantic enhancement.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
    """

    def __init__(self, c1, c2):
        super(TopSemanticEnhancementV2, self).__init__()
        self.mca = MCALayerPlus(c1, c1, ratio=8)
        self.c2psa = C2PSA_V2(c1, c2, n=1)

    def forward(self, x):
        x = self.mca(x)
        x = self.c2psa(x)
        return x


def test_c2psa_module():
    """Smoke test for the C2PSA module."""
    print("=" * 60)
    print("testing the C2PSA (top-level semantic enhancement) module")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\ndevice: {device}")

    channels = 128
    batch_size = 2
    height = 32
    width = 32

    print("\ninput settings:")
    print(f"  - channels: {channels}")
    print(f"  - batch size: {batch_size}")
    print(f"  - feature-map size: {height}x{width}")

    x = torch.randn(batch_size, channels, height, width, device=device)

    print(f"\ninput tensor shape: {x.shape}")

    print("\n1. C2PSA module:")
    c2psa = C2PSA(channels, channels).to(device)
    out = c2psa(x)
    print(f"   output tensor shape: {out.shape}")
    param_count = sum(p.numel() for p in c2psa.parameters())
    print(f"   parameters: {param_count:,}")

    print("\n2. TopSemanticEnhancement module:")
    tse = TopSemanticEnhancement(channels, channels).to(device)
    out = tse(x)
    print(f"   output tensor shape: {out.shape}")
    param_count = sum(p.numel() for p in tse.parameters())
    print(f"   parameters: {param_count:,}")

    print("\n" + "=" * 60)
    print("C2PSA module test passed")
    print("=" * 60)

    return True


if __name__ == "__main__":
    test_c2psa_module()
