#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
MCALayer multi-dimensional collaborative attention module
Channel and spatial attention recalibrate the features adaptively, strengthening deterioration and suppressing background clutter

Core module of the method.

Author: the authors of this package
Version: 1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MCALayer(nn.Module):
    """
    Multi-dimensional collaborative attention layer

    Channel and spatial attention recalibrate the features adaptively,
    strengthening deterioration and suppressing background clutter.

    Properties:
    1. channel attention: global channel statistics from average and maximum pooling
    2. spatial attention: spatial context from a 7x7 convolution
    3. fusion: the attention mechanisms work together

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
        ratio (int): channel reduction ratio, default 8
    """

    def __init__(self, c1, c2, ratio=8):
        super(MCALayer, self).__init__()
        c_ = c2 // ratio
        self.cv1 = nn.Conv2d(c1, c2, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        self.act1 = nn.SiLU()

        self.dwconv = nn.Conv2d(c2, c2, 3, 1, 1, groups=c2, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

        self.cv2 = nn.Conv2d(c2, c2, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c2, c2 // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(c2 // ratio, c2, bias=False),
            nn.Sigmoid()
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(c2, 1, 7, 1, 3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.bn_out = nn.BatchNorm2d(c2)

    def forward(self, x):
        """
        Forward pass

        Args:
            x (torch.Tensor): input tensor [B, C, H, W]

        Returns:
            torch.Tensor: enhanced feature tensor [B, C, H, W]
        """
        x = self.act1(self.bn1(self.cv1(x)))
        x = self.act2(self.bn2(self.dwconv(x)))
        x = self.bn3(self.cv2(x))

        b, c, _, _ = x.shape
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        channel_attn = (avg_out + max_out).view(b, c, 1, 1)
        x = x * channel_attn

        spatial_attn = self.spatial_attn(x)
        x = x * spatial_attn

        x = self.bn_out(x)
        return x


class MCALayerPlus(nn.Module):
    """
    Multi-dimensional collaborative attention module Plus (enhanced)

    Adds cross-channel interaction on top of MCALayer,
    which further improves the feature representation.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
        ratio (int): channel reduction ratio, default 8
    """

    def __init__(self, c1, c2, ratio=8):
        super(MCALayerPlus, self).__init__()
        c_ = c2 // ratio
        self.cv1 = nn.Conv2d(c1, c2, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        self.act1 = nn.SiLU()

        self.dwconv = nn.Conv2d(c2, c2, 3, 1, 1, groups=c2, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

        self.cv2 = nn.Conv2d(c2, c2, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c2, c2 // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(c2 // ratio, c2, bias=False),
            nn.Sigmoid()
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(c2, 1, 7, 1, 3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.cross_attn = nn.Sequential(
            nn.Conv2d(c2, c2, 1, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.Conv2d(c2, c2, 1, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.Sigmoid()
        )

        self.bn_out = nn.BatchNorm2d(c2)

    def forward(self, x):
        x = self.act1(self.bn1(self.cv1(x)))
        x = self.act2(self.bn2(self.dwconv(x)))
        x = self.bn3(self.cv2(x))

        b, c, _, _ = x.shape
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        channel_attn = (avg_out + max_out).view(b, c, 1, 1)
        x = x * channel_attn

        spatial_attn = self.spatial_attn(x)
        x = x * spatial_attn

        cross_attn = self.cross_attn(x)
        x = x * cross_attn

        x = self.bn_out(x)
        return x


class MCALayerV2(nn.Module):
    """
    Multi-dimensional collaborative attention module V2

    Uses depthwise separable convolution and learned attention weights on top of MCALayer,
    which further improves the detection of weak-texture targets.

    Args:
        c1 (int): number of input channels
        c2 (int): number of output channels
        ratio (int): channel reduction ratio, default 8
    """

    def __init__(self, c1, c2, ratio=8):
        super(MCALayerV2, self).__init__()
        c_ = c2 // ratio
        self.cv1 = nn.Conv2d(c1, c2, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        self.act1 = nn.SiLU()

        self.dwconv1 = nn.Conv2d(c2, c2, 3, 1, 1, groups=c2, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

        self.dwconv2 = nn.Conv2d(c2, c2, 5, 1, 2, groups=c2, bias=False)
        self.bn2_2 = nn.BatchNorm2d(c2)
        self.act2_2 = nn.SiLU()

        self.cv2 = nn.Conv2d(c2, c2, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c2, c2 // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(c2 // ratio, c2, bias=False),
            nn.Sigmoid()
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(c2, 1, 7, 1, 3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.bn_out = nn.BatchNorm2d(c2)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x = self.act1(self.bn1(self.cv1(x)))

        x1 = self.act2(self.bn2(self.dwconv1(x)))
        x2 = self.act2_2(self.bn2_2(self.dwconv2(x)))
        x = x1 + x2

        x = self.bn3(self.cv2(x))

        b, c, _, _ = x.shape
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        channel_attn = (avg_out + max_out).view(b, c, 1, 1)
        x = x * channel_attn

        spatial_attn = self.spatial_attn(x)
        x = x * spatial_attn

        x = self.bn_out(x)
        x = self.alpha * x + x
        return x


def test_mca_layer_module():
    """Smoke test for the MCALayer module."""
    print("=" * 60)
    print("testing the MCALayer (multi-dimensional collaborative attention) module")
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

    print("\n1. MCALayer module:")
    mca = MCALayer(channels, channels).to(device)
    out = mca(x)
    print(f"   output tensor shape: {out.shape}")
    param_count = sum(p.numel() for p in mca.parameters())
    print(f"   parameters: {param_count:,}")

    print("\n2. MCALayerPlus module:")
    mca_plus = MCALayerPlus(channels, channels).to(device)
    out_plus = mca_plus(x)
    print(f"   output tensor shape: {out_plus.shape}")
    param_count = sum(p.numel() for p in mca_plus.parameters())
    print(f"   parameters: {param_count:,}")

    print("\n" + "=" * 60)
    print("MCALayer module test passed")
    print("=" * 60)

    return True


if __name__ == "__main__":
    test_mca_layer_module()
