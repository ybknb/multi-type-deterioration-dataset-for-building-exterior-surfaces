"""U-Net semantic segmentation model (reproduced from Section 2.3 of the paper).

Structure: symmetric encoder-decoder, two 3x3 Conv + ReLU per stage;
five encoder stages (the first four downsample with 2x2 max pooling), the fifth being the bottleneck;
four 2x2 transposed-convolution upsamplings with skip concatenation;
a 1x1 convolution maps to five classes (background + crack / seepage / spalling / mold).
Input is 512x512 RGB.
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 Conv + ReLU (Section 2.3 of the paper)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


def _crop(tensor, ref):
    """Centre-crop the skip connection to the reference size (handles odd input sizes)."""
    _, _, h, w = ref.shape
    _, _, th, tw = tensor.shape
    dy = max((th - h) // 2, 0)
    dx = max((tw - w) // 2, 0)
    return tensor[:, :, dy:dy + h, dx:dx + w]


class UNet(nn.Module):
    """Five-stage symmetric U-Net with five output classes by default."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5, base: int = 64):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16

        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c5, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        self.out = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([_crop(self.up4(b), e4), e4], dim=1))
        d3 = self.dec3(torch.cat([_crop(self.up3(d4), e3), e3], dim=1))
        d2 = self.dec2(torch.cat([_crop(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([_crop(self.up1(d2), e1), e1], dim=1))
        return self.out(d1)


if __name__ == "__main__":
    model = UNet(in_channels=3, num_classes=5)
    y = model(torch.zeros(1, 3, 512, 512))
    print("output:", tuple(y.shape))  # (1, 5, 512, 512)
