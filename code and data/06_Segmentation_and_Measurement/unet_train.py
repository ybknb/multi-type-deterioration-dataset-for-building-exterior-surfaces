"""U-Net training script (settings follow Table 2 of the paper).

200 epochs / batch 4 / Adam lr 2e-4 -> 1e-5 (cosine) /
loss = 0.7*Dice + 0.3*CrossEntropy / 512x512 / 5 classes /
seed 42 + deterministic / gradient norm clipping 1.0

Dataset layout:
    <data_root>/images/train/*.png
    <data_root>/masks/train/*.png   (grayscale labels, 0 background, 1 crack, 2 spalling, 3 seepage, 4 mold)
    <data_root>/images/val/*.png
    <data_root>/masks/val/*.png
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from unet_model import UNet


class SegDataset(Dataset):
    def __init__(self, root: str, split: str, size: int = 512):
        image_dir = os.path.join(root, "images", split)
        mask_dir = os.path.join(root, "masks", split)
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.names = sorted(n for n in os.listdir(image_dir) if n.lower().endswith(exts))
        self.image_dir, self.mask_dir, self.size = image_dir, mask_dir, size
        self.img_tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
        ])
        self.mask_tf = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img = Image.open(os.path.join(self.image_dir, name)).convert("RGB")
        mask_name = os.path.splitext(name)[0] + ".png"
        mask = Image.open(os.path.join(self.mask_dir, mask_name)).convert("L")
        mask = torch.from_numpy((self.mask_tf(mask).squeeze(0).numpy() > 0.5).astype(np.int64))
        return self.img_tf(img), mask.long()


class DiceLoss(nn.Module):
    """Multi-class Dice loss, averaged over classes."""

    def __init__(self, num_classes: int = 5, eps: float = 1e-6):
        super().__init__()
        self.num_classes, self.eps = num_classes, eps

    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        onehot = torch.nn.functional.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        union = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.eps) / (union + self.eps)
        return 1 - dice.mean()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--num-classes", type=int, default=5)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="best_unet.pth")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = SegDataset(args.data_root, "train", args.size)
    val_ds = SegDataset(args.data_root, "val", args.size)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=4, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    model = UNet(in_channels=3, num_classes=args.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr)
    dice_loss = DiceLoss(args.num_classes)
    ce_loss = nn.CrossEntropyLoss()

    best_iou, bad_epochs = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for img, mask in train_dl:
            img, mask = img.to(device), mask.to(device)
            logits = model(img)
            loss = 0.7 * dice_loss(logits, mask) + 0.3 * ce_loss(logits, mask)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        # validation mIoU
        model.eval()
        inter = np.zeros(args.num_classes)
        union = np.zeros(args.num_classes)
        with torch.no_grad():
            for img, mask in val_dl:
                pred = model(img.to(device)).argmax(1).cpu().numpy()
                gt = mask.numpy()
                for c in range(args.num_classes):
                    inter[c] += np.logical_and(pred == c, gt == c).sum()
                    union[c] += np.logical_or(pred == c, gt == c).sum()
        miou = float(np.mean((inter + 1e-6) / (union + 1e-6)))
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch:3d}  lr {lr_now:.2e}  val mIoU {miou:.4f}")

        if miou > best_iou:
            best_iou, bad_epochs = miou, 0
            torch.save(model.state_dict(), args.out)
            print(f"  -> saved {args.out} (mIoU {best_iou:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break


if __name__ == "__main__":
    main()
