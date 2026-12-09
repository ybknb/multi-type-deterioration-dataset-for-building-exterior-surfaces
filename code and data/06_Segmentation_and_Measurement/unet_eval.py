"""U-Net evaluation (Section 2.3.1: PA / Precision / Recall / IoU / Dice, per class and averaged).

Usage: python unet_eval.py --data-root <dataset> --weights best_unet.pth
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from unet_model import UNet
from unet_train import SegDataset

CLASS_NAMES = ["background", "crack", "peeling", "water seepage", "mold spot"]


@torch.no_grad()
def evaluate(model, loader, num_classes, device):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)  # rows = ground truth, columns = prediction
    for img, mask in loader:
        pred = model(img.to(device)).argmax(1).cpu().numpy()
        gt = mask.numpy()
        for t, p in zip(gt.ravel(), pred.ravel()):
            cm[t, p] += 1

    rows = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        iou = tp / max(tp + fp + fn, 1)
        dice = 2 * tp / max(2 * tp + fp + fn, 1)
        pa = (tp + tn) / max(cm.sum(), 1)
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        rows.append([iou, dice, pa, recall, precision])

    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-classes", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, num_classes=args.num_classes).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    ds = SegDataset(args.data_root, "val", args.size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    m = evaluate(model, dl, args.num_classes, device)

    print(f"{'class':16s} {'IoU':>7s} {'Dice':>7s} {'PA':>7s} {'Recall':>7s} {'Precision':>9s}")
    for i, name in enumerate(CLASS_NAMES[:args.num_classes]):
        print(f"{name:16s} " + " ".join(f"{v * 100:6.2f}%" for v in m[i]))
    avg = m[1:].mean(0)  # as in the paper: mean over the defect classes, background excluded
    print(f"{'overall average':16s} " + " ".join(f"{v * 100:6.2f}%" for v in avg))


if __name__ == "__main__":
    main()
