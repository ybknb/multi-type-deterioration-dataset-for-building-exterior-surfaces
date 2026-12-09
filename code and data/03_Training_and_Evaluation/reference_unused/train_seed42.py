# -*- coding: utf-8 -*-
"""Train 4-1-4 (C3k2-IIA + MCALayer + C2PSA) from scratch, following Table 2 of the paper.

Corresponding weights: 414_seed42_scratch2 / best.pt (epoch 294)
Paper settings: epochs 300, imgsz 640, batch 16, SGD, lr0 0.01, lrf 0.01,
          momentum 0.937, weight_decay 5e-4, patience 50, close_mosaic 10,
          pretrained False, seed 42, deterministic True.

Usage:
    python train_seed42.py --yaml ../01_Model_and_Results/4-1-4.yaml \
        --data ../05_Data/mydata.yaml --project runs --name seed42
"""
import argparse

import numpy as np

# NumPy >= 2.0 removed np.trapz, which ultralytics.utils.metrics still calls
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yaml', required=True, help='network yaml (4-1-4.yaml)')
    ap.add_argument('--data', required=True, help='dataset yaml (mydata.yaml)')
    ap.add_argument('--project', default='runs', help='output root directory')
    ap.add_argument('--name', default='seed42', help='name of this run directory')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=0)
    args = ap.parse_args()

    model = YOLO(args.yaml)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        scale=0.5,
        patience=50,
        mosaic=0.0,
        close_mosaic=10,
        cos_lr=False,
        seed=42,
        deterministic=True,
        pretrained=False,
        device=args.device,
        workers=args.workers,
        cache='ram',
        save_period=10,
        amp=True,
        plots=True,
        project=args.project,
        name=args.name,
    )


if __name__ == '__main__':
    main()
