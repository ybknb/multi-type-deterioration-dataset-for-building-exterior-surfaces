# -*- coding: utf-8 -*-
"""Train the final model from scratch (full-layer IIA + MCALayer + C2PSA, weighted loss optional).

Corresponding weights: 01_Model_and_Results/best.pt (epoch 251)
Training settings: 300 epochs, imgsz 640, batch 16, SGD, lr0 0.01, lrf 0.01,
          momentum 0.937, weight_decay 5e-4, patience 50, close_mosaic 10,
          pretrained False, seed 42, deterministic True, mosaic 0.

Usage:
    # final model (with the weighted loss; install hier_loss.py and loss.py from 04 first)
    python train_final.py --yaml ../01_Model_and_Results/4-1-4.yaml \
        --data ../05_Data/mydata.yaml --project runs --name final --loss 1

    # structural ablation (no weighted loss)
    python train_final.py ... --name struct --loss 0
"""
import argparse
import os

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
    ap.add_argument('--name', default='final', help='name of this run directory')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--loss', type=int, choices=[0, 1], default=1,
                    help='1 = weighted loss; 0 = native CIoU')
    args = ap.parse_args()

    os.environ['YOLO_HIER_LOSS'] = str(args.loss)
    if args.loss == 1:
        try:
            import ultralytics.utils.hier_loss  # noqa: F401
        except Exception as exc:
            raise SystemExit(
                'ultralytics.utils.hier_loss not found. Copy hier_loss.py from 04_Ablation_Weighted_Loss '
                'into ultralytics/utils/ and overwrite ultralytics/utils/loss.py with the loss.py from the same directory.'
            ) from exc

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
