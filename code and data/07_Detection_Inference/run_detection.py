# -*- coding: utf-8 -*-
"""Batch and single-image detection script.

Usage:
    python run_detection.py --source ../05_Data/val/images --weights ../01_Model_and_Results/best.pt
    python run_detection.py --source demo.jpg --weights ../01_Model_and_Results/best.pt --conf 0.25

Annotated images are written to runs/detect/predict/.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=str(here.parent / '01_Model_and_Results' / 'best.pt'))
    ap.add_argument('--source', required=True, help='image or directory')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.7)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    ap.add_argument('--project', default='runs/detect')
    ap.add_argument('--name', default='predict')
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
        device=args.device, save=True, project=args.project, name=args.name,
        exist_ok=True, verbose=False,
    )
    for r in results:
        n = 0 if r.boxes is None else len(r.boxes)
        print('%s: %d objects' % (Path(r.path).name, n))
    print('saved to', Path(args.project) / args.name)


if __name__ == '__main__':
    main()
