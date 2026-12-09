# -*- coding: utf-8 -*-
"""Evaluate the seed42 weights on a given split and report overall and per-class metrics under the default protocol.

Usage:
    python eval_seed42.py --weights ../01_Model_and_Results/best.pt \
        --data ../05_Data/mydata.yaml
"""
import argparse

import numpy as np

if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--project', default='runs_eval')
    args = ap.parse_args()

    model = YOLO(args.weights)
    r = model.val(data=args.data, batch=args.batch, device=args.device,
                  workers=0, verbose=False, plots=False,
                  project=args.project, name='val')
    print('=== default validation protocol (conf=0.001, NMS IoU=0.7)===')
    print('overall  P=%.4f  R=%.4f  mAP50=%.4f  mAP50-95=%.4f'
          % (r.box.mp, r.box.mr, r.box.map50, r.box.map))
    print('%-12s %8s %8s' % ('class', 'AP50', 'AP50-95'))
    for i, ap50 in enumerate(r.box.ap50):
        print('%-12s %8.4f %8.4f' % (r.names[i], ap50, r.box.ap[i]))


if __name__ == '__main__':
    main()
