# -*- coding: utf-8 -*-
"""Training that follows the Chinese paper:
1) complete structure: full-layer C3k2-IIA + MCALayer + C2PSA, no weighted loss
2) final model: complete structure + hierarchically weighted Focal-CIoU with Si

Usage:
    python train_chinese_full.py --run both
    python train_chinese_full.py --run loss --smoke
"""
import argparse
import os
import sys

sys.path.insert(0, r'F:\YOLOV11GAI\_tmp\stubs')
sys.path.insert(0, r'F:\YOLOV11GAI')

import numpy as np

if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

from ultralytics import YOLO

YAML = r'E:\jianzhubiaomianzhinengshibie-master\reviewer_materials_seed42\01_Model_and_Results\4-1-4.yaml'
DATA = r'G:\alldate\mydate.yaml'
PROJECT = r'E:\jianzhubiaomianzhinengshibie-master\_train_runs'


def train(name, use_loss, epochs=300, fraction=1.0):
    os.environ['YOLO_HIER_LOSS'] = '1' if use_loss else '0'
    print('===== %s | YOLO_HIER_LOSS=%s =====' % (name, os.environ['YOLO_HIER_LOSS']), flush=True)
    model = YOLO(YAML)
    model.train(
        data=DATA,
        epochs=epochs,
        fraction=fraction,
        imgsz=640,
        batch=16,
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
        amp=True,
        workers=0,
        cache='ram',
        device='0',
        project=PROJECT,
        name=name,
        exist_ok=False,
        save_period=10,
        plots=True,
        verbose=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', choices=['struct', 'loss', 'both'], default='both')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    epochs = 1 if args.smoke else 300
    fraction = 0.02 if args.smoke else 1.0
    suffix = '_smoke' if args.smoke else ''

    if args.run in ('struct', 'both'):
        train('ch_full_struct' + suffix, use_loss=False, epochs=epochs, fraction=fraction)
    if args.run in ('loss', 'both'):
        train('ch_full_loss' + suffix, use_loss=True, epochs=epochs, fraction=fraction)


if __name__ == '__main__':
    main()
