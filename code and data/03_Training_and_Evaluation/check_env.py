# -*- coding: utf-8 -*-
"""Registration check and structure self-test: verify that 4-1-4 builds and that all eight C3k2 blocks contain IIA.

Usage:
    python check_env.py --yaml ../01_Model_and_Results/4-1-4.yaml
"""
import argparse

import numpy as np

if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

import torch
from ultralytics import YOLO
from ultralytics.nn.modules.IIA import Bottleneck_IIA

EXPECTED_PARAMS = 2539135


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yaml', required=True)
    args = ap.parse_args()

    print('torch      :', torch.__version__)
    print('cuda avail :', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('gpu        :', torch.cuda.get_device_name(0))

    model = YOLO(args.yaml)
    n = sum(p.numel() for p in model.model.parameters())
    layers = model.model.model
    print('params     :', n)
    print('layers     :', len(layers))
    print('layer 9    :', type(layers[9]).__name__)
    print('layer 10   :', type(layers[10]).__name__)
    print('classes    :', model.names)

    iia_layers = [i for i, layer in enumerate(layers) if type(layer).__name__ == 'C3k2_IIA']
    missing = [
        i for i in iia_layers
        if not any(isinstance(m, Bottleneck_IIA) for m in layers[i].modules())
    ]
    print('C3k2_IIA   :', iia_layers)
    print('missing IIA:', missing)

    ok = (n == EXPECTED_PARAMS
          and type(layers[9]).__name__ == 'MCALayer'
          and type(layers[10]).__name__ == 'C2PSA'
          and len(iia_layers) == 8
          and not missing)
    print('CHECK      :', 'OK' if ok else 'FAILED (register the modules as described in 02_Model_Code/integration_guide.md)')
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
