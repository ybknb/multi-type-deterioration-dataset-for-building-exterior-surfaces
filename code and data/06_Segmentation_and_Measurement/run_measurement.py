"""End-to-end measurement entry point: QR calibration + U-Net segmentation + post-processing + geometry (Sections 2.4-2.5).

Usage:
    python run_measurement.py --image photo.png --weights best_unet.pth
Output: JSON with kx/ky and the area / length / width of each region.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "06_Segmentation_and_Measurement"))

from unet_model import UNet
from qr_calibration import calibrate
from mask_postprocess import postprocess, planar_area, PLANAR_CLASSES, CRACK_CLASS, CLASS_NAMES
from crack_measurement import measure_crack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(args.image)

    # 1) QR calibration and perspective rectification
    kx, ky, _, rectified = calibrate(bgr)

    # 2) U-Net segmentation
    rgb = cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (args.size, args.size))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, num_classes=5).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
    with torch.no_grad():
        prob = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

    # 3) resize the probability map back to the rectified image
    h, w = rectified.shape[:2]
    prob = np.stack([cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) for p in prob])

    # 4) per-class measurement
    result = {
        "kx_mm_per_px": round(kx, 6),
        "ky_mm_per_px": round(ky, 6),
        "regions": [],
    }
    for cls in (CRACK_CLASS, *sorted(PLANAR_CLASSES)):
        binary, contours = postprocess(prob, cls)
        if int((binary > 0).sum()) == 0:
            continue
        if cls in PLANAR_CLASSES:
            result["regions"].append({
                "class": CLASS_NAMES[cls],
                "area_mm2": round(planar_area(binary, kx, ky), 2),
            })
        else:
            m = measure_crack(binary, contours, kx, ky)
            result["regions"].append({"class": CLASS_NAMES[cls], **m})

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
