"""Segmentation-mask post-processing (reproduced from Section 2.5 / Algorithm 3 of the paper).

Steps: argmax to a single-channel class map (0-4) -> class mask + fixed threshold tau=0.5 ->
      3x3 elliptical opening (remove isolated noise) -> closing (bridge small breaks) ->
      external contours only, all contour points kept, no area filtering.
"""
import cv2
import numpy as np

TAU = 0.5
KERNEL_SIZE = 3

# segmentation labels: 0 background, 1 crack, 2 spalling, 3 seepage, 4 mold
CRACK_CLASS = 1
PLANAR_CLASSES = {2, 3, 4}
CLASS_NAMES = {0: "background", 1: "crack", 2: "peeling", 3: "water seepage", 4: "mold spot"}


def postprocess(prob, class_id, tau=TAU, ksize=KERNEL_SIZE):
    """prob: softmax probability map of shape (C, H, W).

    Returns (binary_mask, contours).
    """
    prob = np.asarray(prob)
    if prob.ndim != 3:
        raise ValueError("prob must have shape (C, H, W)")

    cls_map = prob.argmax(axis=0)
    binary = ((cls_map == class_id) & (prob[class_id] >= tau)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)   # remove isolated noise
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)  # bridge small breaks

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return binary, contours


def planar_area(binary, kx, ky):
    """Area of a planar class, S = N_px * kx * ky, Eq. (17)."""
    n_px = int((binary > 0).sum())
    return float(n_px * kx * ky)


if __name__ == "__main__":
    fake = np.zeros((5, 8, 8), np.float32)
    fake[2] = 0.9  # pretend that class 2 (spalling) has a high probability
    b, c = postprocess(fake, 2)
    print("foreground px:", int((b > 0).sum()), "contours:", len(c))
