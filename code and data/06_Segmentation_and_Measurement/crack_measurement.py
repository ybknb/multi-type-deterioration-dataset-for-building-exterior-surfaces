"""Crack geometry measurement (reproduced from Section 2.5.2 / Algorithm 3 of the paper).

Length: Zhang-Suen thinning gives a one-pixel skeleton, and the distances between 8-neighbours are summed (Eq. 18,
      horizontal increments scaled by kx, vertical increments by ky).
Width: for every contour point the nearest skeleton point is found, the offset is computed and doubled (one side -> full width),
      which gives a local width series whose mean and maximum are reported (Eq. 19).
"""
import numpy as np
from scipy.spatial import cKDTree


def zhang_suen(binary):
    """Zhang-Suen thinning; returns a boolean one-pixel skeleton."""
    img = (np.asarray(binary) > 0).astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1, mode="constant")
            p2 = p[:-2, 1:-1]
            p3 = p[:-2, 2:]
            p4 = p[1:-1, 2:]
            p5 = p[2:, 2:]
            p6 = p[2:, 1:-1]
            p7 = p[2:, :-2]
            p8 = p[1:-1, :-2]
            p9 = p[:-2, :-2]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = sum((((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8))
                              for i in range(8))

            base = (img == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
            if step == 0:
                cond = base & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = base & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)

            if cond.any():
                img[cond] = 0
                changed = True
    return img.astype(bool)


def skeleton_length(skeleton, kx, ky):
    """Eq. (18): accumulate the physical length (mm) of consecutive skeleton edges."""
    pts = np.argwhere(skeleton)
    if len(pts) < 2:
        return 0.0
    point_set = set(map(tuple, pts))
    visited = set()
    total = 0.0
    for y, x in pts:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neighbor = (y + dy, x + dx)
                if neighbor not in point_set:
                    continue
                edge = tuple(sorted([(y, x), neighbor]))
                if edge in visited:
                    continue
                visited.add(edge)
                total += float(np.hypot(dx * kx, dy * ky))
    return total


def local_widths(skeleton, contour, kx, ky):
    """Local full-width series (mm) for one contour."""
    sk_pts = np.argwhere(skeleton)                       # (N, 2) -> y, x
    ct_pts = np.asarray(contour).reshape(-1, 2)[:, ::-1]  # (M, 2) -> y, x
    if len(sk_pts) == 0 or len(ct_pts) == 0:
        return np.array([0.0])

    tree = cKDTree(sk_pts)
    _, idx = tree.query(ct_pts, k=1)
    nearest = sk_pts[idx]
    dy = (ct_pts[:, 0] - nearest[:, 0]) * ky
    dx = (ct_pts[:, 1] - nearest[:, 1]) * kx
    return 2.0 * np.hypot(dx, dy)  # one side x 2


def measure_crack(binary, contours, kx, ky):
    """Return {length_mm, width_mean_mm, width_max_mm}."""
    skeleton = zhang_suen(binary)
    length = skeleton_length(skeleton, kx, ky)

    widths = np.concatenate([local_widths(skeleton, c, kx, ky) for c in contours]) \
        if contours else np.array([0.0])
    widths = widths[widths > 0]

    return {
        "length_mm": round(float(length), 2),
        "width_mean_mm": round(float(widths.mean()) if len(widths) else 0.0, 3),
        "width_max_mm": round(float(widths.max()) if len(widths) else 0.0, 3),
    }
