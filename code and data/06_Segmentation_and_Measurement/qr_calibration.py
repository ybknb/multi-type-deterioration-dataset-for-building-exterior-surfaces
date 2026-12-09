"""QR-code calibration (reproduced from Section 2.4 of the paper, Eqs. 15-16).

Pipeline: detect the four QR corners -> least-squares homography H (3x3) -> perspective rectification ->
      measure the pixel width and height of the rectified QR -> kx = S / w_px, ky = S / h_px
S = 40 mm, the physical side length of the printed square QR code.
"""
import cv2
import numpy as np

QR_SIDE_MM = 40.0


def order_corners(pts):
    """Order four arbitrary points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], dtype=np.float32)


def detect_qr(img):
    """Return the four QR corners (4,2), ordered TL/TR/BR/BL."""
    detector = cv2.QRCodeDetector()
    ok, pts = detector.detect(img)
    if not ok or pts is None:
        raise RuntimeError("no QR code detected; make sure the calibration target is fully visible")
    return order_corners(pts)


def calibrate(img, side_mm=QR_SIDE_MM):
    """Calibrate one image.

    Returns:
        kx, ky   : horizontal / vertical scale (mm/px)
        H        : 3x3 homography
        rectified: the whole image after perspective rectification
    """
    src = detect_qr(img)
    side_px = float(np.mean([
        np.linalg.norm(src[0] - src[1]),
        np.linalg.norm(src[1] - src[2]),
        np.linalg.norm(src[2] - src[3]),
        np.linalg.norm(src[3] - src[0]),
    ]))
    dst = np.array([[0, 0], [side_px, 0], [side_px, side_px], [0, side_px]], np.float32)

    # 3x3 homography from the four points by least squares (DLT)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC)

    h, w = img.shape[:2]
    rectified = cv2.warpPerspective(img, H, (w, h))

    warped = cv2.perspectiveTransform(src.reshape(1, -1, 2), H).reshape(4, 2)
    x0, y0 = warped.min(axis=0)
    x1, y1 = warped.max(axis=0)
    w_px = max(float(x1 - x0), 1e-6)
    h_px = max(float(y1 - y0), 1e-6)

    kx = side_mm / w_px  # Eq. (15)
    ky = side_mm / h_px  # Eq. (16)
    return kx, ky, H, rectified


if __name__ == "__main__":
    import sys
    img = cv2.imread(sys.argv[1])
    kx, ky, H, rect = calibrate(img)
    print("kx = %.6f mm/px" % kx)
    print("ky = %.6f mm/px" % ky)
    print("H =\n", np.round(H, 6))
    cv2.imwrite("rectified.png", rect)
