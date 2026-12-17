"""Revision 4, section 3.2. All transforms operate at native resolution."""
import cv2
import numpy as np


def stages(rgb, percentile=85):
    """Return named uint8 intermediates for one RGB image."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a uint8 RGB frame")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(16, 16)).apply(gray)
    cutoff = float(np.percentile(enhanced, percentile, method="linear"))
    _, threshold = cv2.threshold(enhanced, cutoff, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel, iterations=5)
    mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return dict(rgb=rgb, gray=gray, enhanced=enhanced, threshold=threshold,
                opened=opened, mask=mask)


def preprocess(rgb, percentile=85):
    return stages(rgb, percentile)["mask"]
