"""Metrics and classical largest-component detector for the frozen VOC split."""

from dataclasses import dataclass


import cv2
import numpy as np
@dataclass(frozen=True)
class Detection:
    box: tuple
    pixels: int
    normalized_area: float


def largest_component(mask, area_threshold=0.0):
    """Return the largest 8-connected foreground component, or no detection."""
    label_count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    component_count = label_count - 1
    if component_count == 0:
        return None, 0
    # np.argmax gives the first OpenCV label when components tie in area.
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, pixels = map(int, stats[best])
    area = pixels / mask.size
    if area < area_threshold:
        return None, component_count
    return Detection((x, y, x + width, y + height), pixels, area), component_count
