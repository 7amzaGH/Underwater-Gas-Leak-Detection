"""Frozen experiment 08 preprocessing, extracted from its executed notebook."""

import cv2
import numpy as np

def percentile_threshold(gray, percentile):
    cutoff = float(np.percentile(gray, percentile, method="linear"))
    # Threshold the original uint8 grayscale with a strict greater-than test.
    _, mask = cv2.threshold(gray, cutoff, 255, cv2.THRESH_BINARY)
    return cutoff, mask

def nearest_odd(shortest, fraction):
    largest_odd = shortest if shortest % 2 else shortest - 1
    return min(largest_odd, max(3, 2 * int(shortest * fraction / 2) + 1))

pipelines = {
    "V0": (False, 85, None, 5),
    "V1": (True, 80, None, 5),
    "V2": (True, 80, 0.01, 1),
    "V3": (True, 80, 0.015, 1),
}
clahe_operator = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(16, 16))
closing_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
warmups, repeats = 2, 5

def preprocess(rgb, smooth, percentile, kernel, opening_iterations):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enhanced = clahe_operator.apply(gray)
    threshold_input = cv2.GaussianBlur(enhanced, (5, 5), sigmaX=0) if smooth else enhanced
    cutoff, input_mask = percentile_threshold(threshold_input, percentile)
    opened = cv2.morphologyEx(input_mask, cv2.MORPH_OPEN, kernel, iterations=opening_iterations)
    mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, closing_kernel, iterations=1)
    return cutoff, input_mask, mask

def pipeline_settings(variant, shortest):
    smooth, percentile, relative_width, iterations = pipelines[variant]
    width = 3 if relative_width is None else nearest_odd(shortest, relative_width)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, width))
    return smooth, percentile, kernel, iterations
