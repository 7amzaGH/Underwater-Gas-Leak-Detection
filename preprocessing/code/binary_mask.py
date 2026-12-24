"""Lightweight interfaces around the recovered frozen preprocessing pipeline.

The scientific implementation remains in :mod:`pipelines_08`.  This module
only handles image I/O, lossless mask writing and optional intermediate-stage
export for the manuscript pipeline (V0).
"""

from pathlib import Path

import cv2
import numpy as np

try:
    from .pipelines_08 import (
        clahe_operator,
        closing_kernel,
        percentile_threshold,
        pipeline_settings,
        preprocess,
    )
except ImportError:  # Direct execution through generate_masks.py
    from pipelines_08 import (
        clahe_operator,
        closing_kernel,
        percentile_threshold,
        pipeline_settings,
        preprocess,
    )


DEFAULT_VARIANT = "V0"


def read_rgb(path):
    """Read an image as RGB without changing its native dimensions."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise FileNotFoundError(f"Could not decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def generate_mask(rgb, variant=DEFAULT_VARIANT):
    """Return ``(cutoff, mask)`` using the recovered pipeline implementation."""
    shortest = min(rgb.shape[:2])
    smooth, percentile, kernel, iterations = pipeline_settings(variant, shortest)
    cutoff, _, mask = preprocess(rgb, smooth, percentile, kernel, iterations)
    return cutoff, mask


def generate_stages(rgb, variant=DEFAULT_VARIANT):
    """Return named intermediate arrays for a reproducible visualization."""
    shortest = min(rgb.shape[:2])
    smooth, percentile, kernel, iterations = pipeline_settings(variant, shortest)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enhanced = clahe_operator.apply(gray)
    threshold_input = cv2.GaussianBlur(enhanced, (5, 5), sigmaX=0) if smooth else enhanced
    cutoff, threshold = percentile_threshold(threshold_input, percentile)
    opened = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel, iterations=iterations)
    mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, closing_kernel, iterations=1)
    return {
        "gray": gray,
        "clahe": enhanced,
        "threshold_input": threshold_input,
        "threshold": threshold,
        "opened": opened,
        "mask": mask,
        "cutoff": cutoff,
    }


def save_mask(mask, path):
    """Save a binary uint8 mask as a lossless PNG and verify its pixel domain."""
    mask = np.asarray(mask, dtype=np.uint8)
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("Mask contains values outside the binary {0, 255} domain")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise OSError(f"Could not write mask: {path}")
    written = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if written is None or not np.array_equal(mask, written):
        raise IOError(f"Lossless mask verification failed: {path}")


def save_stages(stages, directory):
    """Write stage arrays as lossless PNG files and a small cutoff text file."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("gray", "clahe", "threshold_input", "threshold", "opened", "mask"):
        save_mask(stages[name], directory / f"{name}.png") if name in {"threshold", "opened", "mask"} else cv2.imwrite(
            str(directory / f"{name}.png"), stages[name], [cv2.IMWRITE_PNG_COMPRESSION, 9]
        )
    (directory / "cutoff.txt").write_text(f"{stages['cutoff']:.12g}\n", encoding="utf-8")
