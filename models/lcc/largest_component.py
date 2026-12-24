"""Metrics and classical largest-component detector for the frozen VOC split."""

from dataclasses import dataclass
from time import perf_counter_ns

import cv2
import numpy as np
import pandas as pd

from pipelines_08 import pipeline_settings, pipelines, preprocess, repeats, warmups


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


def box_union(shape, boxes):
    region = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        region[y0:y1, x0:x1] = True
    return region


def box_iou(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    overlap = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    union = (x1 - x0) * (y1 - y0) + (u1 - u0) * (v1 - v0) - overlap
    return overlap / union if union else 0.0


def benchmark(rgb, settings):
    for _ in range(warmups):
        _, _, mask = preprocess(rgb, *settings)
        largest_component(mask)

    timings = []
    for _ in range(repeats):
        start = perf_counter_ns()
        _, _, mask = preprocess(rgb, *settings)
        after_preprocessing = perf_counter_ns()
        detection, count = largest_component(mask)
        end = perf_counter_ns()
        timings.append((after_preprocessing - start, end - after_preprocessing, end - start))
    return mask, detection, count, np.median(timings, axis=0) / 1_000_000


def score_image(sample):
    height, width = sample.rgb.shape[:2]
    region = box_union((height, width), sample.boxes)
    inside_area = int(region.sum())
    image_area = width * height
    outside_area = image_area - inside_area
    shared = {
        "image_id": sample.image_id, "source_folder": sample.source_folder,
        "recording_id": sample.recording, "width": width, "height": height,
        "image_area": image_area, "gt_box_count": len(sample.boxes),
        "gt_union_area_px": inside_area, "gt_area_pct": 100 * inside_area / image_area,
    }
    for variant in pipelines:
        settings = pipeline_settings(variant, min(width, height))
        mask, detection, count, latency = benchmark(sample.rgb, settings)
        fg = cv2.countNonZero(mask)
        inside = np.count_nonzero(mask[region])
        outside = fg - inside
        inside_density = 100 * inside / inside_area if inside_area else np.nan
        outside_density = 100 * outside / outside_area if outside_area else np.nan
        assert (detection is None) == (fg == 0)
        yield {
            **shared, "pipeline": variant,
            "foreground_pct": 100 * fg / image_area,
            "inside_density_pct": inside_density, "outside_density_pct": outside_density,
            "separation_pp": inside_density - outside_density,
            "component_count": count,
            "empty_mask": fg == 0, "empty_gt_region": inside == 0,
            "inside_foreground_px": inside, "outside_foreground_px": outside,
            "opening_kernel_px": settings[2].shape[0],
            "opening_iterations": settings[3],
            "preprocessing_ms": latency[0],
        }, {
            **shared, "pipeline": variant, "detected_at_zero_threshold": detection is not None,
            **dict(zip(("pred_xmin", "pred_ymin", "pred_xmax", "pred_ymax"),
                       detection.box if detection else (None,) * 4, strict=True)),
            "component_pixels": detection.pixels if detection else 0,
            "normalized_component_area": detection.normalized_area if detection else 0.0,
            "best_box_iou": max((box_iou(detection.box, b) for b in sample.boxes), default=0.0)
                            if detection else 0.0,
            "preprocessing_ms": latency[0], "detection_ms": latency[1],
            "complete_latency_ms": latency[2],
        }


def operating_metrics(frame, step):
    """A step of 1 corresponds to 0.1 percentage points of image area."""
    accepted = (frame.detected_at_zero_threshold.to_numpy() &
                (frame.component_pixels.to_numpy() * 1000 >= step * frame.image_area.to_numpy()))
    iou = np.where(accepted, frame.best_box_iou.to_numpy(), 0.0)
    tp = int(np.count_nonzero(accepted & (iou >= 0.50)))
    detections = int(accepted.sum())
    gt = int(frame.gt_box_count.sum())
    precision = tp / detections if detections else np.nan
    recall = tp / gt if gt else np.nan
    f1 = 2 * tp / (detections + gt) if detections + gt else np.nan
    return {
        "image_count": len(frame), "gt_box_count": gt, "detection_count": detections,
        "tp_at_050": tp, "fp_at_050": detections - tp, "fn_at_050": gt - tp,
        "mean_iou": float(iou.mean()), "median_iou": float(np.median(iou)),
        **{f"localization_recall_{level}": float((iou >= cutoff).mean())
           for level, cutoff in (("025", .25), ("050", .50), ("075", .75))},
        "detection_coverage": detections / len(frame),
        "precision_at_050": precision, "recall_at_050": recall, "f1_at_050": f1,
        "median_preprocessing_ms": frame.preprocessing_ms.median(),
        "median_detection_ms": frame.detection_ms.median(),
        "median_complete_latency_ms": frame.complete_latency_ms.median(),
    }


def threshold_sweep(predictions):
    return pd.DataFrame([
        {"pipeline": variant, "area_threshold_pct": step / 10, **operating_metrics(frame, step)}
        for variant, frame in predictions.groupby("pipeline", sort=False)
        for step in range(201)
    ])


def bootstrap_comparisons(joined, resamples=2000, seed=42):
    """Paired differences versus V0, with frame and known-recording estimands."""
    rng = np.random.default_rng(seed)
    records = []
    metrics = ("foreground_pct", "inside_density_pct", "outside_density_pct",
               "separation_pp", "component_count", "empty_mask", "empty_gt_region",
               "best_box_iou", "localized_050", "detected_at_zero_threshold",
               "complete_latency_ms")
    sources = joined.drop_duplicates("image_id").set_index("image_id").recording_id
    for metric in metrics:
        data = joined.pivot(index="image_id", columns="pipeline", values=metric).astype(float)
        delta = data.drop(columns="V0").subtract(data.V0, axis=0)
        known = delta.join(sources)
        known = known.loc[known.recording_id.ne("unknown")]
        groups = {"paired_image": delta, "paired_equal_recording": known.groupby("recording_id").mean()}
        for method, unit_table in groups.items():
            # All variants use the same draw of paired units within a metric.
            clean = unit_table.dropna()
            values = clean.to_numpy()
            if not len(values):
                continue
            draws = rng.integers(0, len(values), size=(resamples, len(values)))
            sample_means = values[draws].mean(axis=1)
            low, high = np.percentile(sample_means, (2.5, 97.5), axis=0)
            for i, variant in enumerate(clean.columns):
                records.append({
                    "scope": method, "metric": metric, "pipeline": variant, "reference": "V0",
                    "unit_count": len(values), "resamples": resamples, "seed": seed,
                    "mean_paired_difference": values[:, i].mean(),
                    "ci_95_low": low[i], "ci_95_high": high[i],
                })
    return pd.DataFrame.from_records(records)
