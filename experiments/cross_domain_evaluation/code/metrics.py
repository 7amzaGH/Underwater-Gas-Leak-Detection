"""Common image classification, box scoring, COCO and temporal metrics."""
from collections import Counter
from contextlib import redirect_stdout
import io
import math
from statistics import mean, median, quantiles

from datasets import valid_box


def score_valid(detection):
    s = detection["score"]
    return isinstance(s, (int, float)) and math.isfinite(s) and 0 <= s <= 1


def primary(record):
    return [d for d in record["predictions"] if score_valid(d) and
            valid_box(d["box"], record["width"], record["height"])]


def all_scored(record):
    return [d for d in record["predictions"] if score_valid(d)]


def ratio(value, total):
    return value / total if total else None


def operating(tp, fp, tn, fn):
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, sensitivity=sensitivity, specificity=specificity,
                precision=ratio(tp, tp + fp), f1=ratio(2 * tp, 2 * tp + fp + fn),
                accuracy=ratio(tp + tn, tp + fp + tn + fn),
                balanced_accuracy=(sensitivity + specificity) / 2
                if sensitivity is not None and specificity is not None else None)


def score_image(detections):
    return max((d["score"] for d in detections), default=0.0)


def classification(records, select=primary, threshold=None):
    pairs = [(score_image(select(r)), r["positive"]) for r in records]
    counts = {}
    for score, label in pairs:
        group = counts.setdefault(score, [0, 0])
        group[int(not label)] += 1
    p = sum(label for _, label in pairs)
    n = len(pairs) - p
    tp = fp = 0
    roc = ap = 0.0
    sweep = [dict(threshold=None, endpoint="all_negative", **operating(0, 0, n, p))]
    lowest = min(counts, default=None)
    for score, (pos, neg) in sorted(counts.items(), reverse=True):
        roc += neg * (tp + pos / 2)
        tp += pos
        fp += neg
        if p:
            ap += (pos / p) * tp / (tp + fp)
        sweep.append(dict(threshold=score, endpoint="all_positive" if score == lowest else None,
                          **operating(tp, fp, n - fp, p - tp)))
    point = None
    if threshold is not None:
        tp = sum(y and s >= threshold for s, y in pairs)
        fp = sum(not y and s >= threshold for s, y in pairs)
        point = dict(threshold=threshold, **operating(tp, fp, n - fp, p - tp))
    return dict(images=len(records), positives=p, negatives=n, prevalence=ratio(p, len(records)),
                roc_auc=ratio(roc, p * n), average_precision=ap if p else None,
                operating_point=point, sweep=sweep)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def overlaps(record, detection):
    box = detection["box"]
    valid = valid_box(box, record["width"], record["height"])
    return [iou(box, gt) if valid else 0.0 for gt in record["ground_truth"]]


def localization(records, select=primary, threshold=None):
    results = {}
    for level in (0.5, 0.75):
        tp = fp = fn = 0
        best = []
        for r in records:
            grid = [overlaps(r, d) for d in sorted(select(r), key=lambda d: -d["score"])
                    if threshold is None or d["score"] >= threshold]
            remaining = set(range(len(r["ground_truth"])))
            best.extend(max((row[i] for row in grid), default=0) for i in sorted(remaining))
            for row in grid:
                candidates = [(row[i], -i) for i in remaining if row[i] >= level]
                if candidates:
                    _, neg_index = max(candidates)
                    remaining.remove(-neg_index)
                    tp += 1
                else:
                    fp += 1
            fn += len(remaining)
        results[str(level)] = dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp + fp),
                                   recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                                   mean_best_iou=mean(best) if best else None,
                                   median_best_iou=median(best) if best else None)
    return dict(threshold=threshold, matching=results)


def localization_sweep(records, select=primary):
    """Score each detection once, then accumulate object counts at score ties."""
    events = {}
    total = sum(len(r["ground_truth"]) for r in records)
    for r in records:
        remaining = {level: set(range(len(r["ground_truth"]))) for level in (0.5, 0.75)}
        for detection in sorted(select(r), key=lambda d: -d["score"]):
            row = overlaps(r, detection)
            tally = events.setdefault(detection["score"], [0, 0, 0])
            tally[0] += 1
            for idx, (level, unmatched) in enumerate(remaining.items(), start=1):
                matches = [(row[i], -i) for i in unmatched if row[i] >= level]
                if matches:
                    unmatched.remove(-max(matches)[1])
                    tally[idx] += 1
    count = tp50 = tp75 = 0
    points = []
    for threshold, (preds, m50, m75) in sorted(events.items(), reverse=True):
        count += preds
        tp50 += m50
        tp75 += m75
        points.append(dict(threshold=threshold, precision_50=ratio(tp50, count),
                           recall_50=ratio(tp50, total), recall_75=ratio(tp75, total),
                           f1_50=ratio(2 * tp50, count + total)))
    return points


def coco(records):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    def xywh(b):
        return [b[0], b[1], b[2] - b[0], b[3] - b[1]]

    images, annotations, predictions = [], [], []
    categories = [{"id": 1, "name": "leak"}]
    for image_id, r in enumerate(records, 1):
        images.append(dict(id=image_id, width=r["width"], height=r["height"]))
        for box in r["ground_truth"]:
            b = xywh(box)
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=1,
                                    bbox=b, area=b[2] * b[3], iscrowd=0))
        predictions.extend(dict(image_id=image_id, category_id=1, bbox=xywh(d["box"]), score=d["score"])
                           for d in primary(r))
    names = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large",
             "ar1", "ar10", "ar100", "ar_small", "ar_medium", "ar_large")
    truth, result = COCO(), COCO()
    truth.dataset = dict(images=images, categories=categories, annotations=annotations, info={})
    # Construct empty results directly because COCO.loadRes expects at least one detection.
    result.dataset = dict(images=images, categories=categories, annotations=[
        dict(d, id=i, area=d["bbox"][2] * d["bbox"][3], iscrowd=0)
        for i, d in enumerate(predictions, 1)])
    with redirect_stdout(io.StringIO()):
        truth.createIndex()
        result.createIndex()
        evaluator = COCOeval(truth, result, "bbox")
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    metrics = {k: float(v) if v >= 0 else None for k, v in zip(names, evaluator.stats)}
    areas = [a["area"] for a in annotations]
    metrics["gt_area_support"] = dict(small=sum(a <= 32**2 for a in areas),
                                      medium=sum(32**2 <= a <= 96**2 for a in areas),
                                      large=sum(a >= 96**2 for a in areas))
    return metrics


def invalid_summary(records):
    bad, bad_scores, affected, invalid_only = 0, 0, 0, 0
    raw = sum(len(r["predictions"]) for r in records)
    for r in records:
        invalid_count = sum(not valid_box(d["box"], r["width"], r["height"]) for d in r["predictions"])
        bad += invalid_count
        bad_scores += sum(not score_valid(d) for d in r["predictions"])
        affected += bool(invalid_count)
        invalid_only += bool(all_scored(r)) and not primary(r)
    return dict(raw_predictions=raw, invalid_geometry=bad, invalid_geometry_fraction=ratio(bad, raw),
                affected_images=affected, invalid_only_images=invalid_only, invalid_scores=bad_scores)


def runs(flags):
    spans = []
    start = None
    for index, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = index
        if not flag and start is not None:
            spans.append((start, index))
            start = None
    return spans


def temporal(records, threshold, fps=25):
    ordered = sorted(records, key=lambda r: r["frame_index"])
    scores = [score_image(primary(r)) for r in ordered]
    truth = [r["positive"] for r in ordered]
    best_iou = [max((max(overlaps(r, d), default=0) for d in primary(r)), default=0) for r in ordered]
    events = runs(truth)
    summary = dict(recording_id=ordered[0]["recording_id"], fps=fps,
                   timeline=[dict(frame_index=r["frame_index"], timestamp_seconds=r["timestamp_seconds"],
                                  positive=r["positive"], confidence=s, best_iou=b)
                             for r, s, b in zip(ordered, scores, best_iou)],
                   ground_truth_events=[dict(start_frame=ordered[a]["frame_index"], end_frame=ordered[b-1]["frame_index"])
                                        for a, b in events],
                   operating_point=None)
    if threshold is None:
        return summary
    alarms = [s >= threshold for s in scores]
    localized = [any(d["score"] >= threshold and max(overlaps(r, d), default=0) >= 0.5 for d in primary(r))
                 for r in ordered]
    false_alarms = runs([a and not y for a, y in zip(alarms, truth)])
    point = dict(threshold=threshold, false_alarm_runs=len(false_alarms),
                 false_alarm_duration_s=sum(b - a for a, b in false_alarms) / fps, events=[])
    for start, stop in events:
        first = next((i for i in range(start, stop) if alarms[i]), None)
        loc = next((i for i in range(start, stop) if localized[i]), None)
        point["events"].append(dict(start_frame=ordered[start]["frame_index"],
                                    end_frame=ordered[stop-1]["frame_index"], missed=first is None,
                                    detection_delay_s=(first-start)/fps if first is not None else None,
                                    localization_delay_s=(loc-start)/fps if loc is not None else None,
                                    longest_missed_s=max((b-a for a,b in runs([not a for a in alarms[start:stop]])),
                                                         default=0)/fps))
    summary["operating_point"] = point
    return summary


def latency(batches):
    stats = {}
    for key in ("preprocess_ms", "inference_ms", "postprocess_ms", "end_to_end_ms"):
        values = [b[key] for b in batches if key in b]
        if values:
            p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
            stats[key] = dict(n_batches=len(values), median=median(values), p95=p95)
    total = sum(b["end_to_end_ms"] for b in batches)
    stats["images_per_second"] = ratio(1000 * sum(b["images"] for b in batches), total)
    stats["batch_sizes"] = dict(Counter(b["images"] for b in batches))
    return stats

