"""Recompute external metrics from versioned raw predictions without running a detector."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from metrics import (all_scored, classification, coco, invalid_summary, latency,
                     localization, localization_sweep, score_image, primary, temporal)
from predict import dump, read_export


def threshold_from(path, metadata):
    if path is None:
        return None
    provenance = json.loads(path.read_text(encoding="utf-8"))
    if (provenance.get("source") != "development" or not provenance.get("selection_rule")
            or provenance.get("source_groups_disjoint") is not True
            or provenance.get("model") != metadata["adapter"]["model"]
            or provenance.get("representation") != metadata["representation"]
            or provenance.get("checkpoint_sha256") != metadata["adapter"].get("checkpoint_sha256")
            or not provenance.get("calibration_manifest_sha256")
            or provenance["calibration_manifest_sha256"] == metadata["manifest_sha256"]):
        raise ValueError("Use a model-matched, development-only frozen threshold record")
    value = provenance["threshold"]
    if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("Operating threshold must be in (0, 1]")
    return provenance


def subset(records, threshold, coco_enabled):
    image = classification(records, threshold=threshold)
    det = coco(records) if coco_enabled else {}
    boxes = localization(records, threshold=threshold)["matching"]["0.5"] if threshold is not None else None
    return dict(images=image["images"], positives=image["positives"], negatives=image["negatives"],
                roc_auc=image["roc_auc"], average_precision=image["average_precision"],
                operating_point=image["operating_point"], ap50=det.get("ap50"),
                ap=det.get("ap"), object_recall50=boxes["recall"] if boxes else None)


def evaluate(metadata, images, batches, threshold_record=None, coco_enabled=True, jackknife=False):
    threshold = threshold_record["threshold"] if threshold_record else None
    actual = classification(images, threshold=threshold)
    alternate = classification(images, select=all_scored, threshold=threshold)
    box_sensitivity = localization(images, select=all_scored, threshold=threshold)
    groups = {g: [r for r in images if r["source_group"] == g]
              for g in sorted({r["source_group"] for r in images if r["source_group"] is not None})}
    per_group = {g: subset(rows, threshold, coco_enabled) for g, rows in groups.items()}
    macro = {}
    for key in ("roc_auc", "average_precision", "ap50", "object_recall50"):
        values = [g[key] for g in per_group.values() if g[key] is not None]
        if values:
            macro[key] = dict(mean=mean(values), groups=len(values))
    leave_out = {g: subset([r for r in images if r["source_group"] != g], threshold, coco_enabled)
                 for g in groups} if jackknife and len(groups) > 1 else {}
    temporal_summary = temporal(images, threshold) if images and all(r["frame_index"] is not None for r in images) else None
    rank_deltas = {k: alternate[k] - actual[k] if alternate[k] is not None and actual[k] is not None else None
                   for k in ("roc_auc", "average_precision")}
    return dict(run=metadata, frozen_threshold=threshold_record, classification=actual,
                coco=coco(images) if coco_enabled else None, localization=localization(images, threshold=threshold),
                localization_sweep=localization_sweep(images),
                invalid_predictions=invalid_summary(images),
                invalid_sensitivity=dict(classification=alternate, classification_delta=rank_deltas,
                                         localization_invalid_as_unmatched=box_sensitivity,
                                         localization_sweep=localization_sweep(images, all_scored)),
                latency=latency(batches), source_groups=per_group, source_group_macro=macro,
                leave_one_source_group_out=leave_out, temporal=temporal_summary)


def table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frozen-threshold", type=Path)
    parser.add_argument("--skip-coco", action="store_true", help="Diagnostics only when COCO is unavailable")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--leave-one-group-out", action="store_true")
    args = parser.parse_args()
    metadata, images, batches = read_export(args.predictions)
    if metadata["partial"] and not args.allow_partial:
        parser.error("Partial export requires --allow-partial")
    threshold = threshold_from(args.frozen_threshold, metadata)
    report = evaluate(metadata, images, batches, threshold, not args.skip_coco, args.leave_one_group_out)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(dump(report) + "\n", encoding="utf-8")
    table(args.output / "image_threshold_sweep.csv", report["classification"]["sweep"])
    table(args.output / "image_threshold_sweep_invalid_included.csv",
          report["invalid_sensitivity"]["classification"]["sweep"])
    table(args.output / "box_threshold_sweep.csv", report["localization_sweep"])
    table(args.output / "box_threshold_sweep_invalid_included.csv",
          report["invalid_sensitivity"]["localization_sweep"])
    table(args.output / "image_scores.csv",
          [dict(image_id=r["image_id"], positive=r["positive"], confidence=score_image(primary(r)),
                confidence_including_invalid=score_image(all_scored(r)), source_group=r["source_group"],
                recording_id=r["recording_id"], frame_index=r["frame_index"],
                timestamp_seconds=r["timestamp_seconds"]) for r in images])
    if report["temporal"]:
        table(args.output / "temporal.csv", report["temporal"]["timeline"])
    if not args.skip_plots:
        from plots import render
        render(report, args.output)


if __name__ == "__main__":
    main()
