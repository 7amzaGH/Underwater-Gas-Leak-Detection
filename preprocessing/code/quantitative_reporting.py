"""Summaries and figures for the quantitative validation experiment."""

import json

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from pipelines_08 import pipeline_settings, pipelines, preprocess
from quantitative_evaluation import bootstrap_comparisons, largest_component, operating_metrics, threshold_sweep


COLORS = dict(zip(pipelines, ("#234a78", "#aa492d", "#328174", "#85549c"), strict=True))
PERCENTILES = (1 / 3, 2 / 3)


def paired_data(preprocessing, predictions):
    keys = ["image_id", "pipeline"]
    extra = ["detected_at_zero_threshold", "component_pixels", "best_box_iou",
             "detection_ms", "complete_latency_ms"]
    merged = preprocessing.merge(predictions[keys + extra], on=keys, validate="one_to_one")
    merged["localized_050"] = merged.best_box_iou.ge(0.50)
    return merged


def mask_summary(frame):
    return {
        "mean_foreground_pct": frame.foreground_pct.mean(),
        "median_foreground_pct": frame.foreground_pct.median(),
        "mean_inside_density_pct": frame.inside_density_pct.mean(),
        "mean_outside_density_pct": frame.outside_density_pct.mean(),
        "mean_separation_pp": frame.separation_pp.mean(),
        "median_separation_pp": frame.separation_pp.median(),
        "median_component_count": frame.component_count.median(),
        "empty_mask_count": int(frame.empty_mask.sum()),
        "empty_mask_rate": frame.empty_mask.mean(),
        "empty_gt_region_count": int(frame.empty_gt_region.sum()),
        "empty_gt_region_rate": frame.empty_gt_region.mean(),
    }


def strata_table(frame, column):
    return pd.DataFrame([
        {column: key, "pipeline": variant, "area_threshold_pct": 0.0,
         **operating_metrics(group, 0), **mask_summary(group)}
        for (key, variant), group in frame.groupby([column, "pipeline"], sort=False, observed=True)
    ])


def save_plot(fig, output, name):
    fig.savefig(output / name, dpi=200)
    plt.close(fig)


def plot_sweep(sweep, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for axis, level, label in zip(axes, ("025", "050", "075"), ("0.25", "0.50", "0.75"), strict=True):
        for variant, group in sweep.groupby("pipeline", sort=False):
            axis.plot(group.area_threshold_pct, group[f"localization_recall_{level}"],
                      color=COLORS[variant], label=variant)
        axis.set(title=f"IoU ≥ {label}", xlabel="Minimum component area (% of image)", xlim=(0, 20), ylim=(0, 1.02))
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Image-level localization recall")
    axes[-1].legend(title="Pipeline")
    save_plot(fig, output, "area_threshold_localization_recall.png")


def plot_density(merged, output):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharex=True, sharey=True, layout="constrained")
    for axis, (variant, group) in zip(axes, merged.groupby("pipeline", sort=False), strict=True):
        axis.plot([0, 100], [0, 100], color="#606060", linewidth=1)
        axis.scatter(group.outside_density_pct, group.inside_density_pct, color=COLORS[variant],
                     alpha=.23, s=10, edgecolors="none")
        axis.set(title=variant, xlabel="Outside-box density (%)", xlim=(-1, 100), ylim=(-1, 100))
    axes[0].set_ylabel("Inside-box density (%)")
    save_plot(fig, output, "inside_outside_density.png")


def plot_iou(predictions, output):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for variant, group in predictions.groupby("pipeline", sort=False):
        values = np.sort(group.best_box_iou.to_numpy())
        ax.step(np.r_[0, values, 1], np.r_[0, np.arange(1, len(values) + 1) / len(values), 1],
                where="post", color=COLORS[variant], label=variant)
    ax.set(xlabel="Bounding-box IoU, with missed detections at zero",
           ylabel="Fraction of images at or below IoU", xlim=(0, 1), ylim=(0, 1.02),
           title="IoU distribution at 0% minimum component area")
    ax.grid(alpha=.2)
    ax.legend(title="Pipeline")
    save_plot(fig, output, "iou_distribution.png")


def plot_strata(by_size, by_recording, output):
    order = ["small", "medium", "large"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout="constrained")
    for axis, metric, title in zip(axes, ("mean_iou", "localization_recall_050"),
                                   ("Mean IoU", "Localization recall at IoU ≥ 0.50"), strict=True):
        for variant in pipelines:
            group = by_size.loc[by_size.pipeline.eq(variant)].set_index("gt_size_bin").reindex(order)
            axis.plot(order, group[metric], marker="o", color=COLORS[variant], label=variant)
        axis.set(title=title, xlabel="Ground-truth box size", ylim=(0, 1.02))
        axis.grid(alpha=.2)
    axes[-1].legend()
    save_plot(fig, output, "performance_by_box_size.png")

    names = (by_recording.drop_duplicates("recording_id")
             .sort_values(["image_count", "recording_id"], ascending=[False, True]))
    labels = [f"{r.recording_id} (n={r.image_count})" for r in names.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("mean_iou", "localization_recall_050"),
                                ("Mean IoU", "Localization recall at IoU ≥ 0.50"), strict=True):
        for offset, variant in zip((-.21, -.07, .07, .21), pipelines, strict=True):
            values = by_recording.loc[by_recording.pipeline.eq(variant)].set_index("recording_id")
            ax.scatter(values.loc[names.recording_id, metric], np.arange(len(labels)) + offset,
                       color=COLORS[variant], label=variant, s=22)
        ax.set(title=title, xlim=(-.02, 1.02), ylim=(len(labels) - .5, -.5))
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(np.arange(len(labels)), labels)
    axes[-1].legend(loc="lower right")
    save_plot(fig, output, "performance_by_recording.png")


def representative_cases(predictions, dataset, output):
    cases = []
    fig, axes = plt.subplots(4, 4, figsize=(15, 10.5), layout="constrained")
    for row_index, (variant, frame) in enumerate(predictions.groupby("pipeline", sort=False)):
        successes = frame.loc[frame.best_box_iou.ge(.50)]
        failures = frame.loc[frame.best_box_iou.lt(.50)]
        for case_index, (label, group) in enumerate((("Success", successes), ("Failure", failures))):
            rgb_ax, mask_ax = axes[row_index, case_index * 2:case_index * 2 + 2]
            for axis in (rgb_ax, mask_ax):
                axis.set_axis_off()
            if group.empty:
                rgb_ax.set_title(f"{variant} · No {label.lower()} cases")
                continue
            # A case near the group's median IoU avoids choosing an extreme example.
            chosen = group.assign(delta=(group.best_box_iou - group.best_box_iou.median()).abs())
            item = chosen.sort_values(["delta", "image_id"]).iloc[0]
            sample = dataset.read_image(item.image_id)
            settings = pipeline_settings(variant, min(sample.rgb.shape[:2]))
            _, _, mask = preprocess(sample.rgb, *settings)
            detection, _ = largest_component(mask)
            rgb_ax.imshow(sample.rgb)
            mask_ax.imshow(mask, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            rgb_ax.set_title(f"{variant} · {label} · {item.image_id} · IoU {item.best_box_iou:.2f}", fontsize=9)
            mask_ax.set_title("Ground truth (green) · detector (orange)", fontsize=9)
            for axis in (rgb_ax, mask_ax):
                for box in sample.boxes:
                    x, y, right, bottom = box
                    axis.add_patch(Rectangle((x, y), right - x, bottom - y,
                                             fill=False, edgecolor="#59e986", linewidth=1.4))
                if detection:
                    x, y, right, bottom = detection.box
                    axis.add_patch(Rectangle((x, y), right - x, bottom - y,
                                             fill=False, edgecolor="#f9a13b", linewidth=1.3,
                                             linestyle="--"))
            cases.append({"pipeline": variant, "case": label.lower(), "image_id": item.image_id,
                          "area_threshold_pct": 0.0, "box_iou": item.best_box_iou})
    save_plot(fig, output, "representative_cases.png")
    return pd.DataFrame(cases)


def export_analysis(preprocessing, predictions, dataset, output):
    merged = paired_data(preprocessing, predictions)
    by_image = merged.drop_duplicates("image_id")
    bounds = np.quantile(by_image.gt_area_pct, PERCENTILES)
    merged["gt_size_bin"] = pd.cut(merged.gt_area_pct, [-np.inf, *bounds, np.inf],
                                   labels=["small", "medium", "large"])
    merged["recording_id"] = merged.recording_id.astype(str)
    sweep = threshold_sweep(predictions)
    summary = pd.DataFrame([
        {"pipeline": variant, "area_threshold_pct": 0.0, **operating_metrics(group, 0), **mask_summary(group)}
        for variant, group in merged.groupby("pipeline", sort=False)
    ])
    by_size = strata_table(merged, "gt_size_bin")
    by_recording = strata_table(merged, "recording_id")
    bootstrap = bootstrap_comparisons(merged)
    plot_sweep(sweep, output)
    plot_density(merged, output)
    plot_iou(predictions, output)
    plot_strata(by_size, by_recording, output)
    cases = representative_cases(predictions, dataset, output)
    for name, table in (
        ("area_threshold_sweep", sweep), ("pipeline_summary", summary),
        ("performance_by_box_size", by_size), ("performance_by_recording", by_recording),
        ("paired_bootstrap", bootstrap), ("representative_cases", cases),
    ):
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.10g")
    return merged, sweep, summary, bootstrap, bounds


def write_report(output, summary, bootstrap, bounds, merged, sweep):
    provenance = json.loads((output / "dataset_verification.json").read_text(encoding="utf-8"))
    known = merged.loc[merged.recording_id.ne("unknown"), ["image_id", "recording_id"]].drop_duplicates()
    train_split_notice = (
        f"{len(known)} images have explicit video identifiers across {known.recording_id.nunique()} recordings. "
        f"The remaining {provenance['verified_images'] - len(known)} have generic source-folder tags."
    )
    lines = [
        "# Quantitative pipeline evaluation",
        "",
        "**The corrected VOC validation split is being used for preprocessing selection and cannot serve as an independent final test of the selected pipeline.**",
        "",
        "## Dataset and methods",
        "",
        f"All {provenance['verified_images']:,} validation images and effective XML files matched the archived M1/M2 manifests, including the ordered split hash, decoded 1280 × 720 dimensions and bounding boxes. Files were read from the corrected archive at native resolution.",
        "",
        "V0 is the reconstructed historical reference. V0–V3 reuse the exact experiment 08 processing. Ground-truth boxes enter scoring only. Inside and outside foreground densities use the union of the corrected boxes and its complement. Separation is inside density minus outside density in percentage points. Empty ground-truth region means zero mask foreground in that union.",
        "",
        "The Reviewer D baseline returns at most one box, from the largest 8-connected foreground component by pixel count. Ties use the first OpenCV label. A component is kept when its pixel area divided by image area is at least the threshold. The sweep includes 0.0%–20.0% in 0.1 percentage-point steps. Mean and median IoU include missed detections as zero. Localization recall is the fraction of images reaching the stated IoU. For precision, recall, and F1, one prediction can match at most one ground-truth box at IoU ≥ 0.50. An unmatched prediction contributes a false positive and each unmatched ground-truth box a false negative. Precision is blank when no predictions are accepted.",
        "",
        "## Shared 0% area threshold",
        "",
        "This threshold is a descriptive reference for paired comparisons, stratification, and example selection. See the full curves and CSV for all other operating points.",
        "",
        "| Pipeline | Mean separation (pp) | Mean IoU | Median IoU | Recall at IoU ≥ 0.50 | Coverage | Empty GT region | Median complete ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(
            f"| {r.pipeline} | {r.mean_separation_pp:.2f} | {r.mean_iou:.3f} | {r.median_iou:.3f} | "
            f"{r.localization_recall_050:.1%} | {r.detection_coverage:.1%} | {r.empty_gt_region_rate:.1%} | "
            f"{r.median_complete_latency_ms:.2f} |"
        )
    reference = summary.set_index("pipeline")
    v1 = reference.loc["V1"]
    v3 = reference.loc["V3"]
    fixed_5 = sweep.loc[sweep.area_threshold_pct.eq(5.0)].set_index("pipeline")
    lines.extend([
        "",
        f"At the shared 0% area threshold, foreground separation and bounding-box IoU measure different outcomes. "
        f"Compared with V0, V1 changes mean foreground separation by "
        f"{v1.mean_separation_pp - reference.loc['V0', 'mean_separation_pp']:+.2f} percentage points "
        f"and mean IoU by {v1.mean_iou - reference.loc['V0', 'mean_iou']:+.3f}. "
        f"On these 720-pixel-short-side frames, V1 and V3 use the same effective 11-pixel opening width. "
        f"Their mean IoUs are {v1.mean_iou:.3f} and {v3.mean_iou:.3f}.",
        "",
        "At a 5% area gate, recall at IoU ≥ 0.50 is " +
        ", ".join(f"{name} {fixed_5.loc[name, 'localization_recall_050']:.1%}" for name in pipelines) + ".",
        "",
        "The area gate only suppresses predictions. As the gate rises, localization recall cannot increase. Precision can change as predictions are excluded. The full sweep retains both effects.",
        "",
        f"The size strata use validation tertiles of box-union area as a percent of image area, with cut points at {bounds[0]:.2f}% and {bounds[1]:.2f}%. {train_split_notice}",
        "",
        "## Paired uncertainty",
        "",
        "Bootstrap intervals use 2,000 paired draws with seed 42. The image analysis resamples validation images. The recording analysis uses equal-weight means of paired differences per known recording and resamples recordings. The two analyses cover different populations. Images with unknown recording identities contribute only to the image analysis.",
        "",
        "| Pipeline vs. V0 | Separation difference (pp), image 95% CI | Mean IoU difference, image 95% CI | Mean IoU difference, known-recording 95% CI |",
        "|---|---:|---:|---:|",
    ])
    def interval(pipeline, metric, scope):
        row = bootstrap.loc[bootstrap.pipeline.eq(pipeline) & bootstrap.metric.eq(metric) &
                            bootstrap.scope.eq(scope)].iloc[0]
        return f"{row.mean_paired_difference:+.3f} [{row.ci_95_low:+.3f}, {row.ci_95_high:+.3f}]"
    for pipeline in ("V1", "V2", "V3"):
        lines.append(
            f"| {pipeline} | {interval(pipeline, 'separation_pp', 'paired_image')} | "
            f"{interval(pipeline, 'best_box_iou', 'paired_image')} | "
            f"{interval(pipeline, 'best_box_iou', 'paired_equal_recording')} |"
        )
    lines.extend([
        "",
        "## Limitations",
        "",
        "- These are box-based measures. The inside region can contain background, and its coverage does not validate plume boundaries. A large connected structure can displace the plume as the selected candidate.",
        "- The validation frames contain annotated leaks. Detection-level unmatched predictions are included in precision, while image-level specificity and false-positive rate require genuine negative images.",
        "- The split is frame-level, with previously documented recording overlap with training. Paired image intervals do not account for within-recording correlation. Recording intervals apply only to identified sources, and some recordings contribute very few frames.",
        "- Median latency uses five timed runs after two warm-up runs with one OpenCV thread. Complete latency covers grayscale through classical detection, excluding decoding, kernel setup, metrics and rendering. The sweep reuses the component candidate and timings, with an offline integer area gate.",
        "- No pipeline or area threshold was selected automatically. No model was trained.",
        "",
        "## Outputs",
        "",
        "- [Preprocessing metrics](preprocessing_metrics.csv) · [Classical predictions](classical_predictions.csv) · [Area sweep](area_threshold_sweep.csv) · [Pipeline summary](pipeline_summary.csv)",
        "- [Size strata](performance_by_box_size.csv) · [Recording strata](performance_by_recording.csv) · [Paired bootstrap](paired_bootstrap.csv)",
        "- [Localization recall](area_threshold_localization_recall.png) · [Inside/outside densities](inside_outside_density.png) · [IoU distributions](iou_distribution.png)",
        "- [Performance by size](performance_by_box_size.png) · [Performance by recording](performance_by_recording.png) · [Representative cases](representative_cases.png)",
        "- [Dataset verification](dataset_verification.json)",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

