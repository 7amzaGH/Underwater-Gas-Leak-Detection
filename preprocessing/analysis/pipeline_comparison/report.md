# Quantitative pipeline evaluation

**The corrected VOC validation split is being used for preprocessing selection and cannot serve as an independent final test of the selected pipeline.**

## Dataset and methods

All 1,725 validation images and effective XML files matched the archived M1/M2 manifests, including the ordered split hash, decoded 1280 × 720 dimensions and bounding boxes. Files were read from the corrected archive at native resolution.

V0 is the reconstructed historical reference. V0–V3 reuse the exact experiment 08 processing. Ground-truth boxes enter scoring only. Inside and outside foreground densities use the union of the corrected boxes and its complement. Separation is inside density minus outside density in percentage points. Empty ground-truth region means zero mask foreground in that union.

The Reviewer D baseline returns at most one box, from the largest 8-connected foreground component by pixel count. Ties use the first OpenCV label. A component is kept when its pixel area divided by image area is at least the threshold. The sweep includes 0.0%–20.0% in 0.1 percentage-point steps. Mean and median IoU include missed detections as zero. Localization recall is the fraction of images reaching the stated IoU. For precision, recall, and F1, one prediction can match at most one ground-truth box at IoU ≥ 0.50. An unmatched prediction contributes a false positive and each unmatched ground-truth box a false negative. Precision is blank when no predictions are accepted.

## Shared 0% area threshold

This threshold is a descriptive reference for paired comparisons, stratification, and example selection. See the full curves and CSV for all other operating points.

| Pipeline | Mean separation (pp) | Mean IoU | Median IoU | Recall at IoU ≥ 0.50 | Coverage | Empty GT region | Median complete ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 | 35.15 | 0.459 | 0.513 | 51.7% | 100.0% | 0.0% | 24.89 |
| V1 | 41.86 | 0.248 | 0.272 | 5.3% | 100.0% | 0.0% | 26.01 |
| V2 | 42.30 | 0.219 | 0.222 | 1.1% | 100.0% | 0.0% | 25.73 |
| V3 | 41.86 | 0.248 | 0.272 | 5.3% | 100.0% | 0.0% | 25.99 |

At the shared 0% area threshold, foreground separation and bounding-box IoU measure different outcomes. Compared with V0, V1 changes mean foreground separation by +6.71 percentage points and mean IoU by -0.211. On these 720-pixel-short-side frames, V1 and V3 use the same effective 11-pixel opening width. Their mean IoUs are 0.248 and 0.248.

At a 5% area gate, recall at IoU ≥ 0.50 is V0 8.7%, V1 4.2%, V2 1.0%, V3 4.2%.

The area gate only suppresses predictions. As the gate rises, localization recall cannot increase. Precision can change as predictions are excluded. The full sweep retains both effects.

The size strata use validation tertiles of box-union area as a percent of image area, with cut points at 5.92% and 8.27%. 403 images have explicit video identifiers across 19 recordings. The remaining 1322 have generic source-folder tags.

## Paired uncertainty

Bootstrap intervals use 2,000 paired draws with seed 42. The image analysis resamples validation images. The recording analysis uses equal-weight means of paired differences per known recording and resamples recordings. The two analyses cover different populations. Images with unknown recording identities contribute only to the image analysis.

| Pipeline vs. V0 | Separation difference (pp), image 95% CI | Mean IoU difference, image 95% CI | Mean IoU difference, known-recording 95% CI |
|---|---:|---:|---:|
| V1 | +6.713 [+6.356, +7.061] | -0.211 [-0.225, -0.198] | -0.290 [-0.376, -0.206] |
| V2 | +7.158 [+6.786, +7.527] | -0.240 [-0.253, -0.227] | -0.287 [-0.359, -0.207] |
| V3 | +6.713 [+6.356, +7.061] | -0.211 [-0.225, -0.198] | -0.290 [-0.376, -0.206] |

## Limitations

- These are box-based measures. The inside region can contain background, and its coverage does not validate plume boundaries. A large connected structure can displace the plume as the selected candidate.
- The validation frames contain annotated leaks. Detection-level unmatched predictions are included in precision, while image-level specificity and false-positive rate require genuine negative images.
- The split is frame-level, with previously documented recording overlap with training. Paired image intervals do not account for within-recording correlation. Recording intervals apply only to identified sources, and some recordings contribute very few frames.
- Median latency uses five timed runs after two warm-up runs with one OpenCV thread. Complete latency covers grayscale through classical detection, excluding decoding, kernel setup, metrics and rendering. The sweep reuses the component candidate and timings, with an offline integer area gate.
- No pipeline or area threshold was selected automatically. No model was trained.

## Outputs

- [Preprocessing metrics](../foreground_density/preprocessing_metrics.csv) · [Area sweep](../morphology_analysis/area_threshold_sweep.csv) · [Pipeline summary](pipeline_summary.csv)
- [Size strata](performance_by_box_size.csv) · [Recording strata](performance_by_recording.csv)
- [Localization recall](../morphology_analysis/area_threshold_localization_recall.png) · [Inside/outside densities](../foreground_density/inside_outside_density.png) · [IoU distributions](../morphology_analysis/iou_distribution.png)
- [Performance by size](performance_by_box_size.png) · [Performance by recording](performance_by_recording.png) · [Representative cases](representative_cases.png)
- [Dataset verification](../foreground_density/dataset_verification.json)

The original preprocessing study's `classical_predictions.csv` and `paired_bootstrap.csv` remain archive-only outputs. The repository's external-domain bootstrap results are documented separately in the [statistical analysis guide](../../../experiments/statistical_analysis/README.md).
