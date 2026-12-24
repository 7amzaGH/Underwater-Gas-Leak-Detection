# Research Notebooks

## Preprocessing investigations

These recovered experimental notebooks show how the binary plume mask method in manuscript Figure 1 was developed and evaluated. The saved outputs document the original experiments. Representative laboratory tank panels are retained and repetitive external-scene image outputs are omitted. The numerical results and evaluation populations are preserved.

**Essential reading path:** [02 Contrast enhancement](02_Contrast_Enhancement.ipynb) → [05 Adaptive binarization](05_Adaptive_Binarization.ipynb) → [06 Morphological refinement](06_Morphological_Refinement.ipynb) → [07 Resolution-aware morphology](07_Resolution_Aware_Morphology.ipynb) → [08 Final pipeline comparison](08_Final_Pipeline_Comparison.ipynb) → [09 Quantitative pipeline evaluation](09_Quantitative_Pipeline_Evaluation.ipynb).

**Extended preprocessing investigations** include 01 (intensity analysis), 03 (background suppression), 04 (texture reduction), 05B (smoothing before binarization), and 05C (enhancement and smoothing order). The full inventory below links each investigation and explains its purpose.

| Notebook | Investigation and manuscript relationship |
| --- | --- |
| [01 — Intensity analysis](01_Intensity_Analysis.ipynb) | Measures whole-frame grayscale distributions and percentiles. Establishes the intensity context for contrast enhancement and thresholding. |
| [02 — Contrast enhancement](02_Contrast_Enhancement.ipynb) | Compares global equalization and CLAHE clip limits using histograms and timings. Provides context for the CLAHE stage in Figure 1. |
| [03 — Background suppression](03_Background_Suppression.ipynb) | Compares Gaussian background subtraction and white top-hat across spatial scales. Laboratory panels show the estimated backgrounds and positive responses. |
| [04 — Texture reduction](04_Texture_Reduction.ipynb) | Compares Gaussian, median and bilateral filters using full laboratory frames, magnified crops and timings. Shows how filtering affects plume boundaries and small bubbles. |
| [05 — Adaptive binarization](05_Adaptive_Binarization.ipynb) | Compares global percentile, Otsu and Triangle cutoffs with local adaptive methods. Defines the strict greater-than convention used in Figure 1. |
| [05B — Smoothing before binarization](05B_Smoothing_Before_Binarization.ipynb) | Crosses four smoothing settings with four threshold rules and records cutoffs, foreground fractions and latency. Tests whether smoothing before thresholding benefits the mask. |
| [05C — Enhancement and smoothing order](05C_Enhancement_Smoothing_Order.ipynb) | Holds CLAHE and Gaussian settings fixed and varies their order before P75, P80 and P85. Tests a separate question from the smoothing-strength comparisons in 05B. |
| [06 — Morphological refinement](06_Morphological_Refinement.ipynb) | Compares opening and closing using removed foreground, connected components and latency. Explains the cleanup trade-off represented in Figure 1. |
| [07 — Resolution-aware morphology](07_Resolution_Aware_Morphology.ipynb) | Compares fixed and relative-width kernels on 60 development frames, with mask stability evaluated at reduced resolutions on representative frames. Provides context for V0’s fixed kernel and native-resolution processing. |
| [08 — Final pipeline comparison](08_Final_Pipeline_Comparison.ipynb) | Compares V0–V3 on the 60-frame development set. Identifies the reconstructed V0 reference corresponding to Figure 1 and documents the alternatives. |
| [09 — Quantitative pipeline evaluation](09_Quantitative_Pipeline_Evaluation.ipynb) | Scores the four frozen pipelines on the corrected 1,725-frame VOC validation split. Preserves the verification checks, foreground-density measurements, area-threshold sweep and paired comparisons. |

Notebooks 01–08 use development frames with documented evaluation overlaps. Notebook 09 uses the corrected laboratory validation split for preprocessing evaluation. Its results are validation evidence, and its area-threshold analysis is distinct from the later P80/P85/P90 detector sensitivity experiment.

Saved cells can be read without the research datasets. Re-execution requires the original development layout or validation archive and matching manifests. For 09, set `ELCVIA_VOC_ARCHIVE` to the authorized local archive path. The frozen method, implementation entry points and archived tables are described in the [preprocessing guide](../README.md).

## Detector training

- Detector implementations and entry points are documented in the [model index](../../models/README.md).
- The recorded RGB training configurations are available for [YOLOv5n](../../models/yolov5n/configs/rgb.json) and [Faster R-CNN](../../models/faster_rcnn/configs/rgb.json).
- The [training evidence index](../../experiments/training/README.md) links to the recovered RGB histories and validation records.
