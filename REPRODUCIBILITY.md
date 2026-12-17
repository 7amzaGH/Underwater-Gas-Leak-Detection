# Revision 4 evidence index

| Manuscript item | What a reviewer can inspect |
|---|---|
| Table 1 · datasets | [Exact frame manifests](datasets/manifests/) and [ordered laboratory IDs](datasets/splits/) |
| Table 2 · configurations | [Five study configurations and run status](models/README.md) |
| Table 3 · optimization and complexity | [Training settings and epoch histories](models/README.md), [compute assumptions](benchmarks/rb3/README.md). Raw THOP trace pending. |
| Table 4 · transfer | [Measured rows](evaluation/results/performance.csv), [saved predictions](evaluation/predictions/), [independent scoring](notebooks/03_Reproduce_Results.ipynb) |
| Table 5 · threshold percentile | [Nine measured combinations](experiments/percentile_metrics.csv), [sensitivity runner](experiments/percentile_sensitivity.py) |
| Table 6 · localization | [Operating-point counts](evaluation/results/boxes.csv), [failure decomposition](evaluation/results/failures.csv), [source-group intervals](experiments/cijevi_intervals.csv) |
| Table 7 · embedded performance | [Frame timings](benchmarks/rb3/frame_timings.csv), [rounding and timing boundaries](benchmarks/rb3/protocol.md) |
| Figure 1 · binary representation | [Six stages on credited Cijevi imagery](assets/demo/cijevi_preprocessing.png), [three-domain reconstruction notebook](notebooks/01_Preprocessing.ipynb) |
| Figures 2 and 3 · architectures | [Single-stage](assets/figures/yolov5n_architecture.png) and [two-stage](assets/figures/faster_rcnn_architecture.png) diagrams |
| Figure 4 · connected components | [Component extraction plate](assets/demo/largest_component.png), [LCC algorithm](models/lcc/largest_component.py) and [worked example](notebooks/02_Inference.ipynb) |
| Figure 5 · external performance | [Measured ROC and per-IoU AP panel](assets/figures/detection_performance_measured.png) |
| Figure 6 · qualitative comparison | [Traceable Cijevi examples](assets/qualitative/cijevi_localization.png). Original full plates require imagery review. |
| §4.4 · robustness | [Group-level paired differences](experiments/cijevi_paired.csv), [ROC threshold ceiling](evaluation/results/recall_at_fpr.csv) |
| §4.5 · GPU validation | [Model-only timings and numerical checks](benchmarks/rb3/README.md) |

## Replay

Install the root requirements for preprocessing and scoring. Use a Jupyter kernel in the same environment for the three notebooks. Execute them in order from the repository root or notebooks directory. Notebook 03 validates the six external runs against the stored Table 4 values at displayed precision. The [regression suite](tests/) checks split and metric semantics and mask behavior. Training requires the architecture-specific packages under [environments](environments/) and separately obtained inputs.

The local private manuscript preview carries the complete five-configuration layout and labels simulated overlays and metrics. Final binary detector measurements require finalized run configurations, selected checkpoint hashes and genuine evaluation exports. Historical binary YOLO training and the RGB-weight Faster R-CNN timing proxy have separate evidence labels.

## Figure provenance

| Repository illustration | Source |
|---|---|
| Cijevi six-stage demo and component extraction | Curated Cijevi frame 1_000217, native preprocessing and eight-connected component implementation. |
| Qualitative localization | Cijevi frames 1_000217 and 1_000213, manual boxes and retained detections from the measured LCC export. Both pass the 0.05 area cutoff. |
| Architecture diagrams and measured ROC / per-IoU panel | Original manuscript figure archive, final architecture exports and measured Figure 5 panel. |
| Foreground density | Frozen laboratory pipeline summary at zero component-area cutoff, 1,725 frames. |
| Percentile sensitivity and CPU latency | Nine rows each from the [percentile experiment](experiments/percentile_metrics.csv) and [embedded summary](benchmarks/rb3/cpu_latency.csv). |
| External confusion matrices | Six saved prediction exports rescored by [notebook 03](notebooks/03_Reproduce_Results.ipynb). |

[External prediction digests](evaluation/predictions/checksums.csv) identify each archived source before header sanitization and each compressed research copy.
