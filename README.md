<h1 align="center">Underwater Gas Leak Detection Using Binary Plume Masks</h1>
<p align="center"><strong>A Comparative Study of Single-Stage YOLOv5n and Two-Stage Faster R-CNN</strong><br>Hamza Ghitri · Fatima Zohra Belgrana · Mourad El hadj Mimoune<br>ELCVIA research companion · Manuscript 2359 · Revision 4</p>
<p align="center">
<img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-306998">
<img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-native%20masks-147d81">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-detection-b24f32">
<a href="https://doi.org/10.5281/zenodo.25297680"><img alt="Cijevi dataset on Zenodo" src="https://img.shields.io/badge/Zenodo-Cijevi-165a85"></a>
<a href="https://doi.org/10.5281/zenodo.25301263"><img alt="CoLMar annotations on Zenodo" src="https://img.shields.io/badge/Zenodo-CoLMar-165a85"></a>
</p>

[Quick start](#quick-start) · [Measured results](#results) · [Data access](datasets/README.md) · [Reviewer index](REPRODUCIBILITY.md)

<p align="center"><img src="assets/demo/cijevi_preprocessing.png" alt="From native Cijevi imagery to the binary plume representation. Frame 1_000217, imagery by Boris Gašparović (CC BY 4.0)." width="780"><br><em>From native Cijevi imagery to the binary plume representation. Frame 1_000217, imagery by Boris Gašparović (CC BY 4.0).</em></p>

<details><summary>Table of contents</summary>

1. [Overview](#overview)
2. [Research Motivation](#research-motivation)
3. [Methodology](#methodology)
4. [Datasets](#datasets)
5. [Binary Plume Representation](#binary-plume-representation)
6. [Detection Methods](#detection-methods)
7. [Experimental Setup](#experimental-setup)
8. [Evaluation Protocol](#evaluation-protocol)
9. [Results](#results)
10. [Sensitivity Analysis](#sensitivity-analysis)
11. [Qualitative Analysis](#qualitative-analysis)
12. [Computational Performance](#computational-performance)
13. [Quick Start](#quick-start)
14. [Usage in Python](#usage-in-python)
15. [Notebooks](#notebooks)
16. [Reproducibility](#reproducibility)
17. [Repository Structure](#repository-structure)
18. [Research Limitations](#research-limitations)
19. [Related Research](#related-research)
20. [Citation](#citation)
21. [Acknowledgments and License](#acknowledgments-and-license)

</details>

---

## Overview

This repository accompanies ELCVIA manuscript 2359, Revision 4. It connects laboratory training to two external tests of visible gas plume detection. Each external test can be rescored from saved predictions with the model weights kept private. [Manuscript-to-artifact index](REPRODUCIBILITY.md)

---

## Research Motivation

A model can learn to localize a plume in a tank while depending on lighting, background or camera geometry specific to that tank. The two RGB detectors both exceed 0.98 AP50 on laboratory validation, yet achieve less than 0.003 on Cijevi. CoLMar provides a second transfer test with a different camera scale and a continuous sequence of plume activity. [Measured results](evaluation/results/performance.csv)

---

## Methodology

~~~mermaid
flowchart LR
  A[Laboratory RGB training] --> B[YOLOv5n and Faster R-CNN]
  B --> C[External RGB predictions]
  D[Native-resolution RGB] --> E[Local contrast and strict percentile threshold]
  E --> F[Morphological opening and closing]
  F --> G[Largest connected component]
  F --> H[Binary learned detectors]
  G --> I[External scoring and error analysis]
  C --> I
  H --> J[Final accuracy evidence pending]
  F --> K[Embedded timing]
~~~

The classical detector tests how much localization the mask alone supports. Mask-based neural experiments ask whether a learned detector can improve on that baseline. Embedded experiments measure the cost of generating and consuming the mask. [Configuration guide](models/README.md)

---

## Datasets

| Domain | Native size | Positive / negative | Role |
|---|---:|---:|---|
| Laboratory | 1280 × 720 | 8,622 / 0 | 6,897 train · 1,725 validation |
| Cijevi | 640 × 480 | 155 / 874 | External test · seven filename groups |
| CoLMar | 320 × 240 | 2,029 / 2,471 | External test · one 25 fps recording |

The Cijevi release supplies curated images and boxes. The CoLMar release supplies frame-aligned annotations for reconstruction from authorized footage. [Manifests, splits, sources and annotation conventions](datasets/README.md)

---

## Binary Plume Representation

For contrast-enhanced grayscale intensity E, the threshold mask is **T(x) = 255 · 𝟙[E(x) > Q₀.₈₅(E)]**. CLAHE uses clip limit 1.5 and a 16 × 16 tile grid. Five erosions followed by five dilations remove isolated bright structures. One closing reconnects small gaps. All morphological operations use a rectangular 3 × 3 element at native resolution.

Across 1,725 laboratory validation images, the mean fraction of foreground pixels was 43.6% inside annotated rectangles and 8.5% outside. Rectangles contain some background, so the difference describes spatial concentration. [Exact pipeline](preprocessing/README.md) · [Density data](experiments/laboratory_foreground_density.csv)

<p align="center"><img src="assets/figures/foreground_density.png" alt="Foreground occupancy on laboratory validation frames after the frozen pipeline." width="520"><br><em>Foreground occupancy on laboratory validation frames after the frozen pipeline.</em></p>

---

## Detection Methods

| Configuration | Input and detector | Evidence |
|---|---|---|
| YOLOv5n (RGB) | Anchor-based single-stage network on letterboxed RGB | Selected checkpoint and measured exports |
| Faster R-CNN (RGB) | Region proposals and ResNet-50-FPN on RGB | Selected checkpoint and measured exports |
| LCC | Bounding rectangle of the largest eight-connected mask component | Deterministic detection and measured exports |
| YOLOv5n (Binary) | Mask replicated over three channels | Historical training and embedded timing. Final accuracy pending. |
| Faster R-CNN (Binary) | Intended two-stage mask-trained detector | Final training and inference evidence pending. |

<p align="center"><img src="assets/demo/largest_component.png" alt="Binary mask, largest region and enclosing box" width="760"><br><em>Eight-connected components on Cijevi frame 1_000217. The retained region determines both the box and the area score.</em></p>

[YOLOv5n architecture](assets/figures/yolov5n_architecture.png) · [Faster R-CNN architecture](assets/figures/faster_rcnn_architecture.png) · [Implementations](models/README.md)

---

## Experimental Setup

RGB models start from COCO initialization and use seed 42. YOLOv5n uses batch 16, a 640-square evaluation canvas and epoch 48 of 50. Faster R-CNN uses batch 4, a 720-pixel evaluation short side capped at 1280 on the long side and epoch 15 of 15. Both runs use horizontal flips and rotations in 45° increments during training. [Training settings](models/README.md) · [Run environments](environments/)

---

## Evaluation Protocol

AP50 evaluates native-coordinate localization at IoU ≥ 0.50. Mean AP averages thresholds from 0.50 to 0.95 in increments of 0.05. Image ROC-AUC ranks frames by their highest valid score, assigning zero to frames without a valid candidate. LCC uses the largest component's fraction of frame area. The fixed localization analysis uses neural confidence 0.50 and LCC area fraction 0.05. Recall at a 1% false-positive ceiling describes each observed test set. [Scorer and filtering rules](evaluation/README.md)

---

## Results

| Method | Laboratory AP50 | Cijevi AP50 | Cijevi AUC | CoLMar AP50 | CoLMar AUC |
|---|---:|---:|---:|---:|---:|
| YOLOv5n (RGB) | 0.9899 | 0.0018 | 0.5559 | 0.0031 | 0.7356 |
| Faster R-CNN (RGB) | 0.9980 | 0.0027 | 0.4280 | 0.5972 | 0.9728 |
| LCC | 0.2864 | 0.3426 | 0.8502 | 0.0001 | 0.2642 |

The highest measured external AP50 changes with the domain. LCC leads on Cijevi, while Faster R-CNN leads on CoLMar. Laboratory ROC-AUC is undefined because all validation frames are positive. [Full table](evaluation/results/performance.csv) · [Confusion matrices](assets/figures/external_confusion.png)

<p align="center"><img src="assets/figures/detection_performance_measured.png" alt="Measured image-level ROC and localization AP across IoU thresholds." width="780"><br><em>Measured image-level ROC and localization AP across IoU thresholds.</em></p>

---

## Sensitivity Analysis

Changing only the threshold percentile changes which bright structures survive morphology. Moving from P80 to P90 raises laboratory AP50 from 0.0244 to 0.7852 and lowers Cijevi AP50 from 0.4198 to 0.1677. The main comparison retains the prespecified P85 setting. [Sensitivity and source-group analysis](experiments/README.md)

<p align="center"><img src="assets/figures/percentile_sensitivity.png" alt="LCC localization sensitivity with the kernel and iteration counts fixed." width="600"><br><em>LCC localization sensitivity with the kernel and iteration counts fixed.</em></p>

---

## Qualitative Analysis

At IoU 0.50, frame 1_000217 passes (0.807) and frame 1_000213 narrowly misses (0.496). Both examples retain an LCC detection at area fraction ≥ 0.05. Green indicates the manual box and orange the predicted rectangle. The labels identify the exact frames and native-coordinate IoU. [Saved LCC predictions](evaluation/predictions/cijevi_lcc.jsonl.gz) · [Image credit](THIRD_PARTY_NOTICES.md)

<p align="center"><img src="assets/qualitative/cijevi_localization.png" alt="A well-localized plume and a lower-overlap detection from the same Cijevi source group." width="780"><br><em>A well-localized plume and a lower-overlap detection from the same Cijevi source group.</em></p>

---

## Computational Performance

The manuscript reports 1.765 M parameters and 4.20 GFLOPs for YOLOv5n at 640², and 41.299 M parameters and 381.14 GFLOPs for Faster R-CNN at native laboratory scale. The raw profiling trace is pending.

On the RB3 Gen 2 CPU, CoLMar end-to-end means were 1.38 ms for LCC, 107.33 ms for historical binary YOLOv5n and 6,391.68 ms for Faster R-CNN with RGB-trained weights on binary inputs. A separate GPU FP32 profile measured YOLOv5n model execution at 68.46 ± 0.80 ms. Hardware disclosure review is pending. [Runtime, per-stage latency, throughput and validation](benchmarks/rb3/README.md)

<p align="center"><img src="assets/figures/cpu_latency.png" alt="Batch-one end-to-end CPU latency across all three native image sizes." width="650"><br><em>Batch-one end-to-end CPU latency across all three native image sizes.</em></p>

---

## Quick Start

From the repository root with Python 3.12, install the analysis dependencies and run the regression suite. Score the included Cijevi predictions offline.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python evaluation/evaluate.py evaluation/predictions/cijevi_lcc.jsonl.gz runs/cijevi_lcc
~~~

---

## Usage in Python

~~~python
import numpy as np
from PIL import Image
from preprocessing.pipeline import preprocess
from models.lcc.largest_component import largest_component

rgb = np.array(Image.open("assets/demo/1_000217.jpg").convert("RGB"))
mask = preprocess(rgb)
detection, components = largest_component(mask)
if detection:
    print(detection.box, detection.normalized_area)
~~~

---

## Notebooks

1. [Preprocessing](notebooks/01_Preprocessing.ipynb) shows every stage and accepts local images from all three domains.
2. [Inference](notebooks/02_Inference.ipynb) runs LCC and accepts a compatible Faster R-CNN state dictionary.
3. [Reproduce results](notebooks/03_Reproduce_Results.ipynb) recomputes external metrics, ROC curves and confusion matrices from saved predictions.

---

## Reproducibility

The [manuscript-to-artifact index](REPRODUCIBILITY.md) maps Tables 1–7 and Figures 1–6 to code, data and evidence. The complete five-configuration presentation remains available in the separate private preview. Measured summaries in this repository cover the three configurations with empirical final accuracy evidence.

---

## Repository Structure

| Location | Contents |
|---|---|
| [assets](assets/) | Attributed demonstration, architecture diagrams, measured plots and box overlays |
| [datasets](datasets/) · [preprocessing](preprocessing/) | Exact split and frame IDs, conversion and native binary pipeline |
| [models](models/) · [environments](environments/) | Training code, model settings and dependency snapshots |
| [evaluation](evaluation/) · [experiments](experiments/) | Predictions, scoring code, sensitivity and grouped analyses |
| [benchmarks/rb3](benchmarks/rb3/) | Embedded protocols, runner and timings |
| [notebooks](notebooks/) · [tests](tests/) | Executable examples and regression checks |

---

## Research Limitations

Laboratory validation informed mask development. Development also used external underwater examples outside the two evaluation sets. Consecutive CoLMar frames share one recording, and the independence of Cijevi's seven filename groups is unverified. Single-annotator boxes, one training seed and the positive-only laboratory split limit generalization. The two binary-trained configurations still require final empirical accuracy evidence. [Grouped uncertainty estimates](experiments/cijevi_intervals.csv)

---

## Related Research

Hu and colleagues provide the laboratory images used for detector training. The two external releases test transfer to underwater inspection imagery and a continuous gas-release video. YOLOv5 and Torchvision supply the detector implementations. [Laboratory source](https://github.com/Jihao222/hahahao22) · [External data](datasets/README.md) · [Upstream software](THIRD_PARTY_NOTICES.md)

---

## Citation

Ghitri, H., Belgrana, F. Z., & El hadj Mimoune, M. *Underwater Gas Leak Detection Using Binary Plume Masks: A Comparative Study of Single-Stage YOLOv5n and Two-Stage Faster R-CNN*. ELCVIA manuscript 2359, Revision 4. [Citation metadata](CITATION.cff)

Ghitri, H. (2026). *Cijevi: A Curated and Annotated Dataset for Underwater Gas Plume Detection* (Version 1) [Dataset]. Zenodo. [Dataset DOI](https://doi.org/10.5281/zenodo.25297680)

Ghitri, H. (2026). *CoLMar: Frame-Level Bounding Box Annotations for Underwater Gas Plume Detection* (Version 1) [Dataset]. Zenodo. [Dataset DOI](https://doi.org/10.5281/zenodo.25301263)

---

## Acknowledgments and License

We credit the original imagery providers, the Cijevi collection by Boris Gašparović and the developers of CVAT, OpenCV, YOLOv5 and Torchvision. The curated Cijevi example and derived illustrations carry CC BY 4.0 attribution. CoLMar video rights, laboratory imagery, hardware disclosure and project licensing have separate release conditions. [Third-party notices](THIRD_PARTY_NOTICES.md) · [License statement](LICENSE)
