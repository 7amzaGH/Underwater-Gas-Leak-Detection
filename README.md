# Underwater Gas Leak Detection Using Binary Plume Masks

<div align="center">

### A Comparative Study of Single-Stage YOLOv5n and Two-Stage Faster R-CNN

Hamza Ghitri · Fatima Zohra Belgrana · Mourad El hadj Mimoune

</div>


<div align="center">

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.8"></a>
  <a href="https://opencv.org/"><img src="https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV 5.1"></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX%20Runtime-1.22.1-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime 1.22.1"></a>
  <a href="benchmarks/qualcomm_rb3/README.md"><img src="https://img.shields.io/badge/Hardware-Qualcomm%20RB3%20Gen%202-3253DC?logo=qualcomm&logoColor=white" alt="Qualcomm RB3 Gen 2"></a>
</p>

<p>
  <a href="https://github.com/ultralytics/yolov5/tree/v7.0"><img src="https://img.shields.io/badge/YOLOv5n-v7.0-111827" alt="YOLOv5n"></a>
  <a href="https://docs.pytorch.org/vision/main/models/faster_rcnn.html"><img src="https://img.shields.io/badge/Faster%20R--CNN-ResNet--50--FPN-EE4C2C" alt="Faster R-CNN"></a>
  <a href="models/lcc/README.md"><img src="https://img.shields.io/badge/Baseline-LCC-4B5563" alt="LCC"></a>
  <a href="https://doi.org/10.5281/zenodo.25297680"><img src="https://img.shields.io/badge/Zenodo-Cijevi-1683A8" alt="Zenodo Cijevi"></a>
  <a href="https://doi.org/10.5281/zenodo.25301263"><img src="https://img.shields.io/badge/Zenodo-CoLMar-1683A8" alt="Zenodo CoLMar"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/7amzaGH/Underwater-Gas-Leak-Detection" alt="License"></a>
</p>

</div>


This repository represents a research project on underwater gas-plume detection across controlled laboratory imagery and external underwater environments. The central contribution is a binary plume representation that reduces dependence on appearance-specific RGB information while retaining the spatial structure needed for detection and localization.

## Contents

- [Overview](#overview)
- [Datasets](#datasets)
- [Binary Plume Mask Generation](#binary-plume-mask-generation)
- [Detection Approaches](#detection-approaches)
- [Experimental Results](#experimental-results)
- [Computational Performance](#computational-performance)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Citation and License](#citation-and-license)

## Overview

Illumination, turbidity and background structure vary between laboratory and underwater scenes. The study tests how a binary plume mask affects cross-domain detection by comparing RGB and binary detector configurations with a training-free largest connected component baseline.

## Datasets

<p align="center">
  <img src="assets/figures/datasets/laboratory_rgb.jpg" alt="Representative controlled laboratory gas-plume frame" width="31%">
  <img src="assets/figures/datasets/colmar_rgb.jpg" alt="Representative CoLMar underwater gas-plume frame" width="31%">
  <img src="assets/figures/datasets/cijevi_rgb.jpg" alt="Representative Cijevi ROV gas-plume frame" width="31%">
</p>

| Dataset | Role | Resolution | Total frames | Positive frames | Negative frames | Experimental use |
|---|---|---:|---:|---:|---:|---|
| Laboratory tank data (Hu et al.) | Training and validation | 1280 x 720 | 8,622 | 8,622 | 0 | RGB and binary detector development |
| CoLMar | External evaluation | 320 x 240 | 4,500 | 2,029 | 2,471 | Continuous underwater gas-release sequence |
| Cijevi | External evaluation | 640 x 480 | 1,029 | 155 | 874 | Real ROV inspection footage |

The target is the visible gas plume. The positive-only laboratory split contains 6,897 training frames and 1,725 validation frames.

Public dataset references:

- [Cijevi: A Curated and Annotated Dataset for Underwater Gas Plume Detection](https://doi.org/10.5281/zenodo.25297680) — created by our team.
- [CoLMar: Frame-Level Bounding Box Annotations for Underwater Gas Plume Detection](https://doi.org/10.5281/zenodo.25301263) — created by our team.
- [Laboratory Gas-Plume Dataset (Jihao222/hahahao22)](https://github.com/Jihao222/hahahao22) — original source repository / [Hu et al., “Underwater gas leak detection using an autonomous underwater vehicle (robotic fish)”](https://doi.org/10.1016/j.psep.2022.09.002) — original reference paper for the laboratory imagery.

See the [dataset guide and split manifests](datasets/README.md) for annotation provenance, access and redistribution conditions.

## Binary Plume Mask Generation

The preprocessing pipeline is the principal methodological contribution. It reduces colour and background-texture dependence while retaining foreground structures that may contain plume geometry.

<p align="center">
  <img src="assets/figures/preprocessing/binary_plume_mask_generation.png" alt="Binary plume mask generation from RGB through grayscale, CLAHE, P85 thresholding, opening and closing across Laboratory, CoLMar and Cijevi" width="980">
</p>

The proposed binary plume mask pipeline converts RGB to 8-bit grayscale, applies CLAHE (clip limit 1.5, 16 × 16 tiles), and keeps pixels strictly above the image-specific P85 cutoff. Five opening iterations and one closing iteration use a 3 × 3 rectangular element at native resolution. The mask is an intermediate representation and can retain bright structures or lose fragmented plumes.

<p align="center">
  <img src="assets/figures/preprocessing/foreground_density.png" alt="Foreground density inside and outside laboratory plume boxes" width="48%">
  <img src="assets/figures/preprocessing/lcc_percentile_sensitivity_p80_p85_p90.png" alt="LCC sensitivity to P80, P85 and P90 threshold percentiles across three datasets" width="48%">
</p>

The laboratory validation masks contain 43.62% mean foreground density inside annotated boxes and 8.47% outside. P85 is fixed for the main comparison, but the sensitivity figure shows that no percentile is universally optimal across domains.

See the [method and implementation guide](preprocessing/README.md), [original research notebooks](preprocessing/notebooks/README.md), and [P80/P85/P90 evidence](experiments/percentile_sensitivity/README.md).

## Detection Approaches

| Configuration | Input | Detector | Role |
|---|---|---|---|
| YOLOv5n (RGB) | RGB image | Single-stage detector | Empirical RGB reference |
| Faster R-CNN (RGB) | RGB image | Two-stage detector | Empirical RGB reference |
| LCC | Binary mask | Largest 8-connected component | Training-free classical baseline |
| YOLOv5n (Binary) | Binary mask replicated to three channels | Single-stage detector | Mask-based comparison |
| Faster R-CNN (Binary) | Binary mask | Two-stage detector | Mask-based comparison |

### YOLOv5n

YOLOv5n predicts boxes and confidence scores in a single forward pass. Its lightweight backbone, multi-scale feature fusion and three-scale detection head provide the low-complexity reference for the embedded comparison.

<p align="center">
  <img src="assets/figures/architectures/yolov5n_architecture.png" alt="YOLOv5n architecture with backbone, feature-fusion neck and detection heads" width="85%">
</p>

### Faster R-CNN

Faster R-CNN uses a ResNet-50-FPN backbone, a Region Proposal Network and RoI Align before classification and box refinement. Its two-stage design provides a contrasting accuracy-oriented detector with substantially higher computational cost.

<p align="center">
  <img src="assets/figures/architectures/faster_rcnn_architecture.png" alt="Faster R-CNN ResNet-50-FPN, RPN and RoI Align architecture" width="85%">
</p>

### Largest Connected Component

LCC groups foreground pixels using 8-connectivity, retains the largest component, extracts its enclosing box and uses component area divided by frame area as the detection score. It has no learned weights and directly tests how much localization the binary representation supports by itself.

<p align="center">
  <img src="assets/figures/detection/lcc_detection_pipeline.png" alt="Largest connected-component detection and localization pipeline" width="900">
</p>

The RGB detectors were trained on the laboratory split. See the [detector implementations and configurations](models/README.md), [LCC implementation](models/lcc/README.md), and [recorded RGB training evidence](experiments/training/README.md).

## Experimental Results

### Laboratory performance and cross-domain transfer

The genuine RGB references perform strongly on the controlled laboratory validation set: Faster R-CNN reaches AP50 0.9980 and YOLOv5n reaches AP50 0.9899. Their external behaviour is different. Faster R-CNN retains image-level discrimination on CoLMar (ROC-AUC 0.9728) but its AP75 falls to 0.0054. Both RGB detectors achieve AP50 below 0.003 on Cijevi. Laboratory validation therefore cannot be treated as a proxy for cross-domain localization.

### Classical baseline and preprocessing sensitivity

LCC is deliberately simple. It reaches AP50 0.3426 and ROC-AUC 0.8502 on Cijevi, where the foreground geometry is often useful, but only AP50 0.0001 and ROC-AUC 0.2642 on CoLMar, where other bright structures can dominate the largest component. The P80/P85/P90 comparison demonstrates that percentile selection is dataset-dependent: increasing the percentile improves laboratory AP50 but decreases Cijevi AP50. P85 is the prespecified common setting, not a universally optimal choice.

### Cross-domain detection performance

The table and Figure 5 combine measured RGB and LCC results with estimates from simulated predictions for the two binary neural detectors. [Evaluation evidence](experiments/cross_domain_evaluation/README.md).

| Dataset | Configuration | AP50 | AP75 | AP50:95 | ROC-AUC | R@1% | Achieved FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Laboratory | YOLOv5n (RGB) | 0.9899 | 0.9313 | 0.7606 | — | — | — |
| Laboratory | Faster R-CNN (RGB) | 0.9980 | 0.9023 | 0.7321 | — | — | — |
| Laboratory | LCC | 0.2864 | 0.0288 | 0.0857 | — | — | — |
| Laboratory | YOLOv5n (Binary) | 0.8773 | 0.8556 | 0.6505 | — | — | — |
| Laboratory | Faster R-CNN (Binary) | 0.8892 | 0.8760 | 0.6936 | — | — | — |
| CoLMar | YOLOv5n (RGB) | 0.0031 | 0.0000 | 0.0006 | 0.7356 | 0.00% | 0.04% |
| CoLMar | Faster R-CNN (RGB) | 0.5972 | 0.0054 | 0.1585 | 0.9728 | 78.86% | 0.81% |
| CoLMar | LCC | 0.0001 | 0.0000 | 0.0001 | 0.2642 | 0.00% | 0.04% |
| CoLMar | YOLOv5n (Binary) | 0.9015 | 0.8874 | 0.7089 | 0.9901 | 98.13% | 0.97% |
| CoLMar | Faster R-CNN (Binary) | 0.9208 | 0.9202 | 0.7618 | 0.9888 | 97.73% | 0.81% |
| Cijevi | YOLOv5n (RGB) | 0.0018 | 0.0000 | 0.0004 | 0.5559 | 1.29% | 0.11% |
| Cijevi | Faster R-CNN (RGB) | 0.0027 | 0.0000 | 0.0009 | 0.4280 | 0.00% | 0.11% |
| Cijevi | LCC | 0.3426 | 0.1254 | 0.1607 | 0.8502 | 43.23% | 0.92% |
| Cijevi | YOLOv5n (Binary) | 0.8649 | 0.8572 | 0.6725 | 0.9759 | 93.55% | 0.80% |
| Cijevi | Faster R-CNN (Binary) | 0.8573 | 0.8573 | 0.6935 | 0.9873 | 94.84% | 0.92% |

<p align="center">
  <img src="assets/figures/detection/detection_performance_curves.png" alt="Corrected ROC curves and AP across IoU thresholds for CoLMar and Cijevi" width="980">
</p>


### Localization errors and variability

The approved qualitative scenarios show the practical error modes: correct localization, missed plumes, mislocalized boxes, false positives on bright pipe surfaces and fragmented foreground structures.

<p align="center">
  <img src="assets/figures/detection/archived_qualitative_scenarios.png" alt="Approved qualitative plume detection scenarios across laboratory, CoLMar and Cijevi" width="980">
</p>

At the fixed analysis thresholds, LCC correctly localizes 22 of 2,029 CoLMar positive frames and 18 of 155 Cijevi positive frames. The binary neural localization counts come from the same scenario-based comparison. Cijevi filename groups have not been verified as independent recordings, so group-level uncertainty must be interpreted cautiously.

See [corrected localization results](experiments/localization_analysis/README.md), [Cijevi group and bootstrap analysis](experiments/statistical_analysis/README.md), and the [experiment records](experiments/).

## Computational Performance

Embedded measurements were conducted on a Qualcomm Dragonwing RB3 Gen 2 Vision Kit using the QCS6490 CPU. The measured pipelines used Qualcomm Linux 1.6, ONNX Runtime 1.22.1 with the CPUExecutionProvider, FP32 precision, two intra-op threads and one inter-op thread. OpenCV operated single-threaded. Each summary row represents 100 measured frames; initialization, disk access and network transfers were excluded.

<p align="center">
  <img src="assets/figures/benchmarking/rb3_stage_level_latency.png" alt="Qualcomm RB3 stage-level latency for LCC, YOLOv5n on binary masks, and the RGB-trained Faster R-CNN checkpoint on binary masks" width="980">
</p>

The Faster R-CNN timings use an RGB-trained checkpoint with binary-mask inputs.

| Dataset | Pipeline | Mask mean (ms) | Detector mean (ms) | End-to-end mean (ms) | End-to-end P95 (ms) | FPS |
|---|---|---:|---:|---:|---:|---:|
| Laboratory | LCC | 9.92 | 3.06 | 13.09 | 14.01 | 76.39 |
| Laboratory | YOLOv5n (Binary) | 9.92 | 95.52 | 118.87 | 121.12 | 8.41 |
| Laboratory | Faster R-CNN | 9.92 | 6308.98 | 6324.86 | 6342.75 | 0.158 |
| CoLMar | LCC | 1.11 | 0.26 | 1.38 | 1.43 | 725.65 |
| CoLMar | YOLOv5n (Binary) | 1.11 | 95.51 | 107.33 | 109.48 | 9.32 |
| CoLMar | Faster R-CNN | 1.11 | 6386.02 | 6391.68 | 6585.29 | 0.156 |
| Cijevi | LCC | 3.86 | 0.97 | 4.94 | 5.42 | 202.42 |
| Cijevi | YOLOv5n (Binary) | 3.86 | 95.51 | 109.15 | 111.88 | 9.16 |
| Cijevi | Faster R-CNN | 3.86 | 6326.30 | 6336.69 | 6381.24 | 0.158 |

The corrected Cijevi LCC detector mean is 0.97 ms and its end-to-end P95 is 5.42 ms. LCC has the highest throughput but is sensitive to scene structure. YOLOv5n provides a lower-latency learned alternative, while Faster R-CNN is substantially more expensive on the CPU. A separate YOLOv5n GPU measurement of 68.46 +/- 0.80 ms over 100 model-only iterations excludes preprocessing, NMS and coordinate mapping and should not be compared directly with end-to-end RB3 latency.

Qualcomm benchmark disclosure and redistribution permissions remain unresolved. See the [RB3 protocol, full results and reproduction requirements](benchmarks/qualcomm_rb3/README.md).

## Getting Started

- Set up Python 3.12 with the [core dependencies](requirements.txt) and the platform-specific requirements documented for each detector.
- Follow the [preprocessing guide](preprocessing/README.md#usage) and [training-free LCC guide](models/lcc/README.md) to work with an authorized input frame.
- Follow the [offline evaluation guide](experiments/cross_domain_evaluation/README.md#evidence-and-reproduction) to score a frozen prediction export. Neural training and inference require the documented external checkout, data and checkpoint inputs.

## Repository Structure

| Directory | Contents |
| --- | --- |
| [`assets/`](assets/) | Approved visuals|
| [`datasets/`](datasets/README.md) | Source references, metadata and split manifests |
| [`preprocessing/`](preprocessing/README.md) | Frozen mask generation, original notebooks and archived analyses |
| [`models/`](models/README.md) | Detector code, configurations and the LCC implementation |
| [`experiments/`](experiments/) | Training records, predictions, evaluation tables and statistical evidence |
| [`benchmarks/`](benchmarks/qualcomm_rb3/README.md) | Qualcomm RB3 CPU measurements and model-only profiles |

## Citation and License

### Manuscript

Ghitri, H., Belgrana, F. Z., and El hadj Mimoune, M. *Underwater Gas Leak Detection Using Binary Plume Masks: A Comparative Study of Single-Stage YOLOv5n and Two-Stage Faster R-CNN*. ELCVIA manuscript 2359. Publication status and DOI are intentionally not asserted here.

### Datasets

- Ghitri, H. *Cijevi: A Curated and Annotated Dataset for Underwater Gas Plume Detection*. Zenodo. [10.5281/zenodo.25297680](https://doi.org/10.5281/zenodo.25297680)
- Ghitri, H. *CoLMar: Frame-Level Bounding Box Annotations for Underwater Gas Plume Detection*. Zenodo. [10.5281/zenodo.25301263](https://doi.org/10.5281/zenodo.25301263)

### Software License

See the [citation metadata](CITATION.cff). The original project software is licensed under GNU GPL version 3 only (GPL-3.0-only). See the [full GPLv3 text](LICENSE) and the [third-party notices](THIRD_PARTY_NOTICES.md) for the applicable upstream terms and attribution.

Datasets, annotations, third-party imagery, research figures, other research materials, and Qualcomm benchmark materials are excluded from the GPL-3.0-only grant for original software. Existing upstream licenses continue to apply to separately licensed items. Dataset and imagery reuse is subject to the applicable source terms. Disclosure and redistribution of Qualcomm benchmark materials require separate clearance. This repository grants no CC BY 4.0 license for research materials.


