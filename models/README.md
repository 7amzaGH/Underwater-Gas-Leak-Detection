# Detector Implementations

This directory organizes the five study configurations by architecture. Neural model weights are not distributed.

- [`yolov5n/`](yolov5n/) contains the recovered YOLOv5n v7.0 RGB implementation and RGB configuration. The binary configuration is documented as requiring genuine training.
- [`faster_rcnn/`](faster_rcnn/) contains the recovered ResNet-50-FPN Faster R-CNN RGB implementation and RGB configuration. The binary configuration is documented as requiring genuine training.
- [`lcc/`](lcc/) contains the recovered training-free largest connected-component detector.

See the [recorded RGB training histories](../experiments/training/README.md) and the [evidence supporting the binary accuracy estimates](../experiments/cross_domain_evaluation/README.md).
