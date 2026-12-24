# YOLOv5n

The recovered implementation uses the original anchor-based YOLOv5n v7.0 source at commit `915bbf294bb74c859f0b41f1c23bc395014ea679`, COCO initialization, one class and 640×640 square letterbox evaluation. The RGB training configuration is [`configs/rgb.json`](configs/rgb.json), with hyperparameters in [`configs/rgb_hyp.yaml`](configs/rgb_hyp.yaml), and the recovered training/inference entry points are [`train.py`](train.py) and [`predict.py`](predict.py).

The archived RGB experiment used 50 epochs, batch size 16, SGD/Nesterov-compatible YOLOv5 settings, learning rate 0.01, seed 42 and recorded augmentation geometry. The binary configuration is intentionally not presented as completed evidence: binary-specific training and validation require an independently executed experiment.

No weights are included. `train.py` and `predict.py` retain the genuine implementation boundary and require the original pinned YOLOv5 dependency and independently obtained checkpoints.
