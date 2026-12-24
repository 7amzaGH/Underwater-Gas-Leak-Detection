# Faster R-CNN

The recovered implementation uses Torchvision Faster R-CNN with a ResNet-50-FPN backbone and COCO initialization. The RGB configuration is [`configs/rgb.json`](configs/rgb.json), and the recovered training/inference entry points are [`train.py`](train.py) and [`predict.py`](predict.py).

The genuine RGB experiment used 15 epochs, SGD at learning rate 0.005, StepLR with step size 6 and gamma 0.1, seed 42, training-only augmentation and evaluation at a 720-pixel short side with a 1280-pixel long-side limit. RGB and binary interpolation policies are explicitly recorded in the configuration. The binary configuration remains an unexecuted protocol requiring genuine training and validation; it is not a completed result.

No weights are included. Checkpoint selection uses the recorded COCO mAP protocol and independently supplied checkpoints.
