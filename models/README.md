# Training
Use Linux, Python 3.12, RTX 4090, PyTorch 2.8.0 and Torchvision 0.23.0 cu129. Install the architecture-specific additional requirements in environments/. Prepare the laboratory data following datasets/README.md.

~~~sh
python models/yolov5n/prepare_run.py rgb /data/plume_rgb /opt/yolov5 /weights/yolov5n.pt /runs/yolov5n_rgb
python /runs/yolov5n_rgb/run_training.py train
~~~

Supply a local YOLOv5 git checkout containing v7.0 and the original COCO initialization. The script verifies the initialization and stages the pinned patched checkout. For historical binary training use binary, the binary dataset and a dedicated run directory. Both trainers support --resume.

For Faster R-CNN set PLUME_VOC_ROOT to the extracted VOC1LEAK directory and PLUME_RUN_DIR to /runs/faster_rcnn_rgb. Run python models/faster_rcnn/train.py train. The trainer corrects two annotation sizes in its output directory. Final binary Faster R-CNN training evidence is pending.


## Archived configurations and evidence

| Configuration | Implementation or settings | Run evidence |
|---|---|---|
| YOLOv5n (RGB) | [Settings](yolov5n/configs/rgb.json) | [Epoch history](../evaluation/results/laboratory/yolov5n_rgb/training_history.csv) |
| Faster R-CNN (RGB) | [Settings](faster_rcnn/configs/rgb.json) | [Epoch history](../evaluation/results/laboratory/faster_rcnn_rgb/training_history.csv) |
| LCC | [Eight-connected component extraction](lcc/largest_component.py) | [External exports](../evaluation/predictions/) |
| YOLOv5n (Binary) | [Historical run settings](yolov5n/configs/binary.json) | [Historical training history](../evaluation/results/historical/yolov5n_binary/training_history.csv) |
| Faster R-CNN (Binary) | Intended learned comparison | Final training and evaluation artifacts pending. |

RGB runs use COCO initialization, mixed precision and seed 42. Training samples eight rotations in 45° increments and a horizontal flip with probability 0.5. Binary YOLO uses nearest-neighbor resampling and zero padding. The [inference notebook](../notebooks/02_Inference.ipynb) includes a CPU example for compatible two-class Faster R-CNN state dictionaries.
