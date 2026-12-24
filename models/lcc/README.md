# Largest Connected Component

LCC is the training-free baseline. The recovered implementation is [`largest_component.py`](largest_component.py), whose `largest_component` function uses OpenCV 8-connected components, selects the first component under ties through `np.argmax`, extracts an XYXY box, computes normalized component area and handles empty masks without a detection.

The executable preprocessing-to-LCC path is documented in [`preprocessing/README.md`](../../preprocessing/README.md). The approved pipeline figure is [`assets/figures/detection/lcc_detection_pipeline.png`](../../assets/figures/detection/lcc_detection_pipeline.png). LCC requires no neural checkpoint.

Run the lightweight example with `python models/lcc/detect.py path/to/image.jpg`.
