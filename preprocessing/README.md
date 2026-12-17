# Binary plume representation

Apply the [six-stage implementation](pipeline.py) to each native uint8 RGB frame. A per-frame cutoff compensates for changes in global brightness. Local contrast enhancement brings out faint bubble edges. The morphological operations suppress isolated bright noise and connect nearby foreground pixels.

| Stage | Definition | Reproduction detail |
|---|---|---|
| Input | Native RGB | Decode to RGB before calling the function. |
| Grayscale | OpenCV RGB2GRAY | Preserve the 8-bit intensity range. |
| Contrast | CLAHE | Clip limit 1.5 and a 16 × 16 grid of tiles. |
| Threshold | T(x) = 255 if E(x) > Q₀.₈₅(E), otherwise 0 | NumPy linear percentile over every pixel of the enhanced frame. Tied pixels at the cutoff become background. |
| Opening | Five erosions followed by five dilations | Rectangular 3 × 3 element with OpenCV default borders. |
| Closing | One dilation followed by one erosion | Same element, native resolution. |

For LCC, label the foreground with eight-connectivity. The image score is the largest component's pixel count divided by the native image area. Report the component's enclosing rectangle with exclusive right and bottom edges. Empty masks yield no detection. Ties select the first OpenCV component label.

Morphology operates in pixels. A fixed kernel spans different fractions of 320 × 240 and 1280 × 720 frames. Bright pipe edges can dominate the largest component, while diffuse bubbles may fragment. The mask describes candidate foreground and has no pixel-level plume ground truth. The inside/outside analysis uses bounding boxes.

[Stage notebook](../notebooks/01_Preprocessing.ipynb) · [Percentile evidence](../experiments/percentile_metrics.csv) · [Mask generation](generate_masks.py)
