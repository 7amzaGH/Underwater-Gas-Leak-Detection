# Binary Plume Preprocessing

Binary plume preprocessing is the central representation study in this repository. It converts an RGB frame into a native-resolution binary foreground mask so that downstream detection can be evaluated with less dependence on colour and appearance-specific texture. The mask is an intermediate representation, not pixel-level segmentation ground truth.

## Binary Plume Mask Generation

The approved six-stage manuscript figure is [binary plume mask generation](../assets/figures/preprocessing/binary_plume_mask_generation.png):

1. Convert the RGB frame to 8-bit grayscale.
2. Apply CLAHE with clip limit 1.5 and a 16 × 16 tile grid.
3. Compute an image-specific P85 threshold on the CLAHE output.
4. Apply five erosions followed by five dilations with a 3 × 3 rectangular kernel.
5. Apply one dilation followed by one erosion as closing.
6. Store the result as a binary mask with pixel values 0 or 255.

The threshold is strict `>`; pixels equal to the percentile cutoff are excluded. Processing remains at native resolution, and binary resizing uses nearest-neighbour interpolation.

## Implementation and Parameters

The recovered frozen implementation is [`code/pipelines_08.py`](code/pipelines_08.py). The repository-facing interfaces are [`code/binary_mask.py`](code/binary_mask.py) and [`code/generate_masks.py`](code/generate_masks.py); they call the frozen implementation rather than reimplementing the scientific pipeline. The verified configuration is [`code/config.yaml`](code/config.yaml).

The manuscript method is pipeline V0 in the recovered experiment: no smoothing, P85 thresholding, a 3 × 3 opening kernel with five iterations, followed by one 3 × 3 closing iteration. V1–V3 remain available in the frozen source as historical comparison variants; they are not presented as the final method.

## Preprocessing Development

The original development notebooks and archived outputs document contrast enhancement, background suppression, texture reduction, adaptive binarization, smoothing order and morphological refinement. The selected quantitative evidence is organized under:

- [Pipeline comparison](analysis/pipeline_comparison/) — V0–V3 summaries, representative cases and recorded performance tables.
- [Foreground density](analysis/foreground_density/) — per-image measurements, inside/outside density and dataset verification.
- [Morphology analysis](analysis/morphology_analysis/) — opening/closing measurements, component counts and threshold-sweep evidence.

The development evidence shows the trade-off retained by V0: morphology removes isolated foreground noise while preserving more plume structure than more aggressive alternatives. Reflections, bright pipe surfaces and fragmented plumes remain failure modes. The approved [morphology examples](../assets/figures/preprocessing/morphology_examples_laboratory.png), [CoLMar examples](../assets/figures/preprocessing/morphology_examples_colmar.png), [Cijevi examples](../assets/figures/preprocessing/morphology_examples_cijevi.png) and [morphology trade-offs](../assets/figures/preprocessing/morphology_tradeoffs.png) provide the presentation-level visual summary.

The approved [P80/P85/P90 LCC sensitivity figure](../assets/figures/preprocessing/lcc_percentile_sensitivity_p80_p85_p90.png) is documented in the [percentile sensitivity evidence](../experiments/percentile_sensitivity/README.md) and demonstrates that P85 is a common prespecified setting, not a universally optimal percentile.

## Quantitative Analysis

The recovered foreground-density evidence is available in [`analysis/foreground_density/preprocessing_metrics.csv`](analysis/foreground_density/preprocessing_metrics.csv), with the archived aggregate at [`analysis/pipeline_comparison/pipeline_summary.csv`](analysis/pipeline_comparison/pipeline_summary.csv). The laboratory validation masks report 43.62% mean foreground density inside annotated boxes and 8.47% outside. Morphological effects are recorded in [`analysis/morphology_analysis/morphology_analysis_experiment06.csv`](analysis/morphology_analysis/morphology_analysis_experiment06.csv) and [`analysis/morphology_analysis/morphology_analysis_experiment07.csv`](analysis/morphology_analysis/morphology_analysis_experiment07.csv).

These are archived experimental outputs; no exploratory experiment was rerun for this integration.

## Usage

The interfaces require Python, OpenCV and NumPy from the repository environment. From the repository root, a single image can be processed with:

```powershell
python preprocessing/code/generate_masks.py `
  --image path/to/input.jpg `
  --output path/to/output_mask.png `
  --variant V0
```

A directory tree can be processed with:

```powershell
python preprocessing/code/generate_masks.py `
  --input-dir path/to/images `
  --output-dir path/to/masks `
  --variant V0
```

To export grayscale, CLAHE, threshold, opening and final-mask stages for one image, add `--stages-dir path/to/stages` to the single-image command. Outputs are lossless PNG files with binary masks restricted to 0 and 255.

The actual Python interface is:

```python
from preprocessing.code.binary_mask import generate_mask, read_rgb

rgb = read_rgb("path/to/input.jpg")
cutoff, mask = generate_mask(rgb, variant="V0")
```

## Experimental Notebooks

The [notebook index](notebooks/README.md#preprocessing-investigations) explains the purpose of each of the 11 recovered experiments and its relationship to manuscript Figure 1.

1. Start with [intensity analysis](notebooks/01_Intensity_Analysis.ipynb) and [contrast enhancement](notebooks/02_Contrast_Enhancement.ipynb), then follow the background, texture and binarization comparisons to see how the mask inputs and threshold rules were investigated.
2. Read [morphological refinement](notebooks/06_Morphological_Refinement.ipynb) and [resolution-aware morphology](notebooks/07_Resolution_Aware_Morphology.ipynb) for the cleanup and scale trade-offs.
3. Finish with the [V0–V3 development comparison](notebooks/08_Final_Pipeline_Comparison.ipynb) and [corrected VOC validation evaluation](notebooks/09_Quantitative_Pipeline_Evaluation.ipynb). The former compares 60 development frames and the latter scores 1,725 validation frames.

The notebooks retain the experimental code, saved numerical outputs and selected laboratory tank panels. The displayed results come from archived executions.

## Limitations

The binary representation can retain reflections, bright pipe surfaces and other non-plume structures. Low contrast can fragment a plume, while opening can remove small disconnected components. The percentile is image-specific, but the selected P85 setting is still a fixed research convention and is not guaranteed to be optimal across domains. Binary masks should therefore not be interpreted as segmentation ground truth or as proof of plume identity without the downstream evaluation context.

## Provenance

The frozen source was recovered from `Phase3_Preprocessing/src/pipelines_08.py`. The quantitative files are selected copies of the archived `Phase3_Preprocessing/results/06`, `results/07` and `results/09` outputs. Original source files outside this repository were not modified. Dataset redistribution remains subject to the restrictions recorded in the main README and repository license.
