# Qualcomm Dragonwing RB3 Gen 2 benchmarking

This private bundle separates end-to-end CPU measurements from Workbench model-only profiles. The [source manifest](source_manifest.csv) lists each selected artifact with its source and destination checksums. Qualcomm benchmark disclosure and redistribution permission remain unresolved.

## End-to-end CPU protocol

The RB3 Gen 2 Vision Kit used QCS6490, aarch64 Qualcomm Linux 1.6, Python 3.12.11, OpenCV 5.1.0 and NumPy 2.5.5. The neural modes used FP32 ONNX Runtime 1.22.1, CPUExecutionProvider, sequential execution, two intra-op threads and one inter-op thread. OpenCV used one thread with OpenCL disabled. Torch 2.8.0 and torchvision 0.23.0 supplied single-threaded YOLOv5n postprocessing. This is the runtime recorded in the [device environment](end_to_end/environment.json) and [Faster R-CNN run receipt](end_to_end/faster_rcnn/run.json), which resolves the earlier manuscript runtime wording for this run.

Each dataset and mode used batch one, 20 warm-ups and 100 measurements in [manifest order](end_to_end/frames.json). Three extra Laboratory frames were reserved for validation. The monotonic device clock excluded decoding, hash checks, loading, numerical validation, result writes and transfer. The archive reports mean, sample SD, median, linear P95 and equivalent FPS.

- V0 includes native-resolution grayscale, CLAHE, strict P85 threshold, opening and closing. LCC-only timing starts after mask generation. The complete V0 + LCC pipeline also assembles the output box.
- The [V0-binary-trained YOLOv5n checkpoint](end_to_end/yolov5n/yolov5n_binary_v0.json) uses a 640 × 640 letterboxed input. Complete timing includes V0, preparation, the ONNX call, external torchvision NMS and coordinate mapping.
- The [RGB-trained Faster R-CNN ResNet-50-FPN checkpoint](end_to_end/faster_rcnn/fasterrcnn_rgb.json) receives binary inputs at 1280 × 720. Its ONNX graph includes internal transforms, proposals, RoIAlign, filtering and NMS. Complete timing adds V0, input resize and padding where needed, conversion and coordinate mapping. This is a computational proxy for a binary-trained detector.

The detector column is LCC-only time or the synchronous neural ONNX interval measured inside the same end-to-end run. Faster R-CNN uses an RGB-trained checkpoint with binary-mask inputs.

## Table 7 · End-to-end CPU results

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

The [full-precision summary](end_to_end/summary.csv) supports the corrected Cijevi LCC detector mean of **0.97 ms** and end-to-end P95 of **5.42 ms**. See the approved [stage-level figure](../../assets/figures/benchmarking/rb3_stage_level_latency.png) and [CPU comparison figure](../../assets/figures/benchmarking/rb3_cpu_latency.png).

## Workbench model-only profiles

These graph-only runs used OS 1.6, batch one and 100 recorded iterations per row. Workbench generated the primary profiling inputs. The additional Faster R-CNN series repeats V0 mask 003077. Preparation, V0 and transfers are outside the profile, as are external YOLOv5n NMS and coordinate mapping. The Device Cloud warm-up and thread settings apply only to the end-to-end run.

| Model and placement | Input | Mean ± sample SD (ms) | Operator placement |
|---|---|---:|---|
| YOLOv5n CPU FP32, ONNX Runtime 1.30.0 | Workbench generated | 132.260 ± 2.056 | 179 CPU entries |
| YOLOv5n GPU FP32, LiteRT/QNN delegate | Workbench generated | 68.460 ± 0.803 | 249 GPU entries, no CPU fallback |
| Faster R-CNN CPU FP32, ONNX Runtime 1.30.0 | Workbench generated | 7678.113 ± 25.246 | 516 CPU entries per job |
| Faster R-CNN CPU FP32, ONNX Runtime 1.30.0 | Repeated V0 mask | 7703.418 ± 25.733 | 516 CPU entries per job |

The Faster R-CNN generated-input series combines 78 + 22 samples and the repeated-mask series combines 77 + 23. The [YOLOv5n results](model_only/yolov5n/results.json), [Faster R-CNN comparison](model_only/faster_rcnn/comparison.csv) and [Faster R-CNN profile and validation record](model_only/faster_rcnn/results.json) distinguish recorded times from service estimates.

## Numerical verification and compatibility

The [strict output](end_to_end/strict_original.json) and [repeated pixel check](end_to_end/pixels.json) are byte-identical. Of 363 masks, 351 were exact. The remaining 12 differed by 41 pixels in total and all LCC boxes matched. The archived exception covers those pixels. Both CPU detectors passed their three-frame checks ([YOLOv5n](end_to_end/yolov5n/numerical.json), [Faster R-CNN](end_to_end/faster_rcnn/numerical.json)). Workbench CPU and GPU FP32 YOLOv5n agreed on the top candidate for all three real masks. The [paired Faster R-CNN detections](model_only/faster_rcnn/detections.csv) retain matching labels and maximum coordinate error of 0.00012207 px on the selected inputs.

- The [Device Cloud GPU probe](end_to_end/gpu_probe.json) found QNN entry points, but the interpreter and validated delegate configuration were absent. No Device Cloud GPU timing was recorded.
- Workbench YOLOv5n GPU FP16 ran on GPU and failed numerical validation. The NPU FP16 request executed wholly on CPU. The [profile summary](model_only/yolov5n/results.csv) and [runtime records](model_only/yolov5n/versions.json) preserve placement.
- The [INT8 receipts](model_only/yolov5n/int8_results.json) record failed quantization validation, failed DLC compilation and a 255-versus-256 input-channel failure during ONNX execution. No valid INT8 timing or accuracy was obtained.
- The first [Faster R-CNN GPU compile](model_only/faster_rcnn/gpu_compile.json) required INT32-compatible I/O. The [corrected compile](model_only/faster_rcnn/gpu_compile_int32.json) rejected dynamic RoIAlign regions.

## Reproduction on authorized hardware

The [benchmark implementation](scripts/bench.py) retains the original inference settings and reuses the byte-identical [frozen V0 source](../../preprocessing/code/pipelines_08.py). The [local CPU driver](scripts/run_cpu.py) preserves the paired timers and archived pixel exception, with the remote transport removed. The [dependency pins](scripts/requirements-yolo.txt) record the software versions. The original device used a reduced torchvision NMS import path. Reproduction requires an equivalent working CPU torchvision NMS operator.

Supply the original authorized data, models and ref directories in an external RB3 archive. The manifest and export receipts pin frame and model identities. Frames, masks, ONNX files and reference tensors remain external. Use an external output folder.

~~~sh
export RB3_ARCHIVE_ROOT=/path/to/authorized/rb3
export RB3_OUTPUT_ROOT=/path/to/local/rb3-runs
python benchmarks/qualcomm_rb3/scripts/run_cpu.py
python benchmarks/qualcomm_rb3/end_to_end/summarize.py /path/to/local/rb3-runs/embedded_TIMESTAMP
~~~

These commands describe future local reproduction. Phase 7 verification used existing artifacts. The Workbench records are archival evidence.

The device-run evidence came from `Computational_Benchmarking/QDC_Deployment/embedded_results/`. The implementation and runtime settings came from `Computational_Benchmarking/QDC_Deployment/rb3/`, with the paired timer recovered from the embedded CPU driver. The model-only evidence came from `Computational_Benchmarking/qualcomm_profiles/`.
