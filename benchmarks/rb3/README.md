# Dragonwing RB3 Gen 2
The local CPU table reproduces measured timings on QCS6490, Qualcomm Linux 1.6, batch one, 20 warm-ups and 100 timed frames per dataset. End-to-end intervals cover mask generation through postprocessing. Faster R-CNN used RGB-trained weights on binary inputs. The runner records ONNX Runtime 1.22.1 with two intra-op threads. Revision 4 describes PyTorch with one thread for this detector. Reconcile the methods text before release.

The separate Workbench GPU FP32 profile of historical binary YOLOv5n reports 68.46 ± 0.80 ms over 100 generated inputs, equivalent to 14.61 frames/s for model execution. The FP16 NPU request fell back to CPU. Provider disclosure review is pending for these local results.

Table 3 reports 4.20 and 381.14 GFLOPs at different resolutions for YOLOv5n and Faster R-CNN. The original THOP trace is pending.


## Measurement records

[Per-frame CPU timings](frame_timings.csv) · [Pipeline latency and throughput](cpu_latency.csv) · [GPU FP32 model-only timings](gpu_model_timings.csv) · [Timing boundaries](protocol.md) · [Adapted CPU runner](runner/cpu_benchmark.py)

The runner preserves the native mask, geometry, postprocessing and timed regions. Prepare its private data, reference arrays and model exports locally using the layout in the runner. The [frame list](runner/frames.json) names warm-up, measurement and validation inputs. Use the frcnn mode with --threads 2 for the reported ONNX Runtime CPUExecutionProvider measurements. OpenCV uses a single thread. The model files, validation arrays and provider credentials stay with the original experiment.

On the board, 351 of 363 masks matched the reference pixel-for-pixel. The other 12 differed by 41 pixels in total. All 363 LCC boxes matched. A separate Workbench comparison used 100 generated inputs per profile and three real masks for untimed numerical validation. Relative to the local reference, the GPU FP32 maximum coordinate and score errors were 0.000916 pixels and 1.08 × 10⁻⁶. GPU FP16 failed numerical validation. The requested NPU FP16 profile executed on CPU. An empirical NPU throughput result remains unavailable.
