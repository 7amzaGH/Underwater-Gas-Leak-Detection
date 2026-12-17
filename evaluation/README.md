# Inference and offline scoring
Extract Cijevi and name the release directory Cijevi_EXT_v2. For CoLMar reconstruct frames following its Zenodo README and use CoLMar_EXT_v1. Run from the repository root.

~~~sh
python evaluation/predict.py /data/Cijevi_EXT_v2 runs/cijevi.jsonl --model lcc
python evaluation/evaluate.py runs/cijevi.jsonl runs/cijevi_scores --leave-one-group-out
~~~

RGB inference accepts yolov5n-rgb and faster-rcnn-rgb. Pass --project /runs containing the matching private run folders and original hash-verified checkpoints. Scoring accepts complete schema-1 prediction exports. The image score is the highest valid detection confidence or zero for an empty set. COCO scoring uses native coordinates. False-positive boxes include unmatched predictions on positives. False-positive frames are counted among negatives. Fixed operating points require independent calibration.

Historical binary YOLO inference on an RGB release uses --model yolov5n-binary-historical --plugin historical_binary:create --project /runs. Use the original historical checkpoint with its matching staged run.


## Independent scoring

The [external exports](predictions/) contain per-frame ground truth, native-coordinate candidates, score, order and timing batches. Gzip compression is lossless. The descriptive adapter name replaces the run alias and the private checkpoint location is omitted. The original checkpoint and manifest digests remain in the header. The six exports contain 16,587 frame evaluations across three methods.

~~~sh
python evaluation/evaluate.py evaluation/predictions/cijevi_lcc.jsonl.gz runs/cijevi_lcc
~~~

[Results notebook](../notebooks/03_Reproduce_Results.ipynb) · [ROC operating points](results/roc_pr.csv) · [AP at each IoU](results/ap_by_iou.csv) · [Confusion counts](results/threshold_metrics.csv) · [Invalid-candidate audit](results/audit.csv) · [Localization errors](results/failures.csv)

The [laboratory exports](predictions/laboratory/) preserve the architecture-specific validation JSON arrays for the two RGB detectors and line-delimited records for LCC. Load the neural arrays with json.load on a gzip text stream. Laboratory RGB scores in the main table come from each selected checkpoint’s official validation report. These three laboratory files use their historical formats. The schema-1 batch evaluator accepts the six external exports.
