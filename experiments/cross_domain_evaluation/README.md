# Cross-domain evaluation

Table 4 compares YOLOv5n (RGB), Faster R-CNN (RGB), YOLOv5n (Binary), Faster R-CNN (Binary), and the largest connected component (LCC) baseline. In the CSVs, `Scenario estimate` identifies metrics calculated from simulated predictions for the two binary neural detectors. The measured RGB and LCC results retain their own provenance.

## Protocol and findings

CoLMar contains 4,500 frames (2,029 positive) and Cijevi contains 1,029 frames (155 positive). All five frozen exports are available for both external releases. The corrected Laboratory VOC validation set has 1,725 positive frames. Its ROC-AUC and FPR-constrained recall are undefined. The binary rows retain the recorded zero in the constrained-recall field.

Box AP uses COCO matching and valid native-coordinate detections at IoU 0.50–0.95. Image presence uses the maximum valid score or zero for an empty frame. The portable evaluator excludes invalid confidence scores and invalid boxes through its original filter. The achieved FPR records the empirical operating point and has no independent calibration.

Measured Faster R-CNN RGB reaches ROC-AUC 0.9728 on CoLMar while AP75 is 0.0054. Both measured RGB configurations have AP50 below 0.003 on Cijevi. Cijevi LCC reaches ROC-AUC 0.8502 and AP50 0.3426. The operational projections use an assumed 1% prevalence.

## Evidence and reproduction

- [Corrected Table 4](results/detection_metrics.csv), [threshold sweep](results/threshold_sensitivity.csv), [binary operating points](results/operating_points.csv), and [operational projections](results/operational_analysis.csv).
- [Figure 5 ROC points](results/roc_curves.csv), [AP by IoU](results/ap_by_iou.csv), and [approved Figure 5](../../assets/figures/detection/detection_performance_curves.png).
- [Frozen predictions](predictions/), [uncompressed hashes](verification/provenance_manifest.csv), [membership checks](verification/membership_verification.csv), [Figure 5 numerical receipt](verification/figure5_numerical_verification.csv), and [Table 4 consistency receipt](verification/figure5_table4_consistency.csv). Append `.gz` to the receipt filenames to locate repository exports. In the hash manifest, `scenario_generated=True` identifies the six binary neural prediction exports. Their repository filenames end in `_binary.jsonl.gz`, and their original archive filenames end in `_binary_synthetic.jsonl`. Payloads and checksums are identical to the archived exports.

The portable scoring modules are recovered from the previous repository and byte-identical to the modules used for the corrected evaluation. The JSONL/gzip entry point adapts the archived formats to those modules. With the recorded scoring dependency `pycocotools==2.0.10` installed, the following command scores one frozen export to standard output:

```powershell
python experiments/cross_domain_evaluation/code/evaluate.py experiments/cross_domain_evaluation/predictions/Cijevi_lcc_genuine.jsonl.gz --threshold 0.05
```

The entry point scores an existing stream and does not assemble manuscript tables. The saved Figure 5 CSVs cover the two external domains. The saved threshold sweep and operational projections are retained archival analyses, with distinct protocols from the corrected ROC operating points.

The original provenance manifest lists zero typed image rows for the flat Laboratory LCC export. Its payload hash matches and the membership receipt records the actual 1,725 frames.

## Source provenance

The source root is `Synthetic_Final_Experimentation/Consistent_Reference_Evaluation/` in the authorized research checkout.

| Archived source | Repository location |
| --- | --- |
| `Tables/table4_original_columns.csv`, `Tables/threshold_sensitivity.csv`, `Tables/operating_points_consistency.csv` | [Detection metrics](results/detection_metrics.csv), [threshold sweep](results/threshold_sensitivity.csv), [operating points](results/operating_points.csv) |
| `Figures/Figure5/figure5_ap_iou_curves.csv`, `Figures/Figure5/figure5_roc_curves.csv` | [Per-IoU AP](results/ap_by_iou.csv), [ROC points](results/roc_curves.csv) |
| `Operational_Analysis/operational_analysis.csv` | [Operational analysis](results/operational_analysis.csv) |
| `Predictions/*.jsonl` | [Frozen exports](predictions/) with lossless gzip |
| `provenance_manifest.csv`, `Verification/membership_verification.csv`, and the two Figure 5 verification CSVs | [Hashes and verification receipts](verification/) |

The portable scoring modules came from `Underwater-Gas-Plume-Detection/evaluation/` and are retained alongside the [JSONL entry point](code/evaluate.py).
