# Statistical analysis

The statistical analysis tests sensitivity to the scene mix of the Cijevi release. Its seven filename groups are unverified recording proxies. Whole groups are resampled with replacement using 10,000 common paired draws. Recall and FPR pool counts. AUC pools positive–negative comparisons and gives ties half credit. Bounds are 95% percentile intervals. No CoLMar bootstrap is reported here.

## Genuine-only analysis

[Group metrics](cijevi_groups.csv), [intervals and pooled estimates](bootstrap_intervals.csv), [paired differences](paired_differences.csv), and [draw multiplicities](group_multiplicities.csv) cover YOLOv5n RGB, Faster R-CNN RGB, and LCC. The source labels M1, M2 and M5 refer to these three configurations in that order. Measured LCC has pooled ROC-AUC 0.8502 (95% interval 0.8031–0.9360) and no false positives at cutoff 0.05 in this sample. The latter does not establish zero risk in new scenes.

## Five-configuration comparison

In the CSVs, `Scenario estimate` denotes a model estimate from simulated predictions. `Scenario-based comparison` denotes a paired contrast involving at least one such stream.

[Model estimates](model_estimates.csv) and [paired ROC-AUC results](paired_roc_auc.csv) retain the corrected comparison archive and its row-level provenance. Contrasts involving either binary detector use simulated predictions. The model-estimate columns report bootstrap means, whereas the genuine-only intervals report pooled full-sample estimates. The fixed neural cutoff of 0.50 and LCC cutoff of 0.05 differ from the ROC-selected operating points. See the approved [model intervals](../../assets/figures/statistical/bootstrap_model_estimates_ci.png) and [paired intervals](../../assets/figures/statistical/bootstrap_pairwise_roc_auc_ci.png).

## Reproduction

[analyze.py](analyze.py) preserves the genuine calculations and verification against the measured comparison, box and failure counts and the report tables. The portable entry point excludes historical branches and writes genuine localization and bootstrap files to a new external output directory. It expects the archived `RunPod_Archives_2026-12-10/External_Evaluation_Complete/results` image-score exports and verification summaries, and `Synthetic_Final_Experimentation` measured reference and scientific report tables. Use the archived NumPy environment for numerical reproduction.

```powershell
python experiments/statistical_analysis/analyze.py --archive-root <research-archive> --output <new-external-output-folder>
```

The genuine group results, draws and implementation were recovered from `ELCVIA_Section4_4_Analysis/`. Its `cijevi_intervals.csv` and `cijevi_paired.csv` are retained as `bootstrap_intervals.csv` and `paired_differences.csv`. The five-configuration tables came from `Synthetic_Final_Experimentation/Consistent_Reference_Evaluation/Bootstrap/`.
