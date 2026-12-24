# Localization analysis

[Corrected Table 6](localization_metrics.csv) retains all five configurations for CoLMar and Cijevi. A positive is missed when no valid box passes the cutoff, mislocalized when retained boxes fail to match at IoU ≥ 0.50, and correctly localized when at least one box matches. Unmatched retained boxes also include extras on positive frames. Neural cutoffs are 0.50 and LCC uses normalized component area 0.05. F1 uses the recorded counts.

Measured LCC localizes 18 of 155 Cijevi positives with one unmatched predicted box. It localizes 22 of 2,029 CoLMar positives. Measured Faster R-CNN RGB localizes 918 CoLMar positives at 0.50. The [approved qualitative examples](../../assets/figures/detection/archived_qualitative_scenarios.png) illustrate the error categories.

The existing [genuine localization and bootstrap implementation](../statistical_analysis/analyze.py) reproduces the three measured configurations from authorized archive inputs. Its [command and archive requirements](../statistical_analysis/README.md#reproduction) are shared with the statistical analysis. The five-configuration table labels rows derived from simulated predictions as `Scenario estimate`.

The repository table preserves `Synthetic_Final_Experimentation/Consistent_Reference_Evaluation/Tables/table6.csv`. The genuine implementation was recovered from `ELCVIA_Section4_4_Analysis/analyze.py`.
