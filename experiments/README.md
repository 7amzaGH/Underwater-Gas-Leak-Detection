# Supplementary analyses
Percentile sensitivity varies the strict threshold across P80, P85 and P90 and preserves all other stages. The primary method uses P85. Localization uses IoU ≥ 0.50 with neural confidence ≥ 0.50 or LCC area fraction ≥ 0.05. The Cijevi bootstrap uses seven filename groups and 10,000 paired resamples with seed 42. Confidence intervals use linear percentiles. Each draw pools confusion counts before computing rates. AUC weights positive-negative pairs and awards half credit to ties. CoLMar contains one correlated sequence. Thresholds at a 1% FPR ceiling describe these particular test sets.


## Evidence by question

| Question | Evidence |
|---|---|
| How does the foreground percentile change localization? | [Nine dataset–percentile combinations](percentile_metrics.csv) |
| Where does the binary mask concentrate foreground? | [Laboratory box density](laboratory_foreground_density.csv) |
| Which errors persist at the fixed operating points? | [Localization decomposition](localization.csv) |
| How much do the seven Cijevi groups vary? | [Per-group counts](cijevi_groups.csv), [intervals](cijevi_intervals.csv), [paired differences](cijevi_paired.csv) |
| How are intervals computed? | [Paired bootstrap implementation](paired_bootstrap.py) |
