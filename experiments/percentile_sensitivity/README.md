# LCC percentile sensitivity

The nine measured settings change only the image-specific percentile in the frozen V0 mask pipeline. P85 reuses the archived LCC outputs. P80 and P90 are the recorded sensitivity runs. All use the same native-resolution preprocessing, strict threshold, morphology and largest 8-connected component score.

| Dataset | P80 AP50:95 | P85 AP50:95 | P90 AP50:95 |
| --- | ---: | ---: | ---: |
| Laboratory | 0.00490 | 0.08571 | 0.31366 |
| CoLMar | 0.00000 | 0.00006 | 0.02041 |
| Cijevi | 0.20119 | 0.16066 | 0.06507 |

P90 gives the highest archived AP50:95 on Laboratory and CoLMar, while P80 gives the highest on Cijevi. The main comparison retains P85. Laboratory is positive-only and has no ROC or false-positive rate. External operating points are descriptive of the evaluated releases.

See [Table 5 source](results.csv), the nine [losslessly compressed predictions](predictions/), and the [approved figure](../../assets/figures/preprocessing/lcc_percentile_sensitivity_p80_p85_p90.png). The archived [runner](run.py) is preserved verbatim. It expects the original research checkout, RGB/VOC archives, manifests, archived P85 exports and historical environment. It writes results alongside the script, so use the original procedure in an isolated copy of that layout if a rerun is authorized.

```powershell
.\.venvs\phase3\Scripts\python.exe -B -X utf8 LCC_Percentile_Sensitivity\run.py
```

The P85 sensitivity CSV and corrected Table 4 are retained as separately archived outputs. The Laboratory P85 JSONL payload matches the Laboratory LCC export byte for byte, while the saved AP50 and AP50:95 reports differ slightly. The values remain as recorded.

The table, original runner and nine prediction payloads came from `LCC_Percentile_Sensitivity/` in the research checkout. Repository prediction copies use lossless gzip.
