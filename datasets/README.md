# Research datasets
| Dataset | Resolution | Images | Positive / negative | Protocol and access |
|---|---|---:|---:|---|
| Laboratory | 1280 × 720 | 8,622 | 8,622 / 0 | 6,897 training, 1,725 validation. [Original source](https://github.com/Jihao222/hahahao22) |
| Cijevi | 640 × 480 | 1,029 | 155 / 874 | Seven filename groups. [Curated images and annotations](https://doi.org/10.5281/zenodo.25297680) |
| CoLMar | 320 × 240 | 4,500 | 2,029 / 2,471 | One continuous recording, 25 fps. [Annotations and frame alignment guide](https://doi.org/10.5281/zenodo.25301263) |

Hamza Ghitri annotated visible plumes in CVAT. Cijevi preserves the original JPEGs from Boris Gašparović’s CC BY 4.0 collection. CoLMar uses keyframes and interpolation. Reconstruct its frames from an authorized matching video using the release README. Use both complete external test splits for evaluation. Source groups in Cijevi have unverified recording identity. Consecutive CoLMar frames are correlated.

For YOLO training, extract the original VOC1LEAK directory and run the converter below on Linux. The converter checks the archived split and content fingerprint, applies the two XML size corrections in memory and creates labels and a manifest. RGB preparation uses symbolic links. Binary preparation writes grayscale PNGs.

```sh
python datasets/convert_laboratory.py /data/VOC1LEAK /data/plume_rgb
python datasets/convert_laboratory.py /data/VOC1LEAK /data/plume_binary --binary
```


## Exact membership

[Laboratory training IDs](splits/laboratory_train.txt) · [Laboratory validation IDs](splits/laboratory_validation.txt) · [Cijevi manifest](manifests/cijevi.csv) · [CoLMar manifest](manifests/colmar.csv)

The original laboratory split file named test.txt defines manuscript validation. Cijevi filenames and SHA-256 digests identify the released JPEGs. Seven of fourteen filename groups contributed candidates. Nine removals from 1,038 candidates left 1,029 frames. CoLMar frame indices begin at zero, with time in seconds equal to index / 25. CVAT boxes surround the visible plume body and associated bubbles. Negative frames have empty annotations. The release includes one demonstration JPEG from Cijevi with credit in the [notices](../THIRD_PARTY_NOTICES.md).
