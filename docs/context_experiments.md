# Representative context and task tolerance

Run from the repository root. Add the analysis dependencies to the corresponding
[model environment](mechanisms.md) with `python -m pip install -e '.[analysis]'`.
Prepare [datasets](datasets.md) and [weights](weights.md) for model runs. Use a new
output path for each run. The CPU analyses use the exported arrays or the
application measurements already in `results/`.

## Selection at a fixed budget

```bash
python scripts/evaluate_segformer_uavid.py --mode sparse --k 14 --window-size 2048 --stride 1024 --method regional_topk --output outputs/uavid_regional.json
python scripts/evaluate_mmseg.py --config configs/twins_cityscapes/validation.json --mode sparse --k 14 --protocol slide1024 --method regional_topk --output outputs/city_regional.json
```

Use `--method anchored_topk` for a global ranking or `--method regional_topk` for
equal quotas across 32 regions. Both charge the mapped query cell to the budget.
For fixed layouts, replace the method option with `--pattern dispersed32`,
`--pattern balanced_random` or `--pattern regional_random`. Evaluate k = 13, 14
and 15. Use `--layout-seed` 42, 1729 and 20261217 for the two random controls.

## Fixed-query measurements

```bash
python scripts/mechanism_correlation.py --case segformer_uavid --save-features --output-dir outputs/segformer
python scripts/mechanism_correlation.py --case twins_cityscapes --save-features --output-dir outputs/twins
python scripts/mechanism_cross_task.py --case gma --save-features --output-dir outputs/gma
python scripts/analyze_context_samples.py selection outputs/segformer/features --output outputs/selection.csv
python scripts/analyze_context_samples.py paired outputs/segformer/features --output outputs/paired.csv
python scripts/mechanism_correlation.py --case twins_cityscapes --save-features --inference-init --output-dir outputs/twins_spatial
python scripts/analyze_context_samples.py crossed outputs/twins_spatial/features --output outputs/quartets.csv
python scripts/analyze_context_samples.py reassign outputs/gma/features --output outputs/reassignment.csv
```

Each source and layer produces one array file with query cells, attention scores,
values, grid dimensions and retained key count. `selection` evaluates the
segmentation controls. `paired` exchanges remote entries within the same spatial
cells. `crossed` compares dispersed (A, B) and clustered (C, D) layouts with
lower (A, C) and higher (B, D) feature-group discrepancy. Both matching analyses
use segmentation or GMA inputs. `reassign` permutes scores and values together
and also supports `twins_uavid`, `fusformer` and `iml` exports.
For Table S36, use `--inference-init` when exporting Twins features on both
datasets for `crossed` and `reassign`. Other analyses use the default export.

## Transfer across models

```bash
python scripts/analyze_context_samples.py layouts outputs/segformer/features --output outputs/segformer.csv
python scripts/analyze_context_samples.py layouts outputs/twins/features --output outputs/twins.csv
python scripts/analyze_context_samples.py transfer outputs/twins.csv --train outputs/segformer.csv --output outputs/transfer.csv
python scripts/analyze_context_samples.py split outputs/twins/features --output outputs/channels.csv
```

Fit the three regressions once per transfer on SegFormer/UAVid. Use Twins/Cityscapes,
GMA or Fusformer as the target. `split` exchanges the channels used for grouping
and error measurement. Average the resulting source-level accuracies with equal
source weights.

## Prediction and measurement

```bash
python scripts/mechanism_restoration.py --case segformer_uavid --placement --output-dir outputs/placement
python scripts/evaluate_context_interventions.py --case twins_cityscapes --output outputs/city_last.json
python scripts/evaluate_context_interventions.py --case gma --output outputs/gma_last.json
python scripts/evaluate_context_interventions.py --case flow_rankings --output outputs/sintel.json
python scripts/analyze_measurement_scale.py --output outputs/scale.json
```

`--placement` compares aligned and shuffled corrections at the last one or two
attention operations. The last-operation comparison runs on `segformer_uavid`,
`twins_uavid`, `twins_cityscapes` and `gma`. It records matched aggregation errors,
prediction changes and task metrics. Apply `representative_context.analysis.task_tolerance.holm` to the
four paired P values for prediction changes and separately to the four task tests.
`flow_rankings` reports both the full Sintel split and the fixed middle pairs.
The final command reproduces Figure 6ab-ad from the paired measurements at
k = 12 through 17. It compares spectral centroid on CAVE, canopy cover on
OAM-TCD and mean depth on NYUv2. For each input, it computes the change in
pixel MAE and the change in absolute error of the image mean. It subtracts
the second change from the first before resampling sources. The intervals
use 5,000 paired draws of scenes or source images, retaining all their inputs.

To analyse new full-split reports from [prediction evaluation](prediction.md),
pass one dense report and one or more sparse reports for the same case.

```bash
python scripts/analyze_measurement_scale.py --dense outputs/dense.json --sparse outputs/k14.json outputs/k16.json --output outputs/new_scale.json
```

The reports store the prediction mean, target mean and pixel MAE on the
same valid pixels. For NYUv2 the evaluation uses reference depths in
(0.001, 10) metres within rows [45, 471) and columns [41, 601), indexed
from zero. Predicted depths are clipped to [0.001, 10] metres. The analysis
reports depth changes in millimetres.
