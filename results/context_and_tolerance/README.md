# Representative context and task tolerance

Each file contains observations for one model and dataset. Read compressed CSV
with `pandas.read_csv(path, float_precision="round_trip")` and arrays with
`numpy.load(path, allow_pickle=False)`. Keep the recorded source order for
paired tests. Source identifies the independent unit for resampling. Query rows
also identify the attention operation, head, sampled query and its grid cell.
Budget is the number of retained keys. Mass is the retained dense probability,
gap is measured in grid cells, mix is the total variation distance between
feature-group shares, and error is the relative L2 aggregation error.

## Selection and matched comparisons

- **Figure 1 and Table S33.** In `selection/`, confusion axes are image,
  configuration, ground-truth class and predicted class. Pair source with
  image for a unique ID. Layout, seed and k index configurations. A value of
  -1 marks an inapplicable seed or exponent. Pool counts before computing
  mIoU, then average the three random assignments. Resample whole sequences
  for intervals. The files in `selection/queries/` give fixed-window
  measurements at k = 14. Average queries and assignments within each source.
- **Figure 2 and Table S34.** In `pairs/`, L and H denote the smaller and
  larger discrepancies in group shares. Average errors within source and
  then across sources. The reduction is 100 times one minus the ratio of the
  two means (L over H). `tight` identifies the stricter match and `counts/`
  gives screening totals. The sensitivity subset uses mass_L <= mass_H,
  gap_L >= gap_H and mean_logit_difference <= 0. The last field measures
  the mean retained score in L minus that in H.
- **Figure 2 and Table S35.** The five layouts in `ranking/` share the
  same queries. Fit the three models on SegFormer/UAVid with
  `analysis.ranking.fit_ridge` and apply `compare` without refitting.
  In `ranking/checks/`, axes are query-head pair, layout (dispersed,
  anchored top-k), and condition. Conditions 0, 1 and 2 use all channels,
  even for grouping and odd for evaluation, and the reverse. The next ten
  mix columns use the listed permutations with the original errors.
- **Figure 3 and Table S36.** `spatial/reassignment/` records correlation,
  discrepancy and error by source, operation, reassigned fraction and seed.
  Subtract dispersed from clustered. In `spatial/crossed/`, A and B are
  dispersed, C and D clustered. A and C have lower discrepancy. The three
  CB columns sum to error_C minus error_B. Weight matched queries equally
  within each source. `counts/` gives denominators by operation. `checks/`
  gives the C versus B comparison with separate channels (held) or a second
  seed (repeat).

## Network outputs and measurements

- **Figures 2 and 4, Tables S34 and S37.** In `network/aggregation/`,
  arrays have axes source, head and query position. Use the matched or
  tight mask before averaging. Zeros outside the match are padding.
  The value_error arrays use value exchanges alone. In `network/outcomes/`,
  each source has two predictions, L and H. Segmentation stores confusion
  counts and partitions label changes into new errors, corrections and
  switches between wrong classes. Sum the three counts and divide by
  valid pixels for disagreement. Flow distances and endpoint errors are
  in pixels at update 12. The early prefix denotes update 6 and the sparse
  prefix denotes earlier sparse updates. Reference distance uses full
  attention at the same incoming state.
- **Table S38.** `restoration/` axes are source, number of operations and
  assignment, followed by true and predicted class for confusion matrices.
  The seed -1 denotes aligned restoration. Pool counts before averaging
  metrics over the three shuffle seeds. Subtract the shuffled mean from
  the aligned metric.
- **Figure 4 and Table S39.** `flow/` has one row per Sintel Final pair.
  The mid flag selects the middle pair per scene. Subtract clustered from
  dispersed for each quantity. Energy, the cross term and MSE are in
  squared pixels. EPE is in pixels. Use `analysis.task_tolerance.flow_rankings`
  for pair-weighted and scene-weighted results.
- **Figure 6ab-ad.** `readouts/` contains one row per input and budget.
  The mean columns give the target, dense and sparse image means. The local
  columns give pixel MAE against the target. Units are nanometres for CAVE,
  percentage points for OAM-TCD and metres for NYUv2. The analysis converts
  depth changes to millimetres. GLPN at k = 17 uses the equivalent dense
  output. Changes are sparse minus dense. The source codes index the sorted
  group names in `configs/applications/readouts.json` within each dataset.
- **Supplementary Figure S6.** [Application readouts](../06_generalization/application_readouts.json)
  provide the six distributions of paired sparse minus dense measurements.

The analysis modules are under `src/representative_context/analysis/`.
The paired intervals use 5,000 resamples with seed 42 for the mechanism
experiments and the configured dataset seeds for scientific measurements.
