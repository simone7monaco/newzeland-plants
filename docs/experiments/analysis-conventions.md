---
type: Experimental protocol
title: Analysis conventions and consistency checks
description: Canonical names and orderings for all notebooks, original-scale prediction loading, common-species model comparisons and the checks that stop an inconsistent analysis.
tags: [analysis, notebooks, naming, consistency, baselines, metrics]
status: implemented
generated: {by: claude/opus-5.5}
sources:
  - {resource: ../../analysis_utils.py, title: Shared analysis utilities}
  - {resource: ../../notebooks/01_benchmark_analysis.ipynb, title: Benchmark analysis notebook}
  - {resource: ../../tester.py, title: long_predictions_frame (GNN and baseline export)}
  - {resource: ../../r_baselines_fit.py, title: Baseline exports}
  - {resource: ../../loader.py, title: PlantDataset.tree_coverage}
  - {resource: ../../tests/test_analysis_utils.py, title: Unit and notebook tests}
---

# Analysis conventions and consistency checks

`analysis_utils.py` is the single source of truth for how the analysis notebooks (00–04), `benchmark_analysis.py` and `ablation_extractor.py` name, order and load results. Notebooks import names from it instead of defining their own, and every check raises `AnalysisConsistencyError` rather than warning.

## Canonical names and orderings

| Item | Order | Labels |
|---|---|---|
| Traits | `Alt`, `Ferstipe`, `SterileStipe`, `FertileFrond`, `SterileFrond`, `Spore` | `TRAIT_LABELS` (e.g. "Fertile stipe length") |
| Bounds | `min`, `max` | "Minimum value", "Maximum value" |
| Input configurations | `baseline`, `environment`, `phylogeny`, `full` | "No additional inputs" … "Environment + phylogeny"; short `Base`, `Env`, `Phylo`, `Phylo_Env` for the error-delta analyses |
| Configuration contrasts | `CONFIGURATION_CONTRASTS`: Base → Env, Base → Phylo, Env → Phylo, Phylo → Phylo_Env, Env → Phylo_Env, Base → Phylo_Env | `contrast_label(reference, treatment)`; used by [phylogenetic error structure](phylogenetic-error-structure.md) |
| Models | training mean, training median, Phylo NN, Phylo KNN, Rphylopars (BM), MICE, MissForest, random forest, XGBoost, MLP, PhyEnv-NN | covariate models and the GNN carry their input configuration in the label |
| Environmental features | location covariates of `PlantDataset` | `ENV_FEATURE_LABELS`, domains Climate/Soil/Elevation/Density/Position |

Baseline directory names written by `r_baselines_fit.model_dir_suffix` are parsed strictly by `parse_baseline_dir`. Historical names without an occlusion suffix (e.g. `MICE_prot1`) are accepted for the fold-metric path. Unknown models, unexpected suffixes, environmental/phylogenetic inputs on trait-only methods, or unknown trait, bound, configuration or feature labels raise.

## Loading and checks

`load_benchmark_predictions(results_dir)` reads `runs/seed_*/{baselines,gnn}/*/fold_*/predictions_long.csv` and skips individual model runs with missing fold directories or long prediction files, emitting a warning. It then keeps only seeds that have every model run found in any seed (`keep_seeds_with_all_runs`): a seed still running, failed or not yet run for some model is left out with a warning naming it, and listed in `predictions.attrs['excluded_seeds']`, so seed-averaged comparisons never mix seeds with and without a model. If no seed has all runs it raises. All seed directories present are considered (`benchmark_seeds(results_dir)`); the manifest does not list seeds. It checks that:

- all predictions are on the original scale (`scale == "original"`); results without long exports must be rerun;
- each retained model run has five folds and no duplicated cells, and only one directory maps to a model/configuration per seed;
- for every seed, all model runs use the same species and the same species-to-fold assignment;
- observed targets are identical across models (relative tolerance 1e-6);
- evaluated cells are observed and have finite predictions (`allow_nonfinite=True` only for diagnosis). The same condition is enforced earlier, per fold, when exports are written: `tester.long_predictions_frame` raises `AnalysisConsistencyError` for non-finite evaluated cells; `r_baselines_fit.evaluate_and_save` raises for infinite predictions on observed cells, and for missing ones except in tree-dependent methods; `run_benchmark.check_original_scale` repeats the check on each merged `predictions_long_all.parquet`, including resumed runs;
- only tree-dependent methods leave observed cells unscored.

`load_tree_coverage` reads the `ftol_mapping.csv` saved with each run, requires it to be identical across runs and consistent with the FTOL placements.

## Common-species comparisons

`baseline_comparison_cells(predictions, coverage)` keeps, for every model, only the evaluated cells of species scored by all compared model runs. When a tree-dependent method is in the comparison, the removed species must be exactly the taxa absent from the reconstructed tree (seven of 189: `Doodia_milnei`, `Alsophila_dealbata`, `Hypolepis_lactea`, `Hypolepis_rufobarbata`, `Leptolepia_novae-zelandiae`, `Brownseya_serpentina`, `Pellaea_calidirupia`); without one, nothing may be removed. It also verifies that every model is scored on the same number of cells. This applies to comparisons with baselines only; GNN training and GNN-only analyses keep all taxa.

## Metrics

`01_benchmark_analysis.ipynb` opens with an **Experiment status** cell (read-only, matplotlib): a seed × job grid (baselines per input combination and the four GNN configurations) coloured complete/partial/missing, with completed-seed counts per job. The seeds are the `runs/seed_*` directories present (`benchmark_seeds`); `DISPLAY_SEED_RANGE` in the status cell optionally filters the left-hand grid to an inclusive `(minimum, maximum)` seed range (`None` shows all seeds). The right-hand bars always count completed seeds across the full set. The jobs come from `manifest.json` and `run_benchmark.py` (`BASELINES`, `COVARIATE_BASELINES`, `find_baseline_results`); a job is complete when its merged `result_file` exists.

`global_metrics` pools the evaluated cells of the five folds within each seed; `cohort_scales` provides IQR and range per output from all observed cohort values; `summarize_seeds` reports mean and SD across seeds and raises if the number of scored cells changes across seeds. `comparison_table` and `label_output_columns` produce tables in canonical row and column order. See [metrics and aggregation](metrics-and-aggregation.md).

## Evaluation cutoff and robust altitude scale (2026-12-09)

**Cutoff.** `analysis_utils.apply_evaluation_cutoff` caps every saved original-scale prediction, for every model alike, at twice (`EVALUATION_CUTOFF_FACTOR = 2`) the largest value observed among the outer-training species of the prediction's fold (per run, trait and bound; computed from the run's own rows and applied to the full table before the common-species filter). It exists because `prediction_bounds.bounded_inverse` only intervenes for non-finite inverses, so finite absurd Yeo–Johnson inverses (altitude predictions up to 1e13 m; see the log) pass. It lives in the analysis layer only: training, exports and the benchmark manifest are unchanged, `predicted_raw` keeps the saved prediction and `cutoff_applied`/`cutoff_value` mark the intervention; `cutoff_summary` lists the capped cells. Notebooks 01, 02 and the grouped-split notebook apply it; others that read predictions must do the same. Measured on `benchmark_results_gnn_v2` (seeds 42–62, 1,109,850 comparison cells): 54 cells capped, all but one altitude (raw predictions up to 107–231× the cap for the MLP, 12–27× for the GNN). A cap at 1× the training maximum was also tried: it capped 138 cells and moved non-altitude seed-level NRMSE-IQR by up to 0.36 (legitimate overshoots of 1.0–2.2× for stipes and fronds), whereas 2× moves them by at most 0.034, so 2× was chosen. Residual effect: the altitude minimum still carries a few moderate outliers (seed-level maximum 19–29 against a median of 13–15; GNN env+phylo mean 15.3 against 14.1 at 1×), because 2× the training maximum is still thousands of metres against an IQR of 10 m.

**Robust scale.** The altitude minimum has IQR 10 m (59% of taxa have a minimum of 0 m) against 900 m for the pooled minimum and maximum, so its NRMSE-IQR is about 12–14 even for the training mean. `cohort_scales` flags outputs whose own IQR is below 10% of the pooled min/max IQR of their trait (`degenerate_iqr`; only the altitude minimum qualifies) and `global_metrics` adds `NRMSE_IQR_robust` and `NMAE_IQR_robust`, using the pooled IQR for flagged outputs and the own IQR elsewhere. This is a post-hoc rescaling of the same errors, needs no rerun, and is reported next to the standard definition. Rule and limits: the robust denominator replaces the own IQR only for outputs below the 10% threshold (the altitude minimum: 0.01; the next lowest ratio is 0.18 for the stipe minima, 0.23–0.24 for frond minima); applying the pooled IQR to every output would rescale minima by 4–5× down and maxima 1.3–1.8× up for reasons unrelated to instability, so it is not used. Notebook 01 draws the appendix figure `figures/appendix_altitude_robust_scale.pdf` (standard NRMSE-IQR, robust NRMSE-IQR and MAE in metres per model, altitude minimum and maximum) and a table; the manuscript refers to it in Appendix `app:altitude-robust-scale` (draft placeholder). With it every model sits at about 0.14–0.16 for the altitude minimum, which says the metric is dominated by the scale rather than by model differences; no model comparison should be drawn from it. Spore NRMSE-IQR (about 15–18 for all models) is a different issue: the observed spore outliers (up to 168,483) dominate RMSE; unchanged.

## Validation

`tests/test_analysis_utils.py` builds synthetic benchmark trees and checks naming, the common-species filter, metrics and each failure mode (normalized predictions, mismatched folds, unexpected exclusions, unknown directories). It also executes the code cells of `01_benchmark_analysis.ipynb` on the synthetic results (including the status cell, with a synthetic `manifest.json`). A real-data seed-42/fold-0 smoke run confirmed identical species, folds, observed values and evaluated cells for the GNN and a baseline, that tree-only exclusions belonged to the seven unresolved taxa, and that RMSE recomputed from the GNN long export equals the tester's original-scale RMSE. No benchmark results have been produced with this pipeline yet.

`benchmark_analysis.discover_benchmark_metric_rows` likewise warns and skips benchmark model runs without all five fold metric files. Legacy metric discovery is unchanged.

The benchmark notebook highlights the two lowest mean error estimates in result tables. Mean ± SD displays rank the unrounded means; missing values are not ranked. Sample sizes and cohort descriptions are not ranked.

## Location missingness sensitivity

Notebook 02 reads the optional per-fold sensitivity exports through `analysis_utils.load_location_missingness_sensitivity`; see the [protocol](location-missingness-sensitivity.md). Missing historical exports are unavailable, not zero effects. Partial runs and inconsistent cells raise `AnalysisConsistencyError`. Plots summarize species within seeds, separately by configuration, trait and bound, without pooling physical units or treating seed ranges as confidence intervals.

Notebook 02 reads the canonical benchmark root, validates GNN runs and common evaluated cells, retains the full cohort, and recomputes per-seed metrics from pooled original-scale predictions. Notebook 03 XAI reads per-seed attribution exports from that root and rebuilds its long tables each execution; attribution availability may differ by configuration or seed. Notebook 04 requires separately generated summaries in the selected benchmark’s `analysis_summaries/` directory; historical summaries in `notebooks/` retain their original provenance.

Notebook 01 exports Table 1 with `table_to_overleaf` to `Paper/performance_traits.tex`, which the manuscript includes. The manuscript-specific trait and max/min order is defined in `analysis_utils.py`; the export ranks unrounded values, marks missing values as `--`, and places the GNN last. Running the export replaces the existing historical table with the currently loaded benchmark results; verify the benchmark before doing so.
