---
type: Experimental protocol
title: Attribution and phylogenetic error analyses
description: Integrated Gradients, species-level error changes and phylogenetic diagnostics.
tags: [integrated-gradients, phylogeny, moran, attribution]
status: draft
generated: {by: codex/gpt-6}
sources:
  - {resource: "../../Paper/'main.tex", title: Manuscript attribution and residual analyses}
  - {resource: ../../tester.py, title: Target-masked Integrated Gradients}
  - {resource: ../../phylo_delta_analysis.py, title: "Log-ratio deltas, Pagel's lambda, quantiles, LIPA"}
  - {resource: ../../notebooks/04_lambda_plots.ipynb, title: "Lambda, quantile and LIPA figures"}
---

# Attribution and phylogenetic error analyses

The paper uses Integrated Gradients with a zero input baseline to measure fitted-model sensitivity for each target and reports environmental feature and domain aggregates. The tester masks the active target at inference and computes species and spatial attributions. Spatial IG holds location-covariate missingness indicators fixed: it attributes environmental values conditional on that pattern. The complementary [location missingness sensitivity analysis](location-missingness-sensitivity.md) disables the flags with values and graphs fixed, exporting paired original-scale prediction and error changes when XAI is enabled. Its benchmark results remain pending. A feature attribution is conditional on the chosen model, inputs and baseline; it is not causal evidence or proof that the feature improves held-out prediction. Correlation, baseline choice and model-seed stability remain to be assessed.

The manuscript defines a species-level transition as `(absolute error of reference − absolute error of augmented model) / observed value`, with positive values indicating reduced error. Small or zero observed values make this metric unstable or undefined. The paper describes Pagel's lambda and local Moran's I, 999 Monte Carlo permutations and a nominal 0.05 threshold; persistent categories are summarized across seeds. These figures belong to the historical benchmark.

The reanalysis for the current benchmark is described in [phylogenetic structure of GNN error differences](phylogenetic-error-structure.md): a log error ratio with an IQR-based offset replaces the proportional delta, local Moran's I uses 9,999 two-sided permutations with Benjamini–Hochberg correction within each seed × contrast × trait × bound, and all tables are computed from the benchmark runs by `phylo_delta_analysis.py` (a Python port of the collaborator's R scripts in `notebooks/colleague_scripts/`). The historical CSVs in `notebooks/` (proportional deltas, older 60-seed benchmark) keep their original provenance and are not used.

Notebook `03_xai_benchmark_analysis.ipynb` reads per-seed attribution exports from `DEFAULT_RESULTS_DIR` and rebuilds long tables rather than reusing old caches. The per-target feature heatmap (`Paper/env_feature_target_heatmap.pdf`) shows **attribution shares**, not absolute |IG|: each environmental feature's |IG| is divided by the total environmental |IG| of the same seed × species × target, averaged over species within a seed, then summarised across seeds (mean, 95% t-CI); columns are the 20 features with the highest mean share across targets. Reason: by IG completeness, absolute attributions are in each target's output units (altitude maximum dominated the rows), and a few seeds (notably seed 78, ~100× the typical |IG|) dominated the seed mean. Notebook parameter `SEED_AGG` (`'mean'` default, or `'median'`, robust to inflated seeds) sets the across-seed aggregation of both this heatmap and the domain bubble matrix (`Paper/env_domain_bubble_matrix.pdf`), which now uses the same per-species shares: area = domain share (sum of its feature shares), colour = domain share / number of features (%). Population density has its own domain and is not drawn (about 5% of the total; the three drawn domains sum to about 95%). The reported CI columns are always those of the mean. The global ranking plot of cell 13 still uses mean absolute |IG|. Notebook `04_lambda_plots.ipynb` computes (or reloads from `DEFAULT_RESULTS_DIR/analysis_summaries/phylo_delta/`) the lambda, quantile and LIPA tables from the benchmark predictions before plotting them.
