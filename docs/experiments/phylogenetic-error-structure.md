---
type: Experimental protocol
title: Phylogenetic structure of GNN error differences (Pagel's lambda, trait quantiles, LIPA)
description: Per-seed log error-ratio deltas between GNN input configurations, their phylogenetic signal, their distribution across observed trait quantiles and seed-consistent local Moran hotspots, computed from the benchmark runs.
tags: [phylogeny, pagel-lambda, moran, lipa, quantiles, log-ratio, multiple-testing, notebook-04]
status: implemented
generated: {by: claude/opus-5.5}
sources:
  - {resource: ../../phylo_delta_analysis.py, title: Python implementation}
  - {resource: ../../notebooks/04_lambda_plots.ipynb, title: Figures}
  - {resource: ../../notebooks/colleague_scripts/Delta error computation.R, title: Collaborator R source (deltas)}
  - {resource: ../../notebooks/colleague_scripts/Lambda test.R, title: "Collaborator R source (Pagel's lambda)"}
  - {resource: ../../notebooks/colleague_scripts/Quantile analysis.R, title: Collaborator R source (quantiles)}
  - {resource: "../../notebooks/colleague_scripts/Moran's I test.R", title: Collaborator R source (LIPA)}
  - {resource: ../../analysis_utils.py, title: "CONFIGURATION_CONTRASTS, loaders, evaluation cutoff"}
  - {resource: ../../tests/test_phylo_delta_analysis.py, title: Unit tests with R reference values}
  - {resource: ../../diagnostics/phylo_delta_metric_decomposition.py, title: Metric x benchmark-generation decomposition}
  - {resource: ../../diagnostics/phylo_delta_seed_mean_checks.py, title: Seed-mean lambda and LIPA checks}
---

# Phylogenetic structure of GNN error differences

`phylo_delta_analysis.py` ports the collaborator's R scripts (`notebooks/colleague_scripts/`) to Python and runs them directly on a `run_benchmark.py` output directory. Notebook `04_lambda_plots.ipynb` calls `run_phylo_delta_analysis` and draws the figures; it no longer reads hand-exported CSVs.

## Inputs

- **Predictions**: original-scale GNN predictions of the four input configurations, loaded with `analysis_utils.load_benchmark_predictions(include_baselines=False)` (all checks apply; seeds without all four complete GNN runs are left out). The [evaluation cutoff](analysis-conventions.md) of notebooks 01/03 is applied by default (`apply_cutoff=True`). Only evaluated cells (held-out and observed) enter. The R script instead read the per-configuration `predictions_{min,max}_all.parquet` aggregates; those files hold only the first 20 seeds and no cutoff.
- **Tree**: the reconstructed FTOL tree saved by the benchmark (`runs/seed_*/baselines/ftol_tree_<hash>.nwk`, must be identical across seeds; 182 tips including 16 genus grafts and two synonyms). Species absent from the tree are excluded from lambda and LIPA, but kept for the quantiles. The R scripts used `FTOL_pruned_original_species.tre` (no grafting), a file not in the repository.
- **Observed values** (epsilon, quantiles): the `observed` column of the predictions (one value per species; must agree across seeds and runs).

## Definitions

- **Contrasts**: `analysis_utils.CONFIGURATION_CONTRASTS` (reference → treatment): Base → Env, Base → Phylo, Env → Phylo, Phylo → Phylo_Env, Env → Phylo_Env, Base → Phylo_Env.
- **Delta** per seed, species, trait, bound, contrast: `log((|e_ref| + eps) / (|e_new| + eps))`, `eps` = 1% of the IQR of the observed trait bound (fallback 1% of the median absolute value, then 1e-6). Positive = the treatment configuration has the lower absolute error. This replaces the proportional delta `(|e_ref| − |e_new|) / observed` of the historical figures.
- **Pagel's lambda** (`lambda_by_seed`, `summarize_lambda`): per seed and slice (contrast × trait × bound), ML lambda of the deltas on the tree pruned to the evaluated species (≥ 3 species and non-zero SD), with the likelihood-ratio test against lambda = 0. Same algorithm as `phytools::phylosig(method="lambda", test=TRUE)`: ten Brent searches over `[0, maxLambda]`. The benchmark tree fails ape's ultrametric tolerance by about 1e-8, so, as in R, `maxLambda = 1`. Summary: mean, SD, SE and median p across seeds and the proportion of seeds with p < 0.05.
- **Quantiles** (`quantile_by_seed`, `summarize_quantiles`): `dplyr::ntile` sextiles of the observed values per trait bound (larger bins first, ties by species order); mean delta per seed and quantile, then mean, SD and SE across seeds.
- **LIPA** (`lipa_by_seed`): for each seed and slice, local Moran's I as in `phylosignal::lipaMoran(alternative="two-sided")` with `adephylo::proxTips(method="patristic")` weights (1/patristic distance, row-normalized, symmetrized); 9,999 full permutations; p = (#|I_perm − mean| ≥ |I_obs − mean| + 1)/(reps + 1). Quadrants as in the R script: sign of the z-scored delta against the z-scored row-normalized inverse-distance lag. `p_adj` is Benjamini–Hochberg within the slice (family: the species of one seed × contrast × trait × bound).
- **Aggregation over seeds** (`run_phylo_delta_analysis(aggregations=...)`, notebook `AGGREGATION`). A per-seed delta compares two independently trained networks, so most of its variance is training noise. `"seed_mean"` (notebook default since 2026-12-10) averages the delta over seeds for each species and computes one statistic per slice; `"per_seed"` computes the statistic in every seed and summarizes it across seeds (the collaborator's scheme). Both are computed by default.
- **Seed-mean lambda** (`lambda_seed_mean`): exact ML lambda and LRT p of the seed-averaged delta; 95% percentile interval over 1,000 resamplings of the seeds with replacement (bootstrap fits use the tree with tip depths set to their mean, a 1e-8 relative change, so one eigendecomposition serves all replicates; the search interval is that of the exact tree); `Systematic_Share` = one-way random-effects ICC of the delta across seeds (share of a species' delta variance that is reproducible).
- **Seed-mean LIPA** (`lipa_seed_mean`, `lipa_seed_mean_summary`): one LIPA test (9,999 permutations) per species and slice on the seed-averaged delta; `p_adj` = BH within the slice (species of one contrast × trait × bound), `p_adj_all` = BH over all tests of the table; a species is retained when the chosen p < 0.05 in a non-null quadrant.
- **Seed consistency** (`per_seed` only, `lipa_species_summary`): a species is consistent when it is in the same significant quadrant (`p_column` < 0.05 and a non-null quadrant) in at least `threshold` of the seeds in which it was evaluated; several qualifying quadrants become "Mixed categories (tie)". `Median_p` is the across-seed median of the chosen p-value, a descriptive summary, not a pooled test. The R scripts used BH with 80% for the overview and unadjusted p with 70% for the scatterplots; the notebook uses one setting for both (`LIPA_P_COLUMN = "p_adj"`, `LIPA_THRESHOLD = 0.80` by default).

## Outputs and cache

`run_phylo_delta_analysis(results_dir)` writes `deltas`, `quantile_by_seed`, `lambda_by_seed`, `lipa_by_seed` (per seed), `lambda_seed_mean`, `lipa_seed_mean` (seed mean) as Parquet, the summaries `quantile_summary`, `lambda_summary` and `lambda_seed_mean` as CSV, and `metadata.json` to `<results_dir>/analysis_summaries/phylo_delta/`. The metadata hold the shared inputs (seeds, contrasts, cutoff and number of capped cells, epsilon rule, tree path and fingerprint, hash of the delta table) and, per table, its parameters (quantiles, lambda searches, bootstrap replicates, LIPA permutations, RNG seed) and creation time. A table is reused when the shared inputs and its parameters match, so adding an aggregation computes only the missing tables, while adding seeds recomputes everything (`force=True` always recomputes). Results directories are not committed.

**Training-variability figure** (notebook 04, section 2b; computed in about 30 s and not cached): `seed_variability` gives, per contrast × trait × bound, the mean pairwise Spearman correlation of the species deltas between seeds (`Between_Seed_Spearman`) and `Systematic_Share`; `lambda_by_seed_count` fits lambda (fast bootstrap fit) to the delta averaged over random subsets of *k* seeds (200 subsets per *k*, without replacement; *k* = 1 is the per-seed analysis). The figure `figures/seed_variability_{trait}_{bound}.pdf` (default fertile-frond minimum) shows (A) per-seed and seed-mean deltas of every species for one contrast and (B) lambda against *k* for all contrasts. For large *k* the subsets share most seeds, so the narrowing there partly reflects the overlap.

## Validation

- On five real slices (seeds 42, 43, 50, 61, 70; different contrasts, traits and bounds) lambda, logL, logL0 and p agree with phytools 2.5.2 to the printed six decimals; the pruned vcv with `ape::vcv.phylo`; weights, local I and quadrants with an R transcription of `lipaMoran`/`proxTips` and of the collaborator's quadrant code (differences < 1e-13); `ntile` with dplyr 1.2.1; BH with `p.adjust`. The permutation p-values were checked against a literal port of the R loop on the same permutations. `phylosignal` itself is not installed (it is archived on CRAN), so its source code was transcribed; Python and R permutation p-values differ by Monte Carlo error only.
- `tests/test_phylo_delta_analysis.py`: vcv and pruning, lambda against phytools reference values, eigen and Cholesky likelihood paths, bootstrap fit against the exact fit, seed-mean lambda (estimate, interval, systematic share), seed-mean LIPA and its BH columns, LIPA formula, quadrants, BH, consistency rules, ntile against dplyr and delta signs.

## Why lambda is much lower than in the historical figures (diagnostic, 2026-12-10)

Exploratory decomposition on seeds 42–51 of four GNN generations: the historical 60-seed run (170 taxa, `benchmark_results_bku`), `benchmark_results` (paired occlusion, dense median graph), `benchmark_results_gnn_holdout` (dense graph, held-out-species tuning) and `benchmark_results_gnn_v2` (current). Lambda as in R but with tip depths equalized (non-ultrametricity of 1e-8 removed) and the current FTOL tree for every generation. Scripts in `diagnostics/phylo_delta_*.py`. Functional diagnostics, not results for the manuscript.

- **The drop comes from the change of metric, not of the model.** With the proportional delta of the historical figures, the current predictions give mean per-seed lambda 0.75–0.98 on the frond outputs, as in the historical CSV; with the log ratio, even the historical predictions give 0.03–0.10. Averaged over 5 contrasts × 12 outputs: proportional 0.43 (historical) vs 0.43 (current); log ratio 0.06 vs 0.04.
- **The historical lambda measured trait size.** The proportional delta divides by the observed value, and 1/observed has lambda 0.98–1.00 for frond and stipe maxima and frond minima. The Base → Env contrast, which involves no phylogenetic input, also had lambda 0.75–0.80 (current) and 0.80–0.93 (historical CSV) on fronds.
- **Per-seed deltas are mostly training noise.** The across-seed mean explains only 12–20% of the variance of a species' log-ratio delta (ICC; 0.24–0.30 for the phylogeny contrasts on fronds), which dilutes per-seed lambda. On seed-mean deltas, lambda is 0.30–0.33 (LRT p < 0.001) for Base → Phylo frond minima and 0 for Base → Env: a signal specific to the phylogenetic contrasts.
- **The accuracy contribution of phylogeny has not fallen.** Base → Phylo reduces NRMSE-IQR by 15–20% on frond minima and 15–17% on frond maxima (14.6–16.6%) in the current run (historical 8–21%; mean over the 9 informative outputs: −9.3% vs −10.4%). It had vanished only in the dense-graph, holdout-tuned generation (1.8–2.5%). On fronds the phylogeny-only GNN (1.41–1.44 on minima) matches the phylogeny-only MLP and beats Phylo NN and Rphylopars (1.57–1.60). The gain is concentrated: the 10 species with the largest squared-error reduction account for more than the whole frond SSE reduction (28–37%), while 53–55% of species get slightly worse. A scale-free per-species metric therefore has a median close to zero.
- **LIPA on seed-mean deltas** (one test per species and slice, 9,999 permutations): 902 of 12,684 tests with raw p < 0.05, 50 after BH within slice (Gleicheniaceae hotspots: *Dicranopteris linearis*, *Sticherus* spp., *Gleichenia alpina*; *Alsophila colensoi* as low-high outlier on fronds), none after BH over all 72 slices.

## Status

Implemented and run (2026-12-10) on all 50 seeds (42–91; 56 prediction cells capped by the cutoff), both aggregations; notebook 04 executed with `AGGREGATION="seed_mean"` and outputs saved (heatmap `figures/lambda_signal_seed_mean.pdf`, 14 paired LIPA figures). Full run 933 s (per-seed lambda 384 s, per-seed LIPA 296 s, seed-mean lambda with 1,000 bootstrap replicates 243 s, seed-mean LIPA 5 s). The 30-seed interim summaries of 2026-12-09 are superseded.

Functional facts, not yet interpreted in the manuscript:

- **Per seed**: mean lambda ≤ 0.146 in every cell; only one cell has lambda significant in ≥ 50% of seeds. With BH within slices no species is in the same significant quadrant in ≥ 50% of seeds; with unadjusted p, 5 / 14 / 39 records reach 80% / 70% / 50%.
- **Seed mean**: 21 of 72 contrast × trait × bound cells have p < 0.05, all in contrasts that add the phylogeny (frond lengths, spore maximum, some spore minima); Base → Env has none (max lambda 0.25, min p 0.56); Phylo → Phylo_Env has none. Strongest: Base → Phylo_Env fertile-frond minimum 0.35 [0.30, 0.39], Base → Phylo fertile / sterile frond minimum 0.34 [0.29, 0.37] / 0.32 [0.28, 0.35]; frond maxima 0.18–0.25; spore maximum 0.19–0.30. `Systematic_Share` 0.01–0.32 (≈ 0.27–0.30 for phylogeny contrasts on fronds), so most per-seed variation is training noise.
- **Seed-mean LIPA**: 68 species records with BH within slice (12,684 tests), 0 with BH across all tests, 922 unadjusted. Retained records are Gleicheniaceae hotspots (*Dicranopteris linearis*, *Gleichenia*, *Sticherus*) and *Alsophila colensoi* / *Dicksonia lanata* low-high outliers.

Training variability (50 seeds, fertile-frond minimum, notebook 04 section 2b): between-seed Spearman correlation of the species deltas is 0.01–0.35 across all slices (0.29 for Base → Phylo fertile-frond minimum). Lambda of a single seed (median [5%, 95%]) is 0.10 [0.00, 0.26] for Base → Phylo and rises with the number of averaged seeds: 0.26 [0.18, 0.35] at 5, 0.30 [0.24, 0.35] at 10, 0.33 [0.29, 0.37] at 20, 0.34 with all 50; Base → Env and Phylo → Phylo_Env stay at 0. Single-seed lambda is therefore both unstable and attenuated by training noise.

Adopted multiple-testing family (decision 2026-12-10): BH within contrast × trait × bound on the seed-mean test (`p_adj`, notebook default); BH across all tests is reported only as a sensitivity check.

Results have not been written into the manuscript or the reviewer responses (R4.9 still says "Results remained consistent", which these numbers do not support for lambda magnitudes).
