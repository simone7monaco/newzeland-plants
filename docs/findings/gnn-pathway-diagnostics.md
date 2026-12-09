---
type: Research finding
title: Why the GNN underuses environment and phylogeny
description: Diagnostics of the environmental and phylogenetic pathways of the tuned PhyEnv-NN, explaining its gap to the tree-based baselines, with candidate fixes.
tags: [diagnostics, gnn, environment, phylogeny, graph, oversmoothing]
status: draft
generated: {by: claude/opus-5.5}
sources:
  - {resource: ../../models.py, title: TraitsPredictor and GNN}
  - {resource: ../../loader.py, title: Species graph construction (median-distance threshold)}
  - {resource: ../../ml_baselines.py, title: species_environment_summary used by the ML baselines}
  - {resource: ../../diagnostics/gnn_graph_signal.py, title: Graph statistics and phylogenetic signal}
  - {resource: ../../diagnostics/gnn_environment_signal.py, title: Altitude against elevation summaries}
  - {resource: ../../diagnostics/gnn_location_missingness.py, title: Missing location covariates}
  - {resource: ../../diagnostics/gnn_pathway_ablation.py, title: Inference-time pathway ablations}
  - {resource: ../../diagnostics/gnn_location_missingness_origin.py, title: Origin of missing location covariates}
  - {resource: ../../diagnostics/gnn_knn_graph_signal.py, title: k-nearest-relative graph degrees and signal}
  - {resource: ../../diagnostics/gnn_seed_compare.py, title: One-seed comparison of scratch GNN runs with the benchmark}
  - {resource: ../methodology/gnn-tuning-and-refit.md, title: Tuned configuration}
---

# Why the GNN underuses environment and phylogeny

Status: diagnostics run on 2026-12-02 on the benchmark checkpoints of the earlier architecture. Fixes 1, 2, 3 and 5 were then implemented the same day and checked on seed 42 ([below](#implementation-and-seed-42-check-2026-12-02)); fix 4 (missing-value indicators) was added afterwards and only smoke-tested. The benchmark has not been rerun with the revised model.

## Context

On the 12 seeds complete in both benchmark folders (182 common species; Alt min and Spore left out because every model scores about the same on them), the tuned GNN is behind RF and XGBoost in every input configuration (mean NRMSE-IQR over the 9 other outputs: GNN 1.11–1.13, XGBoost 0.99–1.09, RF 1.03–1.09, MLP with phylogeny 0.95). The largest gaps are Alt max with environment (GNN 0.735, RF 0.45) and the frond minima with phylogeny (GNN 1.95, MLP 1.38, Phylo NN 1.55). Adding environment or phylogeny barely helps the GNN, and on some outputs it hurts.

## Finding 1 — the phylogenetic graph is almost complete

`loader.py` connects every pair of species whose patristic distance is below the **median** of all pairwise distances. Half of all pairs are therefore edges: 16,496 directed edges among 189 species, median degree 122 (10th percentile 5), 8 isolated species (not in the tree).

Consequences, measured on the full cohort:

- **No local signal on the edges.** The mean of a trait over a species' graph neighbours is uncorrelated with the species' own value (Spearman ρ between −0.15 and 0.15 for stipes and fronds; −0.4 to −0.5 for altitude and spore, a leave-one-out artefact of averaging over most of the cohort). The mean over the 5 nearest species in the Node2Vec phylogenetic embedding gives ρ = 0.41–0.48 for stipes and fronds. The signal that Phylo NN and the ML models exploit is there, but the graph does not carry it.
- **The species' own representation is drowned.** In the trained env+phylo model (seed 42, five folds), the attention weight of a test species on itself has a median of **0.014** (90th percentile 0.14) against a median in-degree of 123. Whatever is specific to the species (its own visible traits, its environment message, its embedding) is averaged with about 120 other species at every layer.

## Finding 2 — the trained env+phylo model ignores the environment

Inference-time ablations on the trained checkpoints (seed 42, five folds; normalized-scale MSE of test species with each trait group hidden, so 1.0 ≈ predicting the training mean):

| Variant (env+phylo model) | Mean over outputs | Alt max | Ferstipe max | FertileFrond min |
|---|---|---|---|---|
| Full model | 0.572 | 0.982 | 0.253 | 0.398 |
| Environment message set to zero | 0.571 | 0.984 | 0.248 | 0.401 |
| Phylogenetic edges replaced by self-loops | 0.610 | 0.986 | 0.313 | 0.460 |
| Phylogenetic embeddings set to zero | 0.586 | 0.977 | 0.276 | 0.426 |

Removing the environment changes nothing. Alt max stays at the level of a constant prediction, although the occurrence-weighted mean elevation of a species' clusters alone correlates with its Alt max at ρ = 0.75 (mean + 2 SD: 0.77). The model does rely on the phylogenetic edges, because it was trained with them.

The env-only model (no phylogenetic edges, so each species only attends to itself) **does** use the environment: mean 0.518 → 0.540 and Alt max 0.886 → 0.941 when it is removed. It is also better overall than the env+phylo model on this seed (0.518 vs 0.572), matching the benchmark, where the env-only GNN is the best GNN configuration.

So the environment pathway works, but the dense species graph washes its output out. Finding 1 is the main cause of Finding 2.

## Finding 3 — secondary issues

- **The environment message is an attention-weighted mean.** The bipartite GATConv averages the location embeddings, and its attention is close to uniform: the effective number of attended locations is 87–95% of the degree (median degree 22). The ML baselines get the occurrence-weighted **mean and SD** of each covariate plus the number of occupied clusters. A mean cannot express the spread, which also predicts Alt max (ρ = 0.61 for the SD, 0.59 for the cluster count). Even the env-only GNN (Alt max 0.886 normalized; 0.685 NRMSE-IQR in the benchmark) remains far from RF (0.45).
- **Missing location covariates are filled with 0 without an indicator.** 10 of the 50 clusters lack some covariates. After normalization these become the training mean, so those clusters look average. The ML summaries skip missing values instead.

  **Why they are missing** (`diagnostics/gnn_location_missingness_origin.py`). The missingness is geographic, not random: all 10 clusters are outlying islands outside the extent of the national layers.

  | Cluster | Centroid (lon, lat) | Probable island group | Species | Missing |
  |---|---|---|---|---|
  | 1 | 158.85, −54.66 | Macquarie (Australia) | 0 | soil 10/10, population |
  | 2 | 178.80, −49.71 | Antipodes / Bounty | 5 | soil 10/10 |
  | 3 | −178.45, −30.26 | southern Kermadecs (Macauley, Curtis) | 11 | climate 29/29, elevation, soil 10/10, population |
  | 4 | −177.95, −29.26 | Raoul (Kermadecs) | 23 | soil 10/10, population |
  | 5 | 169.10, −52.53 | Campbell | 16 | soil 10/10 |
  | 6 | 167.94, −29.08 | Norfolk (Australia) | 15 | soil 10/10, population |
  | 7 | 166.60, −48.01 | Snares | 3 | soil 10/10 |
  | 9 | 172.10, −34.16 | Three Kings | 9 | soil 3/10, population |
  | 11 | −176.49, −43.95 | Chatham | 75 | soil 10/10 |
  | 13 | 166.12, −50.69 | Auckland Islands | 37 | soil 10/10, population |

  The soil rasters cover mainland New Zealand only, the population-density raster misses most outlying islands, and the 2.5′ WorldClim grid has no land cell at the small southern Kermadec islands. 116 of the 189 species occupy at least one of these clusters (Chatham alone hosts 75); for 6 species every occupied cluster lacks soil data. Mean-filling therefore gives subantarctic and subtropical islands the soil profile of an average mainland cluster, and it reaches most species' environmental messages. Because the missingness follows geography, an indicator is the appropriate fix. **Implemented 2026-12-02 (after the seed-42 check below):** one indicator per covariate is appended to the location encoder input (`--location_missing_indicators`, default true). Smoke-tested on one fold only; its effect has not been measured. The island identifications are from the centroid coordinates and should be checked against the cluster maps.
- **`--num_layers 1` builds two layers.** `models.GNN` always adds a first and a last attention layer, so 1 and 2 give the same network. The tuned default (`--num_layers 1`) is therefore a **two-layer** network per graph, and the search's layer dimension had only two distinct values. Docs and manuscript stated "one layer"; corrected on 2026-12-02.

## Candidate fixes (as proposed)

All keep the method: one multi-trait GNN over a phylogenetic species graph and a location graph, the same folds, masks and evaluation.

1. **Sparsify the phylogenetic graph (highest expected impact).** Connect each species to its k nearest relatives by patristic distance (for example k = 5–10), or use a much lower distance quantile, with the patristic distance kept as edge attribute. Treat k as a graph hyperparameter selected by the same held-out-species search. Test: rerun the pathway diagnostic, then the benchmark for a few seeds.
2. **Keep the species' own representation.** Add a residual (skip) connection around the species graph layers, or concatenate the pre-message representation before the output head, so own traits and the environment message cannot be averaged away. This is standard GNN practice, not an ensemble.
3. **Give the environment message the spread.** Aggregate the location embeddings with mean and standard deviation (or mean and max) instead of a single attention mean, and add the occurrence count. This matches the information the ML baselines receive.
4. **Missing-value indicators for location covariates**, as for the trait inputs.
5. **Fix the layer count** so that `num_layers` means the number of attention layers, and re-tune if it changes.

Fixes 1 and 2 address the main cause and can be tested independently. Each changes the model, so the benchmark must be rerun for the GNN (baselines unchanged, reusable by hard-links) and the tuning repeated if the defaults move.

## Implementation and seed-42 check (2026-12-02)

Implemented as defaults (see [graph and model](../methodology/graph-and-model.md)):

1. **k = 10 nearest-relative graph** (`--phylo_k 10`): ties at the tenth distance included, symmetrized, patristic distance kept as the (z-normalized) edge attribute. 3,312 directed edges, median degree 16 (10th–90th percentile 10–29, maximum 51), 7 isolated taxa (not in the tree). The graph-neighbour mean now tracks the species' own value: ρ = 0.42–0.69 for stipes and fronds, 0.26–0.29 for spores (median graph: −0.15 to 0.15). k = 5 gives slightly higher correlations (0.53–0.73) and k = 20 lower; k was fixed at 10 as requested and not tuned (`diagnostics/gnn_knn_graph_signal.py 5 10 20`).
2. **Skip connection** around the species graph network (`--species_residual true`).
3. **Environment spread**: attention mean, SD of the projected location embeddings over the occupied locations and log(1 + number of locations), combined by a linear layer (`--env_aggregation mean_std`).
4. Missing location covariates: inspected (above); indicators added afterwards, so the seed-42 check below does **not** include them.
5. **Layer count**: `--num_layers` now counts attention layers; the default was 2 (the earlier tuned depth) until the 2026-12-02 re-tuning selected 1.

The seed-42 checks above used the earlier hyperparameters (hidden 128, two layers, lr 4.08e-4, dropout 0.1, mask 0.10). The defaults were re-tuned afterwards ([tuning](../methodology/gnn-tuning-and-refit.md)); the checks were not repeated with the new configuration.

**Functional check, seed 42 only** (five folds, `train.py` defaults, run in a scratch directory; `diagnostics/gnn_seed_compare.py`). NRMSE-IQR on the 182 common species, mean over the 9 informative outputs (Alt min and Spore excluded):

| Model | Mean (9 outputs) | Alt max | FertileFrond min | SterileFrond min | SterileStipe min |
|---|---|---|---|---|---|
| Revised GNN, env+phylo | **0.927** | 0.552 | 1.369 | 1.362 | 1.632 |
| MLP, phylogeny only | 1.005 | 0.738 | 1.481 | 1.613 | 1.745 |
| XGBoost, phylogeny only | 1.010 | 0.693 | 1.698 | 1.744 | 1.618 |
| XGBoost, env+phylo | 1.017 | 0.459 | 1.815 | 1.860 | 1.633 |
| Random forest, env+phylo | 1.041 | 0.448 | 1.908 | 1.896 | 1.657 |
| Revised GNN, env only | 1.071 | 0.558 | 1.928 | 1.942 | 1.641 |
| Earlier GNN, env+phylo (benchmark) | 1.101 | 0.725 | 1.904 | 1.928 | 1.733 |
| Earlier GNN, env only (benchmark) | 1.119 | 0.687 | 1.997 | 2.016 | 1.700 |

Pathway ablation of the revised checkpoints (same protocol as Finding 2, normalized-scale MSE):

| Variant | Env+phylo model: mean | Alt max | Env-only model: mean | Alt max |
|---|---|---|---|---|
| Full model | 0.442 | 0.551 | 0.459 | 0.585 |
| Environment message set to zero | 0.484 | 0.932 | 0.505 | 0.915 |
| Phylogenetic edges replaced by self-loops | 0.461 | 0.541 | — | — |
| Phylogenetic embeddings set to zero | 0.476 | 0.525 | — | — |

The revised full model now uses the environment (it had no effect before: 0.572 vs 0.571) as well as the phylogenetic edges and embeddings, and its self-attention weight rose from 0.014 to 0.052 (median in-degree 17). Alt max is still behind RF and XGBoost with environment (0.55 vs 0.45).

These numbers come from **one seed**. They are a functional check, not a benchmark result: the 20-seed benchmark of the revised model, in a new folder with the baselines hard-linked, is needed before any claim. Re-tuning on the new architecture is also open.

## Limits

- Ablations are at inference on models trained with all pathways. They show what the trained model relies on, not what a model trained differently could learn.
- One seed (42) and five folds. The scores are on the normalized scale, not the benchmark's original-scale NRMSE-IQR.
- Correlations are on the full cohort and only show which information is available; they are not predictive scores.
