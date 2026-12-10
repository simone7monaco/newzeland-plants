---
type: Experimental protocol
title: Genus- and clade-blocked outer folds (GNN env+phylo)
description: Grouped species folds for the full GNN, run on shared seeds with the random-split benchmark and summarized by appendix notebook 03.
tags: [validation, generalization, grouped-folds, reviewer-R2.5, reviewer-R4.4]
status: running
generated: {by: claude/sonnet-5.5}
sources:
  - {resource: ../../loader.py, title: data_split genus and clade strategies}
  - {resource: ../../benchmark_results_grouped/lane.sh, title: Launch script}
  - {resource: ../../notebooks/03_appendix_grouped_splits.ipynb, title: Comparison with the random split}
---

# Genus- and clade-blocked outer folds

**Status (2026-12-09): launched, not finished; no results are reported here.** Reviewer items R2.5 and R4.4.

## Design

- Model: the full GNN only (environment + phylogeny, `train.py` defaults, paired occlusion, `--compute_xai false`). No baselines and no other input configurations are run on grouped folds, so the grouped comparison is GNN-only.
- Folds: `data_split(split_strategy='genus')` groups species by the genus prefix; `'clade'` splits the reconstructed FTOL tree recursively into monophyletic blocks (at least five, none larger than ⌈n/5⌉ species) and assigns unresolved taxa to singleton groups. Both use `GroupKFold(5)`.
- **Folds do not depend on the seed** (no randomness in `GroupKFold`); seeds change only initialisation and masking. Variation across seeds is training stochasticity, not fold sensitivity.
- The graph is transductive: test species remain in the graph with masked targets, as in the random split.
- Reference: env_phylo runs of `benchmark_results_gnn_v2` (random folds) for the same seeds; the comparison uses identical evaluated cells (checked by the notebook).
- Output: `benchmark_results_grouped/{genus,clade}/runs/seed_<s>/gnn/env_phylo/`, seeds 42–61 first (20), to be extended to 42–91 to match the 50-seed main benchmark (`lane.sh GPU FIRST LAST` skips completed runs).
- Launch: screen `grouped_gpu0`, GPU 0, one job at a time (`OMP_NUM_THREADS=4`); the main benchmark runs on GPU 1 (see [benchmark protocol](benchmark-protocol.md)).

## Fix needed to run clade folds

`data_split(..., 'clade')` read `data.tree_newick`, which the graph `Data` object did not carry (`AttributeError` at the first clade run, 2026-12-09). `PlantDataset.__getitem__` now sets `data.tree_newick`. Random and genus splits are unaffected. This changed the hash of `loader.py` recorded in the manifest of `benchmark_results_gnn_v2` while its 30-seed extension was running (see the log); a resume of that run through `run_benchmark.py` would be rejected by the manifest check.

## Analysis

`notebooks/03_appendix_grouped_splits.ipynb` applies the [evaluation cutoff](analysis-conventions.md) (35 of 118,692 evaluated cells capped, seeds 42–59, three strategies), reports the standard and robust altitude scale, and loads complete seeds common to all three strategies and shows fold structure (species and genera per fold, share of test species with a congener in training), NRMSE-IQR and original-unit errors per output, paired differences with species-level bootstrap intervals (seeds averaged so they are not treated as extra species; uncorrected for multiplicity), fold heterogeneity and observed-versus-predicted plots. Interpretation is left to the manuscript.

**Clade hidden (2026-12-10):** the notebook shows only `random` and `genus`. Clade runs remain on disk and can be shown again with `SHOW_CLADE = True` in the setup cell.
