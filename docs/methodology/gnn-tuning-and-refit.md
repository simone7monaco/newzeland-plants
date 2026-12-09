---
type: Research methodology
title: GNN hyperparameter tuning and outer-training refit
description: Joint (all-trait) tuning of PhyEnv-NN on held-out training species, the two searches run so far, the selected configuration and the final retraining on all outer-training cells.
tags: [training, tuning, validation, reviewer-response, R2.2, R4.7]
status: current
generated: {by: claude/opus-5.5}
sources:
  - {resource: ../../train.py, title: Selection, refit, --tuning_objective and --selection_only}
  - {resource: ../../tune_gnn.py, title: Joint Optuna tuning}
  - {resource: ../../tests/test_gnn_refit_and_tuning.py, title: Unit tests}
  - {resource: training-and-masking.md, title: Training, masking and prediction}
  - {resource: ../updates/ml-baselines.md, title: ML baseline tuning}
---

# GNN hyperparameter tuning and outer-training refit

## Why

The ML baselines were tuned per trait by inner cross-validation over held-out training species and refitted on all outer-training species. The GNN originally used one untuned configuration and kept its 15% inner-validation cells hidden from the final model. The changes below remove that asymmetry without changing the imputation method, folds, occlusion groups or evaluated cells.

## One configuration for all traits

PhyEnv-NN is a single multi-trait imputer, so `tune_gnn.py` selects **one** value per hyperparameter for the whole network. A per-trait configuration would turn it into six separate models and is not used.

| Hyperparameter | Search space | Original default | First search | Held-out search (current default) |
|---|---|---|---|---|
| `hidden_channels` | 64, 128, 150, 256 | 150 | 256 | **128** |
| `num_layers` | 1, 2, 3 as searched (1 and 2 then built the same two-layer network) | 2 | 2 | **1** as searched = **2** after the layer-count fix (two layers) |
| `dropout` | 0.0–0.6, step 0.1 | 0.4 | 0.1 | **0.1** |
| `lr` | 1e-4–1e-2, log-uniform | 1e-3 | 9.41e-3 | **4.08e-4** |
| `weight_decay` (Adam L2) | 0, 1e-5, 1e-4, 1e-3 | 0 | 0 | **0** |
| `mask_ratio` (training mask) | 0.10–0.60, step 0.05 | 0.15 | 0.25 | **0.10** |
| `visible_loss_weight` | 0, 0.1, 0.2, 0.5 | 0.2 | 0.1 | **0.0** |

Fixed in both searches: the median-threshold phylogenetic graph, attention-mean environment message and no species skip connection (the architecture before 2026-12-02), GATv2Conv with four heads, 1,000-epoch limit with cosine annealing, per-trait Huber loss, 15% inner-validation mask for epoch selection, paired occlusion, full model (environment and phylogeny). The chosen configuration is applied to every input configuration of the ablation, so the four GNN configurations keep matched capacity and training settings.

## Tuning objectives

`tune_gnn.py` runs `train.py --selection_only` on each of five outer folds of tuning seed 7 (not a benchmark seed); the trial score is the mean over folds. Trials are proposed by multivariate TPE (12 random start-up trials per worker, per-worker sampler seeds) and pruned by a median rule after each fold. The current launcher queues two reference configurations (the original defaults and the first search's winner). The first search predated the second reference and queued only the original defaults.

Two objectives are implemented (`--tuning_objective` in `train.py`, `--objective` in `tune_gnn.py`):

- **`species_holdout` (default, used for the held-out search).** Within each outer training set, 20% of the species are held out, and the network is fitted on the rest with the same epoch selection and refit. Every trait group of the held-out species is hidden in turn, as at test time, and the normalized MSE is averaged over traits and bounds. This is the task the ML inner cross-validation solves. Outer-test species are never used.
- **`validation_cells` (first search).** The lowest loss on random inner-validation cells of the outer-training species, with the species' other traits visible. This scores a different task from the benchmark.

**Limitation.** Each species belongs to the outer-training set of four of the five tuning folds, so the selection uses the training values of the whole cohort, although never through a test prediction. The benchmark is therefore not fully nested. This is the same limitation as the fixed ML hyperparameters (`hyperparameters.yaml`).

## Searches run so far

Both searches used 65 trials in total (including reference trials), on GPUs 0 and 1 with six worker processes (three per GPU, two threads each), launched with `tune_gnn.py --seed 7`. Study databases and logs are in `results/` and are not committed.

**1. First search, `validation_cells` (`results/gnn_tuning_gpu/`, 46 complete, 19 pruned).** Best trial 60: mean loss 0.2153 vs 0.2285 for the original defaults. Its configuration was set as the default and benchmarked on seeds 42–46, 50 and 51 (182 common species; see the log). It was **worse** than the previous GNN on the stipe outputs of the full and phylogeny-only configurations (6–7 of 7 seeds for the full model), and one seed-51 Alt min prediction diverged (5,645 m). The validation-cell objective therefore did not identify settings that help the benchmark task.

**2. Held-out search, `species_holdout` (`results/gnn_tuning_holdout/`, 55 complete, 10 pruned).** Best trial 55 (score 0.608, lower is better):

| | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|
| Trial 55 (selected) | 0.573 | 0.690 | 0.672 | 0.507 | 0.596 | **0.608** |
| Original defaults | 0.822 | 0.740 | 0.733 | 0.533 | 0.630 | 0.692 |
| First-search winner | 0.809 | 0.885 | 1.161 | 0.692 | 0.614 | 0.832 |

The six best trials all use `num_layers` 1 (the same two-layer network as 2), 128 hidden units, a learning rate of 1.5e-4–6e-4, dropout 0–0.1 and a training mask of 0.10–0.20. Their scores are within 0.013 of each other. The visible-entry weight is not identified (0–0.5 among them). The selected learning rate is close to the lower end of the search range.

## Selected configuration and benchmark

The selected configuration (trial 55) is the default of `train.py`: hidden 128, two attention layers per graph network (`--num_layers 2` since the 2026-12-02 layer-count fix; searched as 1), dropout 0.1, learning rate 4.08e-4, weight decay 0, training mask 0.10, visible weight 0.0. The benchmark of this configuration (seeds 42–61; seed 53 is incomplete: its phylogeny-only and no-input GNN jobs are missing) is in `benchmark_results_gnn_holdout/`, where the ML and statistical baselines are hard-linked from `benchmark_results/` (see [benchmark protocol](../experiments/benchmark-protocol.md)). That benchmark used the pre-2026-12-02 architecture.

**Architecture change on 2026-12-02.** The k = 10 nearest-relative phylogenetic graph, the species skip connection and the environment spread ([graph and model](graph-and-model.md)) are now defaults. The hyperparameters above were selected for the earlier architecture. The search was rerun on the revised architecture (below); the search space is unchanged (`num_layers` 1, 2, 3 now means three distinct depths; `phylo_k`, the environment message, the skip connection and the missingness indicators are fixed).

## Search on the revised architecture (2026-12-02)

`tune_gnn.py --output-dir results/gnn_tuning_v2 --n-trials 65 --threads 2 --seed 7 --objective species_holdout --workers 3`, plus three extra workers on a second GPU; the three reference configurations (`CURRENT_DEFAULTS`, `FIRST_SEARCH_BEST`, `HOLDOUT_SEARCH_BEST`) were enqueued first. At the first snapshot 62 trials had completed and 6 were pruned, with 2 still running; the study database checked on 2026-12-09 holds 70 trials (3 reference configurations + 67 sampled): 64 completed and 6 pruned. The two late trials (68, 69) finished with losses above the winner's (trial 68: 0.505, fourth best; it was not part of the seed 101–105 re-evaluation), so the selection of trial 37 is unchanged.

| Configuration | Held-out-species loss (5 folds, mean) |
|---|---|
| Selected, trial 37: hidden 128, **1 layer**, dropout 0.1, lr 1.50e-3, weight decay 0, mask 0.10, visible 0.1 | **0.483** |
| Previous default (`HOLDOUT_SEARCH_BEST`, two layers, lr 4.08e-4) | 0.520 |
| Older defaults (hidden 150, dropout 0.4) | 0.559 |
| First-search best | 0.659 |

Per-fold losses of the winner: 0.474, 0.581, 0.515, 0.441, 0.405. The winner is the only one-layer trial near the top: the next seven trials (0.496–0.513) all use two layers, hidden 128 and mask 0.10–0.15. Best loss by depth: 0.483 (1 layer, 20 trials), 0.496 (2 layers, 40), 0.552 (3 layers, 2). The margin of the winner over the best two-layer trial (0.013) is small, comparable to the fold spread. **Seed robustness check (2026-12-03).** Because the margin was small, the six best trials and the previous default were rescored on five further split seeds (101–105, disjoint from tuning seed 7 and benchmark seeds 42–61), with the same objective, env+phylo inputs, paired occlusion and all five folds, without pruning (`diagnostics/gnn_candidate_reeval.py`, output `results/gnn_candidate_reeval/`).

| Candidate | 101 | 102 | 103 | 104 | 105 | Mean | SD | Mean rank |
|---|---|---|---|---|---|---|---|---|
| trial 37 (1 layer) | 0.449 | 0.548 | 0.471 | 0.472 | 0.480 | **0.484** | 0.038 | 3.4 |
| trial 65 | 0.434 | 0.539 | 0.507 | 0.458 | 0.492 | 0.486 | 0.041 | 2.4 |
| trial 47 | 0.472 | 0.544 | 0.483 | 0.440 | 0.513 | 0.490 | 0.040 | 3.6 |
| trial 36 | 0.449 | 0.544 | 0.522 | 0.454 | 0.497 | 0.493 | 0.042 | 3.4 |
| trial 54 | 0.464 | 0.557 | 0.495 | 0.459 | 0.494 | 0.494 | 0.039 | 4.4 |
| previous default | 0.457 | 0.559 | 0.516 | 0.458 | 0.521 | 0.502 | 0.044 | 5.2 |
| trial 59 | 0.438 | 0.560 | 0.531 | 0.466 | 0.521 | 0.503 | 0.050 | 5.6 |

Differences between seeds (about 0.1) exceed those between candidates (about 0.02). Trial 37 has the lowest mean and the smallest SD and was kept; trial 65 (two layers, dropout 0.3) is practically tied (0.002 higher, better on 3 of 5 seeds). The previous default is consistently near the bottom. Trial 37 is the `train.py` default and `tune_gnn.SELECTED`. The benchmark of this configuration has not been run.

## Refit on all outer-training cells

With `--refit_outer_train true` (default), each fold runs in two stages:

1. **Selection.** Normalization is fitted with the inner-validation cells excluded, the network is trained with those cells hidden, and the epoch with the lowest inner-validation loss is selected. Conformal residual bounds and the calibration-stage safeguard counts are computed by this selected model on the validation cells and saved as `fold_k/conformal_calibration.csv`.
2. **Refit.** Normalization is refitted on all outer-training observations; the network restarts from the **same initialization** and is trained on all outer-training cells (no validation mask) for the selected number of epochs (`selected_epoch + 1`), with the same optimizer and the cosine schedule still spanning the configured epoch limit. The final state is the evaluated and saved model (`best_model_k.pth`).

The test protocol is unchanged: the refitted model runs on the full graph with the target group hidden for all test species. Test species never enter either stage. `fold_k/training_summary.csv` records the selected epoch, the best validation loss, the number of validation cells and the refit epochs.

The conformal bounds come from the selection model, not from the refitted one, because the refitted model has seen the validation cells. Their coverage for the refitted model is therefore approximate. Loading a refitted checkpoint (`--load_checkpoint`) reads the saved `conformal_calibration.csv` and fails if it is missing. `--refit_outer_train false` restores the earlier behaviour, where the selected checkpoint itself is evaluated.

No ensembling is used: each fold produces one network.

## Commands

```sh
micromamba run -n r-baselines bash -c 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; exec .venv/bin/python tune_gnn.py --output-dir results/gnn_tuning_holdout --n-trials 60 --workers 3 --threads 2 --seed 7'
```

Outputs: `study.db`, `trials.csv` (all trials with per-fold losses), `best_params.yaml`, `worker_*.log`. Extra workers can be attached to the same study with `--worker --worker-index N` (used for the second GPU; the runner's launcher only starts `--workers` processes).

The study database was checked on 2026-11-30: 55 completed and 10 pruned trials. The saved `best_params.yaml` export reports only 54 completed trials and is stale by one completion; its winning configuration and score agree with the database.
