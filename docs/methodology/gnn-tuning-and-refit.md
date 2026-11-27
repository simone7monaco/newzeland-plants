---
type: Research methodology
title: GNN hyperparameter tuning and outer-training refit
description: Joint (all-trait) inner-validation tuning of PhyEnv-NN and the final retraining on all outer-training cells for the selected number of epochs.
tags: [training, tuning, validation, reviewer-response, R2.2, R4.7]
status: current
generated: {by: claude/opus-5.5}
sources:
  - {resource: ../../train.py, title: Selection, refit and --selection_only}
  - {resource: ../../tune_gnn.py, title: Joint Optuna tuning}
  - {resource: ../../tests/test_gnn_refit_and_tuning.py, title: Unit tests}
  - {resource: training-and-masking.md, title: Training, masking and prediction}
  - {resource: ../updates/ml-baselines.md, title: ML baseline tuning}
---

# GNN hyperparameter tuning and outer-training refit

## Why

The ML baselines were tuned per trait by inner cross-validation and refitted on all outer-training species. The GNN used one untuned configuration chosen for an earlier cohort and protocol, and the 15% inner-validation cells stayed hidden from its final model. These are asymmetries in favour of the baselines (see the [fairness check in the log](../log.md)). The two changes below remove them without changing the imputation method, the folds, the occlusion groups or the evaluated cells.

## One configuration for all traits

PhyEnv-NN is a single multi-trait imputer: one network reconstructs every trait from the others. A per-trait configuration (as for the per-trait ML regressors) would turn it into six separate models and is therefore not used. `tune_gnn.py` selects **one** value per hyperparameter for the whole network.

| Hyperparameter | Search space | Previous default | Selected (current default) |
|---|---|---|---|
| `hidden_channels` | 64, 128, 150, 256 | 150 | 256 |
| `num_layers` | 1, 2, 3 | 2 | 2 |
| `dropout` | 0.0–0.6, step 0.1 | 0.4 | 0.1 |
| `lr` | 1e-4–1e-2, log-uniform | 1e-3 | 9.41e-3 |
| `weight_decay` (Adam L2) | 0, 1e-5, 1e-4, 1e-3 | 0 | 0 |
| `mask_ratio` (training mask) | 0.10–0.60, step 0.05 | 0.15 | 0.25 |
| `visible_loss_weight` | 0, 0.1, 0.2, 0.5 | 0.2 | 0.1 |

Fixed: GATv2Conv with four heads, 1,000-epoch limit with cosine annealing, per-trait Huber loss, 15% inner-validation mask, paired occlusion, full model (environment and phylogeny). The chosen configuration is applied to every input configuration of the ablation, so the four GNN configurations keep matched capacity and training settings.

**Objective.** For each of the five outer folds of a dedicated tuning seed, `train.py --selection_only` trains on the outer-training species with the inner-validation cells hidden and returns the lowest inner-validation loss (normalized, per-trait-averaged Huber loss over all traits and both bounds). The trial score is the mean over the five folds. Outer-test cells are never predicted or scored during tuning. Trials are proposed by multivariate TPE (12 random start-up trials per worker; per-worker sampler seeds) and pruned by a median rule after each fold. The previous defaults are scored as trial 0 for reference.

**Limitation.** Each species belongs to the outer-training set of four of the five tuning folds, so the selection uses the training values of the whole cohort, although never through a test prediction. The benchmark that uses the selected configuration is therefore not fully nested. This is the same limitation as the fixed ML hyperparameters (`hyperparameters.yaml`); the tuning seed (7) is not a benchmark seed.

Command (resumable; SQLite study in the output directory):

```sh
micromamba run -n r-baselines bash -c 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; exec .venv/bin/python tune_gnn.py --output-dir results/gnn_tuning_gpu --n-trials 60 --workers 3 --threads 2 --seed 7'
```

Outputs: `study.db`, `trials.csv` (all trials with per-fold losses), `best_params.yaml` (selected configuration, its fold losses and the reference score of the previous defaults), `worker_*.log`.

## Refit on all outer-training cells

With `--refit_outer_train true` (default), each fold runs in two stages:

1. **Selection.** As before: normalization is fitted with the inner-validation cells excluded, the network is trained with those cells hidden, and the epoch with the lowest inner-validation loss is selected. Conformal residual bounds and the calibration-stage safeguard counts are computed by this selected model on the validation cells and saved as `fold_k/conformal_calibration.csv`.
2. **Refit.** Normalization is refitted on all outer-training observations; the network restarts from the **same initialization** and is trained on all outer-training cells (no validation mask) for the selected number of epochs (`selected_epoch + 1`), with the same optimizer and the cosine schedule still spanning the configured epoch limit, so the learning-rate trajectory matches the selection run. The final state is the evaluated and saved model (`best_model_k.pth`).

The test protocol is unchanged: the refitted model runs on the full graph with the target group hidden for all test species. Test species never enter either stage. `fold_k/training_summary.csv` records the selected epoch, the best validation loss, the number of validation cells and the refit epochs.

The conformal bounds come from the selection model, not from the refitted one, because the refitted model has seen the validation cells. Their coverage for the refitted model is therefore approximate, not guaranteed. Loading a refitted checkpoint (`--load_checkpoint`) reads the saved `conformal_calibration.csv` and fails if it is missing. `--refit_outer_train false` restores the previous behaviour, where the selected checkpoint itself is evaluated.

No ensembling is used: each fold produces one network.

## Status

Implemented, unit-tested (refit defaults, schedule, search space) and **run once** (2026-11-27) on GPU 0 with the command above plus three additional workers (`--worker --worker-index 3/4/5`) attached to the same study; output in `results/gnn_tuning_gpu/` (not committed).

- 65 trials finished: 46 complete, 19 pruned.
- Best trial 60: mean inner-validation loss **0.2153** (folds 0.218, 0.191, 0.266, 0.210, 0.191). Previous defaults (trial 0): **0.2285**, about 6% higher.
- The top five trials agree: two layers, no weight decay, `visible_loss_weight` 0.1, dropout 0–0.1, mostly hidden size 256, learning rate 3e-3–9e-3, mask ratio 0.20–0.40. Their scores differ by less than 0.002, so the selected values within these ranges are not sharply identified.
- The selected learning rate (9.41e-3) lies near the upper end of the search range (1e-2).

These values are now the `train.py` defaults (learning rate rounded to 9.41e-3). They are a validation-loss selection only: no benchmark has yet been run with the tuned configuration and the refit, so no test-set improvement is claimed. Earlier benchmark results were produced with the previous defaults and without the refit.
