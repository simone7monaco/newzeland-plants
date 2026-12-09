"""Joint hyperparameter tuning of PhyEnv-NN on inner-validation cells only.

One configuration is selected for the whole network, i.e. for all traits
together: the model is a single multi-trait imputer, so a per-trait
configuration would not be a valid imputation method.

Objective
---------
For every outer fold of a dedicated tuning seed, ``train.py`` is run with
``--selection_only``: the network is trained on the outer-training species
with the inner-validation cells hidden, and the lowest inner-validation loss
(normalized, per-trait-averaged Huber loss over all traits and bounds) is
returned. The trial score is the mean over folds. Outer-test cells are never
predicted or scored, so no test target enters the selection. The tuning seed
should not be one of the benchmark seeds; the selected configuration is then
fixed for every seed and every input configuration of the benchmark.

Limitation: each species is in the outer-training set of four of the five
tuning folds, so the selection uses the training values of the whole cohort.
It is therefore not a fully nested estimate (the same limitation as the fixed
ML-baseline hyperparameters).

Trials run in parallel worker processes that share an SQLite Optuna storage,
so an interrupted study can be resumed with the same command.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import optuna
import yaml

# Joint search space (one value per hyperparameter for the whole network).
SEARCH_SPACE = {
    'hidden_channels': ('categorical', [64, 128, 150, 256]),
    'num_layers': ('categorical', [1, 2, 3]),
    'dropout': ('float', 0.0, 0.6, 0.1),
    'lr': ('log', 1e-4, 1e-2),
    'weight_decay': ('categorical', [0.0, 1e-5, 1e-4, 1e-3]),
    'mask_ratio': ('float', 0.1, 0.6, 0.05),
    'visible_loss_weight': ('categorical', [0.0, 0.1, 0.2, 0.5]),
}

# The configuration currently used in the benchmark; evaluated as trial 0.
CURRENT_DEFAULTS = {
    'hidden_channels': 150, 'num_layers': 2, 'dropout': 0.4, 'lr': 1e-3,
    'weight_decay': 0.0, 'mask_ratio': 0.15, 'visible_loss_weight': 0.2,
}

# Selected by the first search (validation_cells objective, 2026-11-27).
FIRST_SEARCH_BEST = {
    'hidden_channels': 256, 'num_layers': 2, 'dropout': 0.1, 'lr': 0.009410218921736751,
    'weight_decay': 0.0, 'mask_ratio': 0.25, 'visible_loss_weight': 0.1,
}
# Selected by the species-holdout search (2026-11-29, trial 55): the benchmark configuration.
HOLDOUT_SEARCH_BEST = {
    # Searched as num_layers=1, which built two attention layers before the
    # 2026-12-02 fix; num_layers=2 is the same network under the fixed meaning.
    'hidden_channels': 128, 'num_layers': 2, 'dropout': 0.1, 'lr': 0.0004078395869266273,
    'weight_decay': 0.0, 'mask_ratio': 0.10, 'visible_loss_weight': 0.0,
}
# Selected by the 2026-12-02 search on the revised architecture (k-nearest graph, skip
# connection, environment spread, missingness indicators): trial 37, results/gnn_tuning_v2.
# Confirmed against the five next-best trials and the previous default on split seeds 101-105
# (diagnostics/gnn_candidate_reeval.py, 2026-12-03): best mean loss, 0.484.
SELECTED = {
    'hidden_channels': 128, 'num_layers': 1, 'dropout': 0.1, 'lr': 0.0015030391980482283,
    'weight_decay': 0.0, 'mask_ratio': 0.10, 'visible_loss_weight': 0.1,
}
REFERENCE_CONFIGURATIONS = (CURRENT_DEFAULTS, FIRST_SEARCH_BEST, HOLDOUT_SEARCH_BEST)


def sample(trial: optuna.Trial) -> dict:
    params = {}
    for name, spec in SEARCH_SPACE.items():
        if spec[0] == 'categorical':
            params[name] = trial.suggest_categorical(name, spec[1])
        elif spec[0] == 'float':
            params[name] = trial.suggest_float(name, spec[1], spec[2], step=spec[3])
        elif spec[0] == 'log':
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        else:
            raise ValueError(spec)
    return params


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=Path('results/gnn_tuning'))
    parser.add_argument('--study-name', default='phyenv_joint')
    parser.add_argument('--n-trials', type=int, default=60, help='Total number of completed or pruned trials')
    parser.add_argument('--workers', type=int, default=4, help='Parallel worker processes')
    parser.add_argument('--threads', type=int, default=4, help='Torch threads per worker')
    parser.add_argument('--seed', type=int, default=7, help='Tuning seed for the outer folds (not a benchmark seed)')
    parser.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--use-env-features', default='true')
    parser.add_argument('--use-phylo-features', default='true')
    parser.add_argument('--occlusion-protocol', default='paired', choices=['paired', 'individual'])
    parser.add_argument('--split-strategy', default='random')
    parser.add_argument('--objective', default='species_holdout', choices=['species_holdout', 'validation_cells'],
                        help='species_holdout (default): held-out inner species with each trait group hidden, as the '
                             'ML inner CV; validation_cells: best loss on random inner-validation cells')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker-index', type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def storage_url(args) -> str:
    return f"sqlite:///{(args.output_dir / 'study.db').resolve()}"


def create_study(args, load_only: bool = False) -> optuna.Study:
    # Distinct sampler seeds per worker, otherwise parallel workers propose identical trials.
    sampler = optuna.samplers.TPESampler(seed=1000 * args.seed + args.worker_index, multivariate=True, n_startup_trials=12)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    storage = optuna.storages.RDBStorage(storage_url(args), engine_kwargs={'connect_args': {'timeout': 120}})
    if load_only:
        return optuna.load_study(study_name=args.study_name, storage=storage, sampler=sampler, pruner=pruner)
    return optuna.create_study(study_name=args.study_name, storage=storage, sampler=sampler, pruner=pruner,
                               direction='minimize', load_if_exists=False)


def objective(trial: optuna.Trial, args) -> float:
    import pytorch_lightning as pl
    import train

    params = sample(trial)
    losses = []
    for step, k in enumerate(args.folds):
        train_args = train.get_args([
            '--k', str(k), '--seed', str(args.seed), '--epochs', str(args.epochs),
            '--split_strategy', args.split_strategy,
            '--use_env_features', args.use_env_features, '--use_phylo_features', args.use_phylo_features,
            '--occlusion_protocol', args.occlusion_protocol,
            '--selection_only', 'true', '--tuning_objective', args.objective, '--compute_xai', 'false', '--save_model', 'false',
            '--output_dir', str(args.output_dir / 'trials' / f'trial_{trial.number}'),
        ])
        for name, value in params.items():
            setattr(train_args, name, value)
        pl.seed_everything(args.seed + k, verbose=False)
        loss = train.main(train_args, tester=None)
        losses.append(loss)
        trial.set_user_attr(f'fold_{k}_validation_loss', loss)
        running = sum(losses) / len(losses)
        trial.report(running, step)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return sum(losses) / len(losses)


def run_worker(args) -> None:
    import torch
    torch.set_num_threads(args.threads)
    study = create_study(args, load_only=True)
    stop = optuna.study.MaxTrialsCallback(
        args.n_trials, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED))
    study.optimize(lambda trial: objective(trial, args), callbacks=[stop], catch=())


def export(args, study: optuna.Study) -> None:
    frame = study.trials_dataframe()
    frame.to_csv(args.output_dir / 'trials.csv', index=False)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        print('No completed trials.')
        return
    best = study.best_trial
    baseline = next((t for t in complete if t.params == CURRENT_DEFAULTS), None)
    summary = {
        'study': args.study_name,
        'tuning_seed': args.seed,
        'folds': args.folds,
        'epochs': args.epochs,
        'inputs': {'use_env_features': args.use_env_features, 'use_phylo_features': args.use_phylo_features},
        'occlusion_protocol': args.occlusion_protocol,
        'objective': args.objective,
        'n_complete': len(complete),
        'n_pruned': sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        'best_trial': best.number,
        'best_value': best.value,
        'best_params': best.params,
        'best_fold_losses': {k: v for k, v in best.user_attrs.items()},
        'previous_defaults': CURRENT_DEFAULTS,
        'previous_defaults_value': baseline.value if baseline is not None else None,
        'first_search_best': FIRST_SEARCH_BEST,
        'first_search_best_value': next((t.value for t in complete if t.params == FIRST_SEARCH_BEST), None),
        'holdout_search_best': HOLDOUT_SEARCH_BEST,
        'holdout_search_best_value': next((t.value for t in complete if t.params == HOLDOUT_SEARCH_BEST), None),
    }
    with open(args.output_dir / 'best_params.yaml', 'w') as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    print(json.dumps(summary, indent=2, default=str))


def main() -> None:
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        run_worker(args)
        return
    study = create_study(args)
    alive = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.WAITING, optuna.trial.TrialState.RUNNING)
    for reference in REFERENCE_CONFIGURATIONS:
        if not any(t.params == reference and t.state in alive for t in study.trials):
            # Score the reference configurations first, as a yardstick for the tuned
            # one (again after a resume if an earlier attempt failed or was interrupted).
            study.enqueue_trial(reference)
    with open(args.output_dir / 'tuning_args.json', 'w') as handle:
        json.dump({k: str(v) for k, v in vars(args).items()}, handle, indent=2)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1')
    workers = []
    def n_waiting():
        return sum(t.state == optuna.trial.TrialState.WAITING for t in study.get_trials(deepcopy=False))

    for index in range(args.workers):
        waiting_before = n_waiting()
        log = open(args.output_dir / f'worker_{index}.log', 'a')
        workers.append((subprocess.Popen([sys.executable, __file__, *sys.argv[1:], '--worker', '--worker-index', str(index)],
                                         stdout=log, stderr=subprocess.STDOUT, env=env), log))
        # SQLite storage can hand an enqueued trial to two workers that start
        # together: while trials are queued, let each worker take one before the next starts.
        while waiting_before and workers[-1][0].poll() is None and n_waiting() >= waiting_before:
            time.sleep(2)
    failed = False
    for process, log in workers:
        failed |= process.wait() != 0
        log.close()
    export(args, create_study(args, load_only=True))
    if failed:
        raise SystemExit('At least one worker failed; see worker_*.log.')


if __name__ == '__main__':
    main()
