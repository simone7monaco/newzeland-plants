"""Refit-on-outer-training defaults and the joint GNN tuning search space."""
import math
import unittest
from argparse import Namespace

import torch

import train
import tune_gnn


class RefitDefaultsTests(unittest.TestCase):
    def test_refit_is_the_default_and_can_be_disabled(self):
        self.assertTrue(train.get_args([]).refit_outer_train)
        self.assertFalse(train.get_args(['--refit_outer_train', 'false']).refit_outer_train)
        self.assertFalse(train.get_args([]).selection_only)

    def test_refit_follows_the_selection_learning_rate_schedule(self):
        # The cosine schedule spans --epochs in both runs, so the first n refit
        # epochs see exactly the learning rates of the first n selection epochs.
        args = Namespace(lr=1e-3, weight_decay=0.0, scheduler='cosine', epochs=50)
        rates = []
        for _ in range(2):
            model = torch.nn.Linear(2, 1)
            optimizer, scheduler = train.make_optimizer_and_scheduler(args, model)
            trace = []
            for _ in range(10):
                trace.append(optimizer.param_groups[0]['lr'])
                optimizer.step()
                scheduler.step()
            rates.append(trace)
        self.assertEqual(rates[0], rates[1])
        self.assertEqual(scheduler.T_max, args.epochs)


class JointTuningSpaceTests(unittest.TestCase):
    def test_search_space_is_a_single_network_configuration(self):
        # One value per hyperparameter for all traits: no trait-specific entries.
        for name in tune_gnn.SEARCH_SPACE:
            self.assertIn(name, vars(train.get_args([])))

    def test_previous_defaults_lie_in_the_search_space(self):
        for name, value in tune_gnn.CURRENT_DEFAULTS.items():
            kind, *spec = tune_gnn.SEARCH_SPACE[name]
            if kind == 'categorical':
                self.assertIn(value, spec[0])
            else:
                low, high = spec[0], spec[1]
                self.assertTrue(low <= value <= high, name)
                if kind == 'float':
                    steps = (value - low) / spec[2]
                    self.assertTrue(math.isclose(steps, round(steps), abs_tol=1e-9), name)


if __name__ == '__main__':
    unittest.main()
