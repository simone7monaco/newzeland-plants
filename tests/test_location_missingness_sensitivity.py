"""Missingness intervention preserves values, target masking and paired cells."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

from analysis_utils import AnalysisConsistencyError, load_location_missingness_sensitivity
from tester import location_missingness_sensitivity


class IdentityInverse:
    def inverse(self, data, **kwargs):
        return data


class FlagModel(torch.nn.Module):
    use_env_features = True
    location_missing_indicators = True
    occlusion_groups = [(0, 1)]

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, data):
        self.calls.append(data.clone())
        signal = data.spatial_global_missing.sum()
        value = torch.ones_like(data.species_x_min) * signal
        return value, value + 2


class MissingnessSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.data = Data(species_x_min=torch.ones(3, 2), species_x_max=torch.ones(3, 2) * 3,
                         traits_nanmask=torch.tensor([[False, False], [False, False], [True, False]]),
                         species_names=['a', 'b', 'c'], species_num_nodes=3,
                         spatial_global_data=torch.tensor([[0.], [2.]]),
                         spatial_global_missing=torch.tensor([[1.], [0.]]),
                         spatial_species_edge_index=torch.tensor([[0, 1], [1, 2]]))
        self.truth = {'min': self.data.species_x_min, 'max': self.data.species_x_max}

    def run_analysis(self, model=None):
        return location_missingness_sensitivity(
            model or FlagModel(), self.data, torch.tensor([1, 2]), ['Ferstipe', 'SterileStipe'],
            IdentityInverse(), self.truth, 'cpu')

    def test_paired_masked_intervention_and_original_scale_errors(self):
        model = FlagModel()
        result = self.run_analysis(model)
        self.assertEqual(len(result), 6)  # three observed cells, two bounds
        self.assertTrue(result.prediction_change.eq(-1).all())
        self.assertTrue(result.absolute_error_change.eq(1).all())
        self.assertTrue(result.loc[result.species.eq('b'), 'directly_exposed'].all())
        self.assertFalse(result.loc[result.species.eq('c'), 'directly_exposed'].any())
        for call in model.calls:
            self.assertTrue(torch.equal(call.spatial_global_data, self.data.spatial_global_data))
            self.assertTrue(torch.equal(call.spatial_species_edge_index, self.data.spatial_species_edge_index))
            self.assertTrue((call.species_x_min[1:] == 0).all())
            self.assertTrue(call.traits_nanmask[1:].all())
            self.assertTrue((call.species_x_min[0] == 1).all())
        self.assertEqual(self.data.spatial_global_missing.sum(), 1)

    def test_no_missingness_is_zero_and_legacy_model_is_skipped(self):
        self.data.spatial_global_missing.zero_()
        result = self.run_analysis()
        self.assertTrue(result.absolute_prediction_change.eq(0).all())
        model = FlagModel()
        model.location_missing_indicators = False
        self.assertIsNone(self.run_analysis(model))

    def test_missing_flags_are_an_error(self):
        del self.data.spatial_global_missing
        with self.assertRaises(AnalysisConsistencyError):
            self.run_analysis()

    def test_loader_requires_complete_runs_and_rejects_bad_deltas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            experiment = root / 'runs/seed_42/gnn/env_phylo/model'
            experiment.mkdir(parents=True)
            self.assertTrue(load_location_missingness_sensitivity(root).empty)
            frame = self.run_analysis()
            for k in range(5):
                fold = experiment / f'fold_{k}'
                fold.mkdir()
                frame.assign(species=frame.species + str(k)).to_csv(fold / 'location_missingness_sensitivity.csv', index=False)
                if k == 0:
                    with self.assertRaises(AnalysisConsistencyError):
                        load_location_missingness_sensitivity(root)
            loaded = load_location_missingness_sensitivity(root)
            self.assertEqual(len(loaded), 30)
            self.assertEqual(set(loaded.configuration_id), {'full'})
            path = experiment / 'fold_0/location_missingness_sensitivity.csv'
            bad = pd.read_csv(path)
            bad['prediction_change'] = 999
            bad.to_csv(path, index=False)
            with self.assertRaises(AnalysisConsistencyError):
                load_location_missingness_sensitivity(root)
