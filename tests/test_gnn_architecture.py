"""Species-graph sparsification, layer count, species skip connection and environment spread (2026-12-02)."""
import unittest

import networkx as nx
import torch
from torch_geometric import nn as pyg_nn
from torch_geometric.data import Data

from loader import phylo_knn_edges_to_remove
from models import GNN, TraitsPredictor


def complete_patristic_graph(distances):
    graph = nx.Graph()
    for (u, v), d in distances.items():
        graph.add_edge(u, v, weight=d)
    return graph


def toy_env_data(n_species=4, n_locations=3, n_cov=2):
    # species 0: two locations; species 1: one location; species 2: three; species 3: none
    source = torch.tensor([0, 1, 2, 0, 0, 1, 2])
    target = torch.tensor([0, 0, 1, 2, 2, 2, 0])
    return Data(species_x_min=torch.randn(n_species, 2), species_x_max=torch.randn(n_species, 2),
                species_x_gen=torch.ones(n_species, 3), species_x_phylo=torch.randn(n_species, 5),
                traits_nanmask=torch.zeros(n_species, 2, dtype=torch.bool),
                species_species_edge_index=torch.tensor([[0, 1, 2, 1, 2, 3], [1, 2, 3, 0, 1, 2]]),
                species_species_edge_attr=torch.rand(6),
                spatial_x=torch.randn(n_locations, 4), spatial_global_data=torch.randn(n_locations, n_cov),
                spatial_spatial_edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
                spatial_spatial_edge_attr=torch.rand(3, 1),
                spatial_species_edge_index=torch.stack([source, target]),
                spatial_species_edge_attr=torch.rand(source.numel(), 1))


class PhyloKnnTests(unittest.TestCase):
    def test_k_nearest_relatives_symmetrized_with_ties(self):
        # a-b close, c-d close, everything else far; e tied with c and d.
        d = {('a', 'b'): 1, ('a', 'c'): 5, ('a', 'd'): 5, ('a', 'e'): 6, ('b', 'c'): 5, ('b', 'd'): 5,
             ('b', 'e'): 6, ('c', 'd'): 1, ('c', 'e'): 2, ('d', 'e'): 2}
        graph = complete_patristic_graph(d)
        graph.remove_edges_from(phylo_knn_edges_to_remove(graph, 1, keep='abcde'))
        kept = {frozenset(e) for e in graph.edges()}
        # e's nearest are c and d (tied), both kept; a-b and c-d are mutual nearest.
        self.assertEqual(kept, {frozenset('ab'), frozenset('cd'), frozenset('ce'), frozenset('de')})
        self.assertEqual(graph['c']['e']['weight'], 2)  # distance kept as edge attribute

    def test_tips_outside_the_cohort_do_not_take_slots(self):
        d = {('a', 'x'): 1, ('a', 'b'): 3, ('b', 'x'): 3}
        graph = complete_patristic_graph(d)
        graph.remove_edges_from(phylo_knn_edges_to_remove(graph, 1, keep='ab'))
        self.assertIn(frozenset('ab'), {frozenset(e) for e in graph.edges()})


class LayerCountTests(unittest.TestCase):
    def test_num_layers_is_the_number_of_attention_layers(self):
        for n in (1, 2, 3):
            self.assertEqual(len(GNN(8, 16, 4, pyg_nn.GATv2Conv, num_layers=n).convs), n)
        single = GNN(8, 16, 4, pyg_nn.GATv2Conv, num_layers=1, check_oversmoothing=False)
        out = single(torch.randn(3, 8), torch.tensor([[0, 1], [1, 2]]), edge_attr=torch.rand(2, 1))
        self.assertEqual(out.shape, (3, 4))
        with self.assertRaises(ValueError):
            GNN(8, 16, 4, pyg_nn.GATv2Conv, num_layers=0)


class ArchitectureTests(unittest.TestCase):
    def build(self, **kwargs):
        torch.manual_seed(0)
        return TraitsPredictor(2, 3, 5, 2, 8, 2, 2, mask_ratio=0, gnn_module='GATv2Conv',
                               trait_feature_keys=('species_x_min', 'species_x_max'), **kwargs)

    def test_forward_shapes_for_each_variant(self):
        data = toy_env_data()
        for residual in (False, True):
            for aggregation in ('attention', 'mean_std'):
                model = self.build(species_residual=residual, env_aggregation=aggregation).eval()
                minimum, maximum = model(data)
                self.assertEqual(minimum.shape, (4, 2))
                self.assertTrue(torch.isfinite(minimum).all() and torch.isfinite(maximum).all())
                self.assertEqual(model.species_skip is not None, residual)
                self.assertEqual(hasattr(model, 'env_combine'), aggregation == 'mean_std')

    def test_environment_spread_statistics(self):
        model = self.build(env_aggregation='mean_std').eval()
        data = toy_env_data()
        captured = {}
        model.env_combine.register_forward_hook(lambda m, inp, out: captured.update(x=inp[0]))
        model(data)
        combined = captured['x']
        hidden = 8
        spread, log_count = combined[:, hidden:2 * hidden], combined[:, -1]
        counts = torch.tensor([3., 1., 3., 0.])
        self.assertTrue(torch.allclose(log_count, torch.log1p(counts)))
        self.assertTrue(torch.all(spread[1] == 0) and torch.all(spread[3] == 0))  # one or no location
        # SD of the projected embeddings of species 2 (locations 0, 0, 1: duplicates allowed)
        space = torch.cat([data.spatial_x, data.spatial_global_data, torch.zeros_like(data.spatial_global_data)], dim=1)
        embeddings = model.space_gnn(space, data.spatial_spatial_edge_index,
                                     edge_attr=data.spatial_spatial_edge_attr).relu()
        projected = model.env_spread_linear(embeddings)[torch.tensor([0, 0, 1])]
        expected = (projected.var(dim=0, unbiased=False) + model.eps).sqrt()
        self.assertTrue(torch.allclose(spread[2], expected, atol=1e-5))

    def test_unknown_env_aggregation_raises(self):
        with self.assertRaises(ValueError):
            self.build(env_aggregation='max')


if __name__ == '__main__':
    unittest.main()


class LocationMissingnessTests(unittest.TestCase):
    def test_normalizer_records_missing_covariates_and_model_uses_them(self):
        from loader import NormalizeFeatures
        data = toy_env_data()
        data.spatial_global_data[1, 0] = float('nan')
        normalized = NormalizeFeatures()(data.clone())
        self.assertEqual(normalized.spatial_global_missing.tolist(), [[0, 0], [1, 0], [0, 0]])
        self.assertTrue(torch.isfinite(normalized.spatial_global_data).all())
        torch.manual_seed(0)
        model = TraitsPredictor(2, 3, 5, 2, 8, 2, 2, mask_ratio=0, gnn_module='GATv2Conv',
                                trait_feature_keys=('species_x_min', 'species_x_max')).eval()
        self.assertEqual(model.space_gnn.convs[0].in_channels, 2 * 2 + 4)
        captured = []
        model.env_combine.register_forward_hook(lambda m, inp, out: captured.append(inp[0].clone()))
        model(normalized)  # the output head starts at zero, so compare the environment message
        normalized.spatial_global_missing = torch.zeros_like(normalized.spatial_global_missing)
        model(normalized)
        self.assertFalse(torch.allclose(captured[0], captured[1]))
        legacy = TraitsPredictor(2, 3, 5, 2, 8, 2, 2, mask_ratio=0, location_missing_indicators=False,
                                 trait_feature_keys=('species_x_min', 'species_x_max'))
        self.assertEqual(legacy.space_gnn.convs[0].in_channels, 2 + 4)
