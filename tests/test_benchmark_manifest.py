import tempfile
import unittest
from pathlib import Path

import run_benchmark as rb
from run_benchmark import manifest_matches

FILES = ['predictions_max_all.parquet', 'predictions_min_all.parquet', rb.LONG_RESULT_FILE]


def build_seed(seed_dir: Path) -> None:
    baseline = seed_dir / 'baselines'
    baseline.mkdir(parents=True)
    (baseline / rb.TREE_COVERAGE_FILE).touch()
    for model in rb.BASELINES:
        suffixes = ['', '_env', '_phylo', '_env_phylo'] if model in rb.COVARIATE_BASELINES else ['']
        for suffix in suffixes:
            directory = baseline / f'{model.upper()}_prot1_occlusion-paired{suffix}'
            directory.mkdir()
            for name in FILES:
                (directory / name).touch()
    for _, _, combination in rb.FEATURE_COMBINATIONS:
        directory = seed_dir / 'gnn' / combination / 'RUN'
        directory.mkdir(parents=True)
        for name in FILES:
            (directory / name).touch()


class BenchmarkManifestTests(unittest.TestCase):
    def test_manifest_is_configuration_only_and_normalizes_json_types(self):
        existing = {'schema': 4, 'features': [[True, 'env']], 'code': {'train.py': 'a'}}
        requested = {'schema': 4, 'features': ((True, 'env'),), 'code': {'train.py': 'a'}}
        self.assertTrue(manifest_matches(existing, requested))

    def test_configuration_changes_are_rejected(self):
        existing = {'schema': 4, 'features': [[True, 'env']], 'code': {'train.py': 'a'}}
        self.assertFalse(manifest_matches(existing, dict(existing, code={'train.py': 'b'})))
        self.assertFalse(manifest_matches(existing, dict(existing, occlusion='individual')))
        # A manifest written by an earlier schema (with seed ranges) never matches the seedless one.
        self.assertFalse(manifest_matches(dict(existing, start_seed=42, n_seeds=5), existing))


class SeedCompletenessTests(unittest.TestCase):
    def test_only_seeds_with_every_job_are_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / 'seed_42'
            build_seed(seed)
            self.assertTrue(rb.seed_is_complete(seed, FILES[0], FILES))
            (seed / 'gnn' / 'env_only' / 'RUN' / FILES[1]).unlink()
            self.assertFalse(rb.seed_is_complete(seed, FILES[0], FILES))
            baselines_only = Path(tmp) / 'seed_47'
            build_seed(baselines_only)
            for path in (baselines_only / 'gnn').rglob('*.parquet'):
                path.unlink()
            self.assertFalse(rb.seed_is_complete(baselines_only, FILES[0], FILES))


if __name__ == '__main__':
    unittest.main()
