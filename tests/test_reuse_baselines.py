"""Reusing baseline results from an earlier benchmark directory."""
import json
import tempfile
import unittest
from pathlib import Path

import run_benchmark as rb


def make_source(root: Path, manifest: dict, fingerprints: str) -> Path:
    source = root / 'old'
    (source / 'runs' / 'seed_42' / 'baselines' / 'RF').mkdir(parents=True)
    (source / 'runs' / 'seed_42' / 'baselines' / 'RF' / 'predictions.csv').write_text('x\n1\n')
    (source / 'runs' / 'seed_42' / 'gnn').mkdir()
    (source / 'manifest.json').write_text(json.dumps(manifest))
    (source / 'dataset_fingerprints.txt').write_text(fingerprints)
    (source / 'occlusion_protocol.txt').write_text('paired\n')
    return source


class ReuseBaselinesTests(unittest.TestCase):
    manifest = {'start_seed': 42, 'n_seeds': 1, 'occlusion': 'paired', 'fixed_hyperparameters_sha256': 'h',
                'code_sha256': {'train.py': 'a', 'r_baselines_fit.py': 'b'}}

    def test_gnn_only_code_may_differ_and_only_baselines_are_linked(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = make_source(Path(tmp), self.manifest, 'fp')
            new = dict(self.manifest, code_sha256={'train.py': 'changed', 'r_baselines_fit.py': 'b'})
            out = Path(tmp) / 'new'
            rb.reuse_baselines(source, out, new, 'fp', range(42, 43))
            copied = out / 'runs' / 'seed_42' / 'baselines' / 'RF' / 'predictions.csv'
            self.assertTrue(copied.samefile(source / 'runs' / 'seed_42' / 'baselines' / 'RF' / 'predictions.csv'))
            self.assertFalse((out / 'runs' / 'seed_42' / 'gnn').exists())

    def test_refuses_changed_baseline_code_data_or_settings(self):
        changes = [
            (dict(self.manifest, code_sha256={'train.py': 'a', 'r_baselines_fit.py': 'changed'}), 'fp'),
            (dict(self.manifest, fixed_hyperparameters_sha256='other'), 'fp'),
            (self.manifest, 'other data'),
            (dict(self.manifest, n_seeds=2), 'fp'),  # seed 43 not in the source run
        ]
        for new, fingerprints in changes:
            with tempfile.TemporaryDirectory() as tmp:
                source = make_source(Path(tmp), self.manifest, 'fp')
                seeds = range(42, 42 + new['n_seeds'])
                with self.assertRaises(SystemExit):
                    rb.reuse_baselines(source, Path(tmp) / 'new', new, fingerprints, seeds)
                self.assertFalse((Path(tmp) / 'new').exists())


if __name__ == '__main__':
    unittest.main()
