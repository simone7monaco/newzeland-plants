"""Consistency checks, naming and common-species metrics of analysis_utils."""
import json
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import analysis_utils as au

ROOT = Path(__file__).resolve().parents[1]
TRAITS = list(au.TRAIT_ORDER)
SPECIES = [f"Genus_sp{i:02d}" for i in range(20)]
ABSENT = {"Genus_sp03", "Genus_sp11"}  # not in the reconstructed tree
BASELINE_DIRS = [
    "TRAINING_MEAN_prot1_occlusion-paired",
    "PHYLO_NN_prot1_occlusion-paired",
    "MICE_prot1_occlusion-paired_env_phylo",
    "RANDOM_FOREST_prot1_occlusion-paired_env_phylo",
]


def observed_value(species, trait, variable):
    rng = np.random.default_rng(abs(hash((species, trait, variable))) % 2**32)
    return np.nan if (species, trait) == ("Genus_sp05", "Spore") else float(rng.uniform(1, 100)) + (variable == "max") * 100


def write_run(model_dir, *, tree_only=False, offset=0.0, scale="original", seed=42, fold_shift=0):
    for k in range(au.N_FOLDS):
        rows = []
        for index, species in enumerate(SPECIES):
            if (index + fold_shift) % au.N_FOLDS != k:
                continue
            for trait in TRAITS:
                for variable in au.BOUND_ORDER:
                    observed = observed_value(species, trait, variable)
                    predictable = not (tree_only and species in ABSENT)
                    predicted = observed + offset + (1.0 if variable == "max" else -1.0) if predictable else np.nan
                    rows.append(dict(species=species, fold=f"fold_{k}", trait=trait, variable=variable,
                                     observed=observed, predicted=predicted,
                                     evaluated=bool(np.isfinite(observed) and predictable), scale=scale))
        fold_dir = model_dir / f"fold_{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(fold_dir / au.LONG_FILE, index=False)


class SeedConsistencyTests(unittest.TestCase):
    def test_seeds_are_the_directories_present_and_incomplete_seeds_are_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed, with_gnn in ((42, True), (43, True), (44, False)):
                baseline = root / f"runs/seed_{seed}/baselines"
                write_run(baseline / BASELINE_DIRS[0], seed=seed)
                if with_gnn:
                    write_run(root / f"runs/seed_{seed}/gnn/env_phylo/FERN_RUN", seed=seed)
            self.assertEqual(au.benchmark_seeds(root), [42, 43, 44])
            with self.assertWarnsRegex(UserWarning, "seed 44 lacks 1 runs"):
                result = au.load_benchmark_predictions(root)
            self.assertEqual(sorted(result.seed.unique()), [42, 43])
            self.assertEqual(result.attrs["excluded_seeds"], {44: ["FERN_RUN"]})

    def test_adding_a_seed_with_all_runs_is_included_and_no_complete_seed_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (42, 43):
                write_run(root / f"runs/seed_{seed}/baselines" / BASELINE_DIRS[0], seed=seed)
            self.assertEqual(sorted(au.load_benchmark_predictions(root, include_gnn=False).seed.unique()), [42, 43])
            write_run(root / "runs/seed_42/baselines" / BASELINE_DIRS[1], seed=42)
            write_run(root / "runs/seed_43/baselines" / BASELINE_DIRS[0], seed=43)
            frames = [pd.DataFrame({"seed": [42], "run_dir": ["A"]}), pd.DataFrame({"seed": [43], "run_dir": ["B"]})]
            with self.assertRaisesRegex(au.AnalysisConsistencyError, "No seed has all"):
                au.keep_seeds_with_all_runs(frames)


class IncompleteRunTests(unittest.TestCase):
    def test_missing_fold_is_skipped_and_complete_run_is_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "runs/seed_42/baselines"
            complete = baseline / BASELINE_DIRS[0]
            incomplete = baseline / BASELINE_DIRS[2]
            write_run(complete)
            write_run(incomplete)
            (incomplete / "fold_4" / au.LONG_FILE).unlink()
            with self.assertWarnsRegex(UserWarning, "Skipping incomplete run"):
                result = au.load_benchmark_predictions(root, include_gnn=False)
            self.assertEqual(set(result.run_dir), {complete.name})


def build_results(root, **overrides):
    seed_dir = root / "runs" / "seed_42"
    coverage = pd.DataFrame({
        "species": SPECIES,
        "ftol_tip": [None if s in ABSENT else s for s in SPECIES],
        "placement": ["genus absent" if s in ABSENT else "exact binomial" for s in SPECIES],
        "in_tree": [s not in ABSENT for s in SPECIES],
    })
    (seed_dir / "baselines").mkdir(parents=True)
    coverage.to_csv(seed_dir / "baselines" / au.TREE_COVERAGE_FILE, index=False)
    for name in BASELINE_DIRS:
        write_run(seed_dir / "baselines" / name, tree_only=name.startswith("PHYLO_NN"),
                  offset=2.0, **overrides.get(name, {}))
    for combination in ("env_phylo", "no_env_no_phylo"):
        gnn_dir = seed_dir / "gnn" / combination / "FERN_RUN"
        write_run(gnn_dir, offset=1.0, **overrides.get("gnn", {}))
        coverage.to_csv(gnn_dir / au.TREE_COVERAGE_FILE, index=False)
    return root


class NamingTests(unittest.TestCase):
    def test_baseline_directories_parse_strictly(self):
        run = au.parse_baseline_dir("XGBOOST_prot1_occlusion-paired_env_phylo")
        self.assertEqual((run.model, run.configuration_id, run.use_env, run.use_phylo), ("xgboost", "full", True, True))
        self.assertEqual(run.label, "XGBoost (environment + phylogeny)")
        self.assertEqual(au.parse_baseline_dir("MICE_prot1").occlusion, None)  # historical name
        for bad in ("TRAINING_MEAN_prot1_occlusion-paired_env", "UNKNOWN_prot1_occlusion-paired", "MICE_prot1_x"):
            with self.assertRaises(au.AnalysisConsistencyError):
                au.parse_baseline_dir(bad)

    def test_orderings_and_unknown_labels(self):
        frame = au.order_frame(pd.DataFrame({"trait": ["Spore", "Alt"], "variable": ["max", "min"]}))
        self.assertEqual(list(frame.sort_values("trait").trait.astype(str)), ["Alt", "Spore"])
        with self.assertRaises(au.AnalysisConsistencyError):
            au.order_frame(pd.DataFrame({"trait": ["Height"]}))
        self.assertEqual(au.contrast_label("baseline", "full"), "Base → Phylo_Env")


class PredictionChecksTests(unittest.TestCase):
    def test_common_species_and_global_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build_results(Path(tmp))
            predictions = au.load_benchmark_predictions(root)
            coverage = au.load_tree_coverage(root)
            full = predictions.loc[predictions.configuration_id.eq("full") | predictions.model.isin(["training_mean", "phylo_nn"])]
            cells = au.baseline_comparison_cells(full, coverage=coverage)
            self.assertEqual(cells.attrs["excluded_species"], sorted(ABSENT))
            self.assertFalse(cells.species.isin(ABSENT).any())
            metrics = au.global_metrics(cells, au.cohort_scales(predictions))
            self.assertEqual(metrics.groupby("model_label", observed=True).n.sum().nunique(), 1)  # identical cells
            gnn = metrics.loc[metrics.model.eq("gnn")]
            # GNN offset +1 plus -1 (min) / +1 (max): errors are 0 for minima and 2 for maxima.
            expected = np.where(gnn.variable.astype(str).eq("max"), 2.0, 0.0)
            self.assertTrue(np.allclose(gnn.RMSE, expected))
            self.assertTrue(np.allclose(gnn.NRMSE_IQR, gnn.RMSE / gnn.trait_iqr))
            # Without a tree-only method nothing is excluded.
            no_tree = au.baseline_comparison_cells(full.loc[~full.model.eq("phylo_nn")], coverage=coverage)
            self.assertEqual(no_tree.attrs["excluded_species"], [])

    def test_normalized_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build_results(Path(tmp), gnn={"scale": "normalized"})
            with self.assertRaisesRegex(au.AnalysisConsistencyError, "original scale"):
                au.load_benchmark_predictions(root)

    def test_mismatched_folds_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build_results(Path(tmp), **{BASELINE_DIRS[0]: {"fold_shift": 1}})
            with self.assertRaisesRegex(au.AnalysisConsistencyError, "different species folds"):
                au.load_benchmark_predictions(root)

    def test_unexpected_exclusions_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build_results(Path(tmp))
            coverage = au.load_tree_coverage(root)
            coverage.loc[coverage.species.eq("Genus_sp03"), "in_tree"] = True  # claim it is in the tree
            predictions = au.load_benchmark_predictions(root)
            with self.assertRaisesRegex(au.AnalysisConsistencyError, "expected exclusions"):
                au.baseline_comparison_cells(predictions, coverage=coverage)

    def test_unknown_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build_results(Path(tmp))
            write_run(root / "runs/seed_42/baselines/MYSTERY_MODEL", offset=0.0)
            with self.assertRaisesRegex(au.AnalysisConsistencyError, "Unrecognized baseline"):
                au.load_benchmark_predictions(root)


class EvaluationCutoffTests(unittest.TestCase):
    def frame(self):
        rows = []
        for fold, species in enumerate(["a", "b", "c"]):
            for trait, var, obs in [("Alt", "max", 100.0 * (fold + 1)), ("Alt", "min", 0.0 if fold else 10.0)]:
                rows.append(dict(seed=1, run_dir="r", model="m", configuration_id="full", species=species, fold=f"fold_{fold}",
                                 trait=trait, variable=var, observed=obs, predicted=0.0, evaluated=True, scale="original"))
        frame = pd.DataFrame(rows)
        frame.loc[(frame.species == "a") & (frame.variable == "max"), "predicted"] = 1e13
        return frame

    def test_cap_is_twice_training_maximum_without_own_fold(self):
        out = au.apply_evaluation_cutoff(self.frame())
        cell = out[(out.species == "a") & (out.variable == "max")].iloc[0]
        self.assertEqual(cell.cutoff_value, 600.0)  # 2 x max of folds b (200) and c (300), not own 100
        self.assertEqual(cell.predicted, 600.0)
        self.assertEqual(cell.predicted_raw, 1e13)
        self.assertTrue(cell.cutoff_applied)
        self.assertEqual(int(out.cutoff_applied.sum()), 1)
        self.assertTrue((out.loc[~out.cutoff_applied, "predicted"] == 0.0).all())

    def test_summary_lists_capped_outputs(self):
        summary = au.cutoff_summary(au.apply_evaluation_cutoff(self.frame()))
        self.assertEqual(summary.n_capped.tolist(), [1])

    def test_degenerate_minimum_scale_uses_pooled_iqr(self):
        observed = pd.DataFrame({
            "species": [f"s{i}" for i in range(20)] * 2,
            "trait": "Alt", "variable": ["min"] * 20 + ["max"] * 20,
            "observed": [0.0] * 15 + [5.0, 10.0, 10.0, 20.0, 50.0] + [float(300 + 50 * i) for i in range(20)],
        })
        scales = au.cohort_scales(observed).set_index("variable")
        self.assertTrue(scales.loc["min", "degenerate_iqr"])
        self.assertFalse(scales.loc["max", "degenerate_iqr"])
        cells = observed.assign(seed=1, model="gnn", configuration_id="full", model_label="gnn", predicted=observed.observed + 10.0, evaluated=True)
        metrics = au.global_metrics(cells, au.cohort_scales(observed)).set_index("variable")
        self.assertAlmostEqual(metrics.loc["min", "NRMSE_IQR_robust"], 10.0 / scales.loc["min", "trait_iqr_pooled"])
        self.assertAlmostEqual(metrics.loc["max", "NRMSE_IQR_robust"], metrics.loc["max", "NRMSE_IQR"])


class NotebookTests(unittest.TestCase):
    def test_baseline_notebook_runs_on_synthetic_results(self):
        notebook = json.loads((ROOT / "notebooks/01_benchmark_analysis.ipynb").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = build_results(Path(tmp))
            (root / "manifest.json").write_text(json.dumps({
                "result_file": "predictions_max_all.parquet",
                "feature_combinations": [[True, True, "env_phylo"], [True, False, "env_only"],
                                         [False, True, "phylo_only"], [False, False, "no_env_no_phylo"]],
            }))
            (root / "runs/seed_42/baselines/MICE_prot1_occlusion-paired_env_phylo/predictions_max_all.parquet").touch()
            (root / "runs/seed_42/gnn/env_phylo/FERN_RUN/predictions_max_all.parquet").touch()
            namespace = {"display": lambda *args, **kwargs: None, "__name__": "__notebook__"}
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"]).replace("RESULTS_DIR = DEFAULT_RESULTS_DIR", f"RESULTS_DIR = Path({str(root)!r})")
                if source.startswith("latex = table_to_overleaf("):
                    continue
                exec(compile(source, "notebook-01", "exec"), namespace)
                namespace["PAPER_ROOT"] = root  # the notebook writes the LaTeX table to PAPER_ROOT: never to the real Paper/
            columns = pd.MultiIndex.from_product([au.MANUSCRIPT_TRAIT_ORDER, au.MANUSCRIPT_BOUND_ORDER])
            table = pd.DataFrame([[2.0] * 12, [1.0] * 12], index=["Training mean", "PhyEnv-NN (environment + phylogeny)"], columns=columns)
            latex = namespace["table_to_overleaf"](table, label="tab:performance_traits")
            self.assertEqual((root / "performance_traits.tex").read_text(), latex)
            self.assertIn(r"\awesomeModel  (ours) & \bfseries 1.000", latex)
            self.assertIn(r"\itshape \underline{2.000}", latex)
            self.assertEqual(namespace["cells"].attrs["excluded_species"], sorted(ABSENT))
            self.assertEqual(namespace["status"].shape, (len(namespace["jobs"]), 1))
            self.assertEqual(int((namespace["status"] == 2).sum()), 2)  # the MICE env+phylo and GNN env_phylo jobs


if __name__ == "__main__":
    unittest.main()
