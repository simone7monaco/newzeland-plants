"""Python port of the collaborator's delta / Pagel's lambda / quantile / LIPA R scripts.

Reference values were computed with phytools 2.5.2, ape and dplyr 1.2.1 in the
r-baselines environment (2026-12-09).
"""
import unittest

import numpy as np
import pandas as pd

import analysis_utils as au
import phylo_delta_analysis as pda

NEWICK = "((A:1,B:1):2,((C:0.5,D:0.5):1.5,(E:1.2,F:1.2):0.8):1,(G:2.5,H:2.5):0.5);"
VALUES = {"A": 0.3, "B": 0.5, "C": -0.2, "D": -0.1, "E": 0.9, "F": 1.1, "G": -0.7, "H": -0.4}


class PhylogenyTest(unittest.TestCase):
    def setUp(self):
        self.tree = pda.read_phylogeny(NEWICK)

    def test_vcv_and_pruning_match_ape(self):
        self.assertEqual(self.tree.tips, tuple("ABCDEFGH"))
        self.assertTrue(np.allclose(np.diag(self.tree.vcv), 3.0))
        tips, vcv = self.tree.subset(["F", "C", "E", "D"])  # drop.tip re-roots at the MRCA
        self.assertEqual(tips, ["C", "D", "E", "F"])
        expected = np.array([[2, 1.5, 0, 0], [1.5, 2, 0, 0], [0, 0, 2, 0.8], [0, 0, 0.8, 2]])
        self.assertTrue(np.allclose(vcv, expected))

    def test_zero_distance_raises(self):
        with self.assertRaises(au.AnalysisConsistencyError):
            pda.read_phylogeny("((A:0,B:0):1,C:1);")

    def test_pagel_lambda_matches_phytools(self):
        x = np.array([VALUES[t] for t in self.tree.tips])
        self.assertAlmostEqual(pda.max_lambda(self.tree.vcv), 1.2, places=10)
        fit = pda.pagel_lambda(self.tree.vcv, x)
        self.assertAlmostEqual(fit["Lambda"], 1.18438225, places=3)
        self.assertAlmostEqual(fit["logL"], -4.50251490, places=5)
        self.assertAlmostEqual(fit["logL0"], -7.17359115, places=6)
        self.assertAlmostEqual(fit["p_value"], 0.02081576, places=4)

    def test_lambda_non_ultrametric_path_agrees(self):
        # Same likelihood through the Cholesky path when tip depths differ slightly.
        x = np.array([VALUES[t] for t in self.tree.tips])
        vcv = self.tree.vcv.copy()
        loglik_eig = pda._lambda_loglik_factory(vcv, x)
        vcv2 = vcv.copy()
        vcv2[0, 0] += 1e-6
        loglik_chol = pda._lambda_loglik_factory(vcv2, x)
        for lam in (0.0, 0.4, 1.0):
            self.assertAlmostEqual(loglik_eig(lam), loglik_chol(lam), places=4)


class LipaTest(unittest.TestCase):
    def test_weights_symmetric_and_lipa_formula(self):
        tree = pda.read_phylogeny(NEWICK)
        dist = tree.patristic()
        w = pda.proximity_patristic(dist)
        self.assertTrue(np.allclose(w, w.T))
        self.assertTrue(np.allclose(np.diag(w), 0))
        x = np.array([VALUES[t] for t in tree.tips])
        lipa, p = pda.lipa_moran(x, w, 199, np.random.default_rng(0))
        xc = x - x.mean()
        self.assertTrue(np.allclose(lipa, (w @ xc) * xc / xc.var(ddof=1)))
        self.assertTrue(((p > 0) & (p <= 1)).all())
        self.assertTrue(np.allclose(p * 200, np.round(p * 200)))

    def test_quadrants(self):
        tree = pda.read_phylogeny(NEWICK)
        x = np.array([VALUES[t] for t in tree.tips])
        dist = tree.patristic()
        quad = pda.lipa_quadrants(x, dist)
        inv = np.where(dist > 0, 1 / np.where(dist > 0, dist, 1), 0)
        lag = (inv / inv.sum(axis=1, keepdims=True)) @ x
        z, zl = (x - x.mean()) / x.std(ddof=1), (lag - lag.mean()) / lag.std(ddof=1)
        expected = np.select([(z > 0) & (zl > 0), (z < 0) & (zl < 0), (z > 0) & (zl < 0), (z < 0) & (zl > 0)],
                             list(pda.LIPA_QUADRANTS), pda.NOT_SIGNIFICANT)
        self.assertEqual(list(quad), list(expected))
        self.assertGreater(len(set(quad)), 1)

    def test_bh_matches_statsmodels(self):
        from statsmodels.stats.multitest import multipletests
        p = np.random.default_rng(1).uniform(size=40) ** 3
        self.assertTrue(np.allclose(pda.bh_adjust(p), multipletests(p, method="fdr_bh")[1]))

    def test_consistency_summary(self):
        rows = []
        for seed in range(10):
            for species, p, quad in [("S1", 0.001, "High-High (Hotspot)"), ("S2", 0.001 if seed < 7 else 0.5, "Low-Low (Coldspot)"),
                                     ("S3", 0.5, "High-High (Hotspot)")]:
                rows.append(dict(reference="baseline", treatment="phylogeny", comparison="Base → Phylo", trait="Alt",
                                 variable="min", seed=seed, species=species, delta=0.1, Local_I=1.0,
                                 p_value=p, p_adj=p, Raw_Quad=quad))
        summary = pda.lipa_species_summary(pd.DataFrame(rows), threshold=0.8).set_index("species")
        self.assertTrue(summary.loc["S1", "Is_Consistent"])
        self.assertEqual(summary.loc["S1", "Plot_Category"], "High-High (Hotspot)")
        self.assertFalse(summary.loc["S2", "Is_Consistent"])  # 7/10 < 80%
        self.assertEqual(summary.loc["S2", "N_Seeds_Significant"], 7)
        self.assertEqual(summary.loc["S3", "Plot_Category"], pda.NONSIGNIFICANT_POINT)
        relaxed = pda.lipa_species_summary(pd.DataFrame(rows), threshold=0.7).set_index("species")
        self.assertTrue(relaxed.loc["S2", "Is_Consistent"])


def seed_deltas(n_seeds=12, noise=0.5, seed=0):
    """Deltas = clade effect (A-D vs E-H, phylogenetically structured) + per-seed noise."""
    rng = np.random.default_rng(seed)
    effect = {t: (0.8 if t in "ABCD" else -0.8) for t in "ABCDEFGH"}
    rows = [dict(reference="baseline", treatment="phylogeny", comparison="Base → Phylo", trait="Alt", variable="min",
                 seed=s, species=t, delta=effect[t] + rng.normal(scale=noise))
            for s in range(n_seeds) for t in "ABCDEFGH"]
    return pd.DataFrame(rows)


class SeedMeanTest(unittest.TestCase):
    def setUp(self):
        self.tree = pda.read_phylogeny(NEWICK)

    def test_bootstrap_lambda_matches_exact_on_ultrametric_tree(self):
        x = np.array([VALUES[t] for t in self.tree.tips])
        fast = pda._BootstrapLambda(self.tree.vcv, pda.max_lambda(self.tree.vcv))
        self.assertAlmostEqual(fast.fit(x), pda.pagel_lambda(self.tree.vcv, x)["Lambda"], places=4)

    def test_lambda_seed_mean_estimate_interval_and_share(self):
        deltas = seed_deltas()
        out = pda.lambda_seed_mean(deltas, self.tree, n_boot=50).iloc[0]
        species, mat = pda.seed_matrix(deltas, self.tree.tips)
        _, vcv = self.tree.subset(species)
        exact = pda.pagel_lambda(vcv, mat.mean(axis=1))
        self.assertAlmostEqual(out["Lambda"], exact["Lambda"])
        self.assertEqual((out["N_Seeds"], out["N_Species"]), (12, 8))
        self.assertLessEqual(out["Lambda_Low"], out["Lambda_High"])
        self.assertGreater(out["Systematic_Share"], 0.5)
        self.assertLess(pda.systematic_share(np.random.default_rng(1).normal(size=(30, 40))), 0.1)

    def test_lipa_seed_mean_and_summary(self):
        deltas = pd.concat([seed_deltas(), seed_deltas(seed=2).assign(trait="Spore")], ignore_index=True)
        table = pda.lipa_seed_mean(deltas, self.tree, reps=199)
        self.assertEqual(len(table), 16)
        self.assertTrue((table["p_adj_all"] >= table["p_value"] - 1e-12).all())
        self.assertTrue(np.allclose(table.groupby("species")["Mean_Delta"].first().loc[["A", "E"]], [0.8, -0.8], atol=0.4))
        summary = pda.lipa_seed_mean_summary(table, p_column="p_value", p_cutoff=1.0)
        self.assertTrue((summary["Is_Hit"] == (summary["Raw_Quad"] != pda.NOT_SIGNIFICANT)).all())
        self.assertTrue(summary["P_Plot"].equals(summary["p_value"]))


    def test_seed_variability_and_lambda_by_seed_count(self):
        deltas = seed_deltas()
        var = pda.seed_variability(deltas, self.tree).iloc[0]
        _, mat = pda.seed_matrix(deltas, self.tree.tips)
        self.assertAlmostEqual(var["Systematic_Share"], pda.systematic_share(mat))
        self.assertGreater(var["Between_Seed_Spearman"], 0.3)
        same = np.tile(np.arange(8.0)[:, None], (1, 5))
        self.assertAlmostEqual(pda.between_seed_correlation(same), 1.0)
        curve = pda.lambda_by_seed_count(deltas, self.tree, [1, 4, 12], n_rep=7)
        self.assertEqual(curve.groupby("N_Seeds_Used").size().to_dict(), {1: 7, 4: 7, 12: 1})
        full = curve.loc[curve["N_Seeds_Used"] == 12, "Lambda"].iloc[0]
        species, _ = pda.seed_matrix(deltas, self.tree.tips)
        _, vcv = self.tree.subset(species)
        self.assertAlmostEqual(full, pda.pagel_lambda(vcv, mat.mean(axis=1))["Lambda"], places=4)
        with self.assertRaises(ValueError):
            pda.lambda_by_seed_count(deltas, self.tree, [13])


class DeltaAndQuantileTest(unittest.TestCase):
    def test_ntile_matches_dplyr(self):
        v = np.array([5, 1, 3, 3, np.nan, 8, 2, 9, 4, 4, 7, 6, 10, 0])
        self.assertEqual(list(pda.ntile(v, 4)[~np.isnan(v)]), [3, 1, 1, 2, 4, 1, 4, 2, 2, 3, 3, 4, 1])
        self.assertEqual(list(pda.ntile(v, 6)[~np.isnan(v)]), [4, 1, 2, 2, 5, 1, 6, 3, 3, 5, 4, 6, 1])
        self.assertTrue(np.isnan(pda.ntile(v, 4)[4]))

    def test_log_ratio_deltas(self):
        rows = []
        species = [f"S{i}" for i in range(8)]
        for config, offset in [("baseline", 4.0), ("environment", 1.0), ("phylogeny", 4.0), ("full", 0.0)]:
            for i, sp in enumerate(species):
                for trait in au.TRAIT_ORDER:
                    for variable in au.BOUND_ORDER:
                        obs = float(i * 10 + 1)
                        rows.append(dict(seed=42, model="gnn", configuration_id=config, run_dir=config, species=sp,
                                         fold=f"fold_{i % 5}", trait=trait, variable=variable, observed=obs,
                                         predicted=obs + offset, evaluated=True, scale="original"))
        deltas = pda.compute_log_ratio_deltas(pd.DataFrame(rows))
        self.assertEqual(set(deltas["comparison"]), {au.contrast_label(*c) for c in au.CONFIGURATION_CONTRASTS})
        eps = 0.01 * np.subtract(*np.percentile([i * 10 + 1 for i in range(8)], [75, 25]))
        be = deltas.loc[deltas["comparison"] == "Base → Env", "delta"]
        self.assertTrue(np.allclose(be, np.log((4 + eps) / (1 + eps))))  # positive: treatment better
        bp = deltas.loc[deltas["comparison"] == "Base → Phylo", "delta"]
        self.assertTrue(np.allclose(bp, 0.0))
        q = pda.summarize_quantiles(pda.quantile_by_seed(deltas, n_quantiles=4))
        self.assertEqual(sorted(q["Quantile"].unique()), [1, 2, 3, 4])
        self.assertEqual(set(q["Bound"]), set(au.BOUND_LABELS.values()))


if __name__ == "__main__":
    unittest.main()
