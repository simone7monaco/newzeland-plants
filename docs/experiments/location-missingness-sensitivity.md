---
type: Experimental protocol
title: Location missingness sensitivity
description: Paired inference intervention on location-covariate missingness indicators, complementary to environmental Integrated Gradients.
tags: [explainability, environment, missingness, sensitivity]
status: implemented
generated: {by: codex/gpt-6}
sources:
  - {resource: ../../tester.py, title: Intervention and fold exports}
  - {resource: ../../analysis_utils.py, title: Validated sensitivity loader}
  - {resource: ../../notebooks/02_ablation_analysis.ipynb, title: Descriptive sensitivity figures}
  - {resource: ../../tests/test_location_missingness_sensitivity.py, title: Intervention and loader tests}
  - {resource: "../../Paper/'main.tex", title: Attribution notice and appendix placeholder}
---

# Location missingness sensitivity

Environmental Integrated Gradients varies coordinates and environmental values while holding `spatial_global_missing` fixed. Its feature importance is conditional on the observed missingness pattern, not an attribution of the complete environmental pathway.

With `compute_xai=True` (`train.py --compute_xai true`), the tester additionally evaluates min/max models that use environment and location missingness indicators. It sets **all location-covariate flags to zero across the full graph**, retaining environmental values (including mean-filled values), graph structure, fitted weights and grouped target masking. Reference predictions reuse the standard evaluation pass. Only originally observed held-out cells are exported; there is no conformal-reliability filtering. Models without environment or indicators, and legacy mean/std outputs, are marked `not_applicable` in attribution metadata. An enabled model with missing/invalid flag tensors raises `AnalysisConsistencyError`; original recorded targets are required.

This intervention treats missing measurements as ordinary mean-valued inputs. It does not reconstruct unknown measurements, attribute a causal effect, or retrain without missingness information. A species without direct occupancy of an affected location can still change through graph propagation.

## Outputs

Each fold writes `location_missingness_sensitivity.csv`: `species`, `trait`, `variable`, `observed`, `predicted_reference`, `predicted_flags_off`, `prediction_change`, `absolute_prediction_change`, `absolute_error_change`, `directly_exposed`, and `scale=original`. Changes are **flags-off minus reference**; positive absolute-error change means disabling flags worsens prediction. Both predictions use the usual bounded inverse and configured min/max projection. `directly_exposed` means at least one species–location edge leads to a location with a missing covariate.

`attributions_metadata.json` records that spatial IG holds flags fixed, intervention status and direction, scale and ordering policy. `prediction_safeguards.csv` additionally records `missingness_reference` and `missingness_flags_off` stages; keep them separate from ordinary test/calibration counts.

No root-level aggregation is needed: `analysis_utils.load_location_missingness_sensitivity` reads fold exports directly from the benchmark layout. It returns an empty frame when no exports exist, but rejects partial five-fold runs, duplicate cells, unknown traits/bounds/configurations, nonfinite values, invalid scales/exposure and inconsistent deltas. Historical absence is not evidence of zero effect. Configurations and seeds retain their own coverage; cross-configuration paired claims require a separately matched subset.

## Notebook and manuscript

Notebook 02 adds two cells (explanation and plotting). Set `SENSITIVITY_RESULTS` to the desired benchmark root. The coverage table reports seeds, rows, species and direct-exposure share. Two figures show mean absolute prediction shifts and changes in MAE, separately for every trait/bound. Each point pools evaluated species across folds within one seed; diamonds average these seed summaries and vertical lines show their observed range. Axes use original units and independent scales. No independence-based confidence intervals or significance tests are implied.

The manuscript attribution results begin with a scope notice and refer to an appendix defining the analysis. Its results are explicitly left as a placeholder for completion after evaluation. No new biological or performance findings have been produced by implementing this analysis.
