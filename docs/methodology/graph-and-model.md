---
type: Research methodology
title: Heterogeneous graph and model
description: Spatial and phylogenetic graph construction and message passing.
tags: [graph, model, environment, phylogeny]
status: draft
generated: {by: codex/gpt-6}
sources:
  - {resource: "../../Paper/'main.tex", title: Manuscript graph construction and neural network model}
  - {resource: ../../loader.py, title: PlantDataset and graph construction}
  - {resource: ../../models.py, title: TraitsPredictor and GNN}
---

# Heterogeneous graph and model

## Nodes and edges

Species nodes carry available min/max trait inputs, a visibility mask, categorical features including family, and optional 16-dimensional Node2Vec descriptors. The reconstructed FTOL tree, including internal nodes, is embedded using Node2Vec (walk length 30, 200 walks, window 10; seed 42). Since 2026-12-02 the GNN links each species to its **k = 10 nearest relatives** by patristic distance (`train.py --phylo_k 10`; ties at the tenth distance are included, the graph is symmetrized and only cohort species count as neighbours), giving 3,312 directed edges, median degree 16 (10th–90th percentile 10–29). The patristic distance is the edge attribute (z-normalized on the outer-training fold), as before. `--phylo_k -1` restores the earlier graph, which linked every pair closer than the median pairwise distance (16,496 edges, median degree 122). That graph carried no local signal and averaged each species with most of the cohort; see [pathway diagnostics](../findings/gnn-pathway-diagnostics.md). `PlantDataset` keeps the median graph unless `phylo_k` is given, so the baselines and the graph-based `louvain` and `clade` splits are unchanged. Names unresolved in the reconstructed tree become zero-descriptor nodes without phylogenetic edges. Of 189 taxa, 166 match original FTOL tips, 16 are grafted at genus level, and seven remain unresolved.

Location nodes are spectral clusters of occupied 0.1-degree raster cells, with environmental covariates aggregated by cluster. Covariates missing for 10 outlying-island clusters are mean-filled and flagged by one indicator per covariate in the location input (`--location_missing_indicators`, default true since 2026-12-02). The loader's default is 50 clusters and six nearest neighbours. A species–location edge carries an occurrence weight. Cached climate, soil and population/elevation aggregates and species–cluster weights can be reused by the loader. These caches must be rebuilt when cluster assignments change. The [spatial diagnostic](../findings/reviewer-diagnostics.md) does not itself rebuild model inputs.

## Computation

With environment enabled, the location graph is encoded and transferred to species by bipartite attention (GATConv). Since 2026-12-02 (`--env_aggregation mean_std`, default) the environment message combines three parts through a linear layer: the attention mean of the location embeddings, their standard deviation over the species' occupied locations (after a linear projection), and log(1 + number of occupied locations). The ML baselines receive the analogous per-covariate mean, SD and cluster count. `--env_aggregation attention` keeps the attention mean only (the earlier model). The environment message is concatenated with a species encoding and passed through species graph attention. A skip connection (`--species_residual`, default true) adds a linear projection of this species input to the output of the species graph network, so the species' own traits, environment message and embedding are not averaged away by neighbours.

`--num_layers` is the number of attention layers in each graph network (location and species). Before 2026-12-02 the code always built a first and a last layer, so 1 and 2 gave the same two-layer network; the earlier tuned network (searched as `num_layers` 1) corresponds to `--num_layers 2`. The default network was re-tuned on the revised architecture on 2026-12-02: one attention layer per graph network, hidden size 128, GATv2Conv and dropout 0.1 (see [held-out-species tuning](gnn-tuning-and-refit.md)). The standard head outputs normalized min and max independently. The current optional [ordered heads](../updates/reviewer-response.md) instead produce a minimum and nonnegative width under a shared transform.

The no-phylogeny switch removes explicit phylogenetic descriptors and replaces interspecies edges with self-loops; categorical family remains. The no-environment switch omits spatial and bipartite pathways. Consequently a configuration switch changes several components at once and does not isolate family, embeddings and message passing. The legacy switch still behaves this way; the separate switches described in [component ablation](../updates/component-ablation.md) isolate each component. See [benchmark protocol](../experiments/benchmark-protocol.md).
