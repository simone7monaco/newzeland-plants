import warnings
# torch_geometric (<= 2.8.1) calls the deprecated torch.jit.script at import time; silence only that message.
warnings.filterwarnings('ignore', message='`torch.jit.script` is deprecated', category=FutureWarning)
import torch
import numpy as np
from torch import dist, dtype, nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import pytorch_lightning as pl
from torch_geometric.utils import subgraph, bipartite_subgraph
from torch_geometric.data import HeteroData
import torch_geometric
from torch_geometric import nn as pyg_nn
from occlusion import grouped_random_mask


class GNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, gnn, 
                 edge_dim=1, num_layers=2, dropout=0.3, 
                 check_oversmoothing=True,
                 **kwargs):
        super(GNN, self).__init__()
        if gnn in [pyg_nn.GATConv, pyg_nn.GATv2Conv, pyg_nn.TransformerConv]:
            kwargs['dropout'] = dropout
            kwargs['heads'] = kwargs.get('heads', 4)
            kwargs['concat'] = kwargs.get('concat', False) 
        if num_layers < 1:
            raise ValueError('num_layers must be at least 1')
        # num_layers is the number of attention layers (in -> hidden ... -> out).
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.convs = nn.ModuleList([gnn(d_in, d_out, edge_dim=edge_dim, **kwargs)
                                    for d_in, d_out in zip(dims[:-1], dims[1:])])
        self.check_oversmoothing = check_oversmoothing
        self.dirichlet_energy = []

    @torch.no_grad()
    def log_dirichlet_energy(self, x, edge_index):
        row, cols = edge_index
        diff = x[row] - x[cols]
        e = diff.pow(2).sum(dim=-1).mean()
        self.dirichlet_energy.append(e.item())
        return e.item()
        
    def forward(self, x, edge_index, edge_attr=None, 
                return_attention_weights=None, **kwargs):
        attention_weight = []
        for i, conv in enumerate(self.convs):
            if self.check_oversmoothing:
                # sanity check for oversmoothing
                e = self.log_dirichlet_energy(x, edge_index)
                if e < 1e-5:
                    print(f'Warning: Low Dirichlet energy {e} at layer {i}, possible oversmoothing.')
            
            x = conv(x, edge_index, edge_attr=edge_attr, 
                     return_attention_weights=return_attention_weights,
                     **kwargs)
            if return_attention_weights:
                x, attn_weights = x
                attention_weight.append(attn_weights)
            if i < len(self.convs) - 1:
                x = x.relu()
        if return_attention_weights:
            return x, attention_weight
        return x
   
    
class TraitsPredictor(nn.Module):
    def __init__(self, in_traits, in_gen, in_phylo, in_space, hidden_channels, out_channels, 
                 num_layers, dropout=0.3, gnn_module='GATConv', eps=1e-6, mask_ratio=0.15, 
                 mask_strategy='random', use_env_features=True, use_phylo_features=True,
                 trait_feature_keys=('species_x_min', 'species_x_max', 'species_x_range'), occlusion_groups=None,
                 bounds_parameterization='independent', use_phylo_embeddings=None, use_phylo_edges=None,
                 species_residual=True, env_aggregation='mean_std', location_missing_indicators=True):
        super(TraitsPredictor, self).__init__()

        gnn = getattr(pyg_nn, gnn_module)
        self.trait_feature_keys = trait_feature_keys
        self.occlusion_groups = occlusion_groups
        if bounds_parameterization not in {'independent', 'min_plus_range_relu', 'min_plus_range_softplus'}:
            raise ValueError(f'Unknown bounds parameterization: {bounds_parameterization}')
        if bounds_parameterization != 'independent' and tuple(trait_feature_keys) != ('species_x_min', 'species_x_max'):
            raise ValueError('Ordered bounds require exactly min and max features, without a separate range output.')
        self.bounds_parameterization = bounds_parameterization

        # if trait_representation == 'mean_std'
        # self.trait_feature_keys = ('species_x_mean', 'species_x_std')

        # Component switches for ablations. The legacy use_phylo_features flag
        # sets both phylogenetic components unless they are given explicitly.
        self.use_phylo_embeddings = use_phylo_features if use_phylo_embeddings is None else use_phylo_embeddings
        self.use_phylo_edges = use_phylo_features if use_phylo_edges is None else use_phylo_edges
        use_phylo_features = self.use_phylo_embeddings or self.use_phylo_edges
        self.use_phylo_features = use_phylo_features
        effective_phylo = in_phylo if self.use_phylo_embeddings else 0

        if use_env_features:
            pos_embedding_dim = 4 # sin-cos embeddings for latitude and longitude
            # One indicator per covariate marks values missing before mean-filling.
            self.location_missing_indicators = location_missing_indicators
            self.space_gnn = GNN(in_space * (2 if location_missing_indicators else 1) + pos_embedding_dim, hidden_channels, hidden_channels, num_layers=num_layers, gnn=gnn, dropout=dropout)
            
            # Species-side: considering using only non-target  inputs at that stage
            self.bipartite_conv = pyg_nn.GATConv((hidden_channels, in_gen + effective_phylo), hidden_channels, edge_dim=1, add_self_loops=False)
            if env_aggregation not in {'attention', 'mean_std'}:
                raise ValueError(f'Unknown env_aggregation: {env_aggregation}')
            if env_aggregation == 'mean_std':
                # Spread of the occupied locations and their number, besides the
                # attention mean: the information the ML baselines summarize as
                # per-covariate mean, SD and number of occupied clusters.
                self.env_spread_linear = nn.Linear(hidden_channels, hidden_channels)
                self.env_combine = nn.Linear(2 * hidden_channels + 1, hidden_channels)
        self.env_aggregation = env_aggregation

        # Trait values, visibility mask, genetic features, and phylogenetic features.
        self.species_linear = nn.Linear((len(self.trait_feature_keys) + 1) * in_traits + in_gen + effective_phylo, hidden_channels)
        species_gnn_in = hidden_channels + hidden_channels if use_env_features else hidden_channels
        self.species_gnn = GNN(
            species_gnn_in,
            hidden_channels,
            hidden_channels,
            num_layers=num_layers,
            gnn=gnn,
            dropout=dropout,
            check_oversmoothing=self.use_phylo_edges,
        )
        # Skip connection around the species graph network, so that the species'
        # own inputs (traits, environment message, embedding) are not averaged away.
        self.species_residual = species_residual
        self.species_skip = nn.Linear(species_gnn_in, hidden_channels) if species_residual else None
        
        self.fc = nn.Linear(hidden_channels, len(self.trait_feature_keys) * out_channels)
        # Targets are centered by fold-specific normalization, so a zero output
        # starts at the training-fold mean and avoids explosive YJ inverses.
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        if bounds_parameterization == 'min_plus_range_relu':
            # ReLU has zero derivative at zero; start the range branch positive.
            with torch.no_grad():
                self.fc.bias[out_channels:].fill_(1.0)
        self.eps = eps  # Small constant for numerical stability
        self.mask_ratio = mask_ratio  # Fraction of observed traits to mask during training
        self.mask_strategy = mask_strategy  # 'random', 'blockwise', or 'balanced'
        self.use_env_features = use_env_features
        self.space_attention_weights = None
        self.bip_attention_weights = None
        self.species_attention_weights = None
        self.reconstruction_mask = None

    def _species_graph_inputs(self, data, n_species_nodes):
        """Return phylogenetic edges, or self-loops when species edges are disabled."""
        if self.use_phylo_edges:
            return data.species_species_edge_index, data.species_species_edge_attr

        nodes = torch.arange(n_species_nodes, device=data.species_x_gen.device)
        edge_index = torch.stack([nodes, nodes])
        edge_shape = (n_species_nodes,) if data.species_species_edge_attr.dim() == 1 else (
            n_species_nodes,
            data.species_species_edge_attr.size(-1),
        )
        edge_attr = torch.zeros(edge_shape, dtype=data.species_species_edge_attr.dtype,
                               device=data.species_species_edge_attr.device)
        return edge_index, edge_attr

    def environment_spread(self, space_embeddings, attention_mean, data):
        """[attention mean, SD over occupied locations, log(1 + number of locations)] -> hidden."""
        source, target = data.spatial_species_edge_index
        n_species = attention_mean.size(0)
        projected = self.env_spread_linear(space_embeddings)[source]
        count = torch.zeros(n_species, device=projected.device).index_add_(
            0, target, torch.ones_like(target, dtype=projected.dtype))
        total = torch.zeros(n_species, projected.size(1), device=projected.device)
        mean = total.index_add(0, target, projected) / count.clamp(min=1).unsqueeze(1)
        square = total.index_add(0, target, (projected - mean[target]).pow(2))
        spread = (square / count.clamp(min=1).unsqueeze(1) + self.eps).sqrt()
        spread = spread * (count > 1).unsqueeze(1)
        combined = torch.cat([attention_mean, spread, torch.log1p(count).unsqueeze(1)], dim=1)
        return self.env_combine(combined).relu()

    def compute_reconstruction_mask(self, species_traits, observed_mask):
        reconstruction_mask = None
        if self.training and self.mask_ratio > 0:
            # Identify observed (non-NaN) trait entries
            
            if self.mask_strategy == 'blockwise':
                # Mask entire traits (columns) to force cross-trait learning
                n_traits = species_traits.size(1)
                n_traits_to_mask = max(1, int(n_traits * self.mask_ratio))
                traits_to_mask = torch.randperm(n_traits)[:n_traits_to_mask].to(species_traits.device)
                reconstruction_mask = torch.zeros_like(species_traits, dtype=torch.bool)
                reconstruction_mask[:, traits_to_mask] = True
                reconstruction_mask = reconstruction_mask & observed_mask
            elif self.mask_strategy == 'balanced':
                # Ensure each trait is masked with similar frequency
                reconstruction_mask = torch.zeros_like(species_traits, dtype=torch.bool)
                for trait_idx in range(species_traits.size(1)):
                    trait_observed = observed_mask[:, trait_idx]
                    n_observed = trait_observed.sum()
                    if n_observed > 0:
                        n_to_mask = max(1, int(n_observed * self.mask_ratio))
                        observed_indices = torch.where(trait_observed)[0]
                        mask_indices = observed_indices[torch.randperm(len(observed_indices))[:n_to_mask].to(species_traits.device)]
                        reconstruction_mask[mask_indices, trait_idx] = True
            else:  # 'random' (default)
                # Randomly select observed entries to mask for reconstruction
                groups = self.occlusion_groups or [(i,) for i in range(species_traits.size(1))]
                reconstruction_mask = grouped_random_mask(observed_mask, groups, self.mask_ratio)
            if self.occlusion_groups and self.mask_strategy != 'random':
                for group in self.occlusion_groups:
                    selected = reconstruction_mask[:, list(group)].any(dim=1)
                    reconstruction_mask[:, list(group)] = selected[:, None] & observed_mask[:, list(group)]
        return reconstruction_mask
        
    def forward(self, data: HeteroData, return_attention_weights=None):
        """
        Forward pass with optional masked reconstruction during training.
        
        During training, randomly masks a fraction (mask_ratio) of observed traits in the input,
        forcing the model to predict them from graph structure, phylogeny, and geography.
        This prevents shortcut learning where the model just copies input traits to output.
        
        Returns:
            mean_std: (pred_mean, pred_std), where pred_std is positive.
            min_max_range: (pred_min, pred_max, pred_range).
        """
        
        # Create copies of the active trait representation that may be masked during training.
        species_traits = [getattr(data, key).clone() for key in self.trait_feature_keys]

        observed_mask = ~data.traits_nanmask  # Shape: (n_species, n_traits)
        reconstruction_mask = self.compute_reconstruction_mask(species_traits[0], observed_mask)
        if reconstruction_mask is not None:
            # Zero out masked entries in the input (sentinel value)
            species_traits = [traits * ~reconstruction_mask for traits in species_traits]
            # Binary indicator: 1 where the model can see the true value, 0 where missing or masked
            visibility_mask = (observed_mask & ~reconstruction_mask).float()
        else:
            visibility_mask = observed_mask.float()
        
        phylo_feats = [data.species_x_phylo] if self.use_phylo_embeddings else []
        species_input = torch.cat(species_traits + [visibility_mask, data.species_x_gen] + phylo_feats, dim=1)
        species_input = self.species_linear(species_input).relu()
        
        if self.use_env_features:
            space_parts = [data.spatial_x, data.spatial_global_data]
            if self.location_missing_indicators:
                missing = getattr(data, 'spatial_global_missing', None)
                space_parts.append(missing if missing is not None else torch.zeros_like(data.spatial_global_data))
            space_input = torch.cat(space_parts, dim=1)
            space_embeddings = self.space_gnn(space_input, data.spatial_spatial_edge_index,
                                            edge_attr=data.spatial_spatial_edge_attr,
                                            return_attention_weights=return_attention_weights)
            if return_attention_weights:
                space_embeddings, attention_weights = space_embeddings
                self.space_attention_weights = attention_weights
            space_embeddings = space_embeddings.relu()

            species_part = torch.cat([data.species_x_gen] + phylo_feats, dim=1)
            space_to_species = self.bipartite_conv((space_embeddings, species_part), data.spatial_species_edge_index,
                                edge_attr=data.spatial_species_edge_attr,
                                size=(space_embeddings.size(0), species_traits[0].size(0)),
                                return_attention_weights=return_attention_weights)
            if return_attention_weights:
                space_to_species, bip_attention_weights = space_to_species
                self.bip_attention_weights = bip_attention_weights
            space_to_species = space_to_species.relu()
            if self.env_aggregation == 'mean_std':
                space_to_species = self.environment_spread(space_embeddings, space_to_species, data)

            species_input = torch.cat([space_to_species, species_input], dim=1)

        species_edge_index, species_edge_attr = self._species_graph_inputs(data, species_input.size(0))
        species_embeddings = self.species_gnn(species_input, species_edge_index,
                              edge_attr=species_edge_attr,
                                              return_attention_weights=return_attention_weights)
        if return_attention_weights:
            species_embeddings, species_attention_weights = species_embeddings
            self.species_attention_weights = species_attention_weights
        if self.species_skip is not None:
            species_embeddings = species_embeddings + self.species_skip(species_input)
        species_embeddings = species_embeddings.relu()

        predictions = self.fc(species_embeddings).chunk(len(self.trait_feature_keys), dim=-1)
        if self.bounds_parameterization != 'independent':
            minimum, raw_range = predictions
            width = F.relu(raw_range) if self.bounds_parameterization == 'min_plus_range_relu' else F.softplus(raw_range)
            predictions = (minimum, minimum + width)
        if 'species_x_std' in self.trait_feature_keys:
            mean, log_std = predictions
            # Apply softplus to log_std and add epsilon: sigma = softplus(log_std) + eps.
            predictions = (mean, F.softplus(log_std) + self.eps)
             
        self.reconstruction_mask = reconstruction_mask
        return predictions

    @staticmethod
    def compute_coverage(pred_mean, pred_std, target_mean, confidence_levels=[0.9, 0.95], nanmask=None):
        """
        Compute coverage: fraction of targets within confidence intervals.
        
        Args:
            pred_mean: Predicted means (batch, features)
            pred_std: Predicted standard deviations (batch, features)
            target_mean: Target values (batch, features)
            confidence_levels: List of confidence levels to evaluate (e.g., [0.9, 0.95])
            nanmask: Boolean mask indicating missing values (batch, features)
        
        Returns:
            Dict mapping confidence level to coverage fraction
        """
        if nanmask is not None:
            mask = ~nanmask
        else:
            mask = torch.ones_like(pred_mean, dtype=torch.bool)
        
        from scipy import stats
        coverage = {}
        
        for conf in confidence_levels:
            # Compute z-score for confidence level
            z = stats.norm.ppf((1 + conf) / 2)
            
            # Compute confidence intervals
            lower = pred_mean - z * pred_std
            upper = pred_mean + z * pred_std
            
            # Check if targets fall within intervals
            within_interval = ((target_mean >= lower) & (target_mean <= upper) & mask).float()
            coverage[conf] = within_interval.sum() / mask.sum()
        
        return coverage


r"""
### Per-trait loss reduction

Both `DeterministicLoss` and `MixedNLLLoss` use:

$$\mathcal{L} = \frac{1}{|\mathcal{T}_{\text{active}}|} \sum_{j \in \mathcal{T}_{\text{active}}} \frac{1}{n_j} \sum_{i: \text{mask}_{ij}} \ell_{ij}$$

instead of a flat mean over all `(sample, trait)` entries. This gives each trait equal gradient weight regardless of how many species it's observed in. 
The `'sum'` reduction mode performs a simple sum over all entries.
"""
class DeterministicLoss(nn.Module):
    def __init__(self, reduction='mean', per_trait_reduction=True):
        super(DeterministicLoss, self).__init__()
        self.reduction = reduction
        self.per_trait_reduction = per_trait_reduction

    def forward(self, pred_mean, pred_std, target_mean, target_std, mask=None) -> torch.Tensor:
        """
            Deterministic loss: Huber loss on both mean and std predictions.
            Reduction 'mean' averages per-trait means to give each trait equal weight.
        """

        if mask is None:
            mask = torch.ones_like(pred_mean, dtype=torch.bool)

        if mask.sum() == 0:
            raise Warning("No valid entries to compute loss on.")

        # some std targets may be NaN or zero; ignore those in loss
        std_mask = mask & (~torch.isnan(target_std)) & (target_std > 0)

        huber_mean_vals = F.huber_loss(pred_mean, target_mean, reduction='none')
        huber_std_vals = F.huber_loss(pred_std, target_std, reduction='none')

        self.cache = {
            'huber_mean': huber_mean_vals[mask].mean().item(),
            'huber_std': huber_std_vals[std_mask].mean().item() if std_mask.any() else 0.0,
        }

        masked_huber_mean = huber_mean_vals.masked_fill(~mask, 0.0)
        masked_huber_std = huber_std_vals.masked_fill(~std_mask, 0.0)

        if self.reduction == "sum":
            return masked_huber_mean.sum() + masked_huber_std.sum()

        if not self.per_trait_reduction:
            full_loss = masked_huber_mean.sum() + masked_huber_std.sum()
            return full_loss / mask.sum()

        # Per-trait mean, then average over active traits
        n_per_trait_mean = mask.float().sum(dim=0)          # (n_traits,)
        n_per_trait_std = std_mask.float().sum(dim=0)       # (n_traits,)
        active_mean = n_per_trait_mean > 0
        active_std = n_per_trait_std > 0
        loss_mean = (masked_huber_mean[:, active_mean].sum(dim=0)
                     / n_per_trait_mean[active_mean]).mean()
        if active_std.any():
            loss_std = (masked_huber_std[:, active_std].sum(dim=0)
                        / n_per_trait_std[active_std]).mean()
        else:
            loss_std = torch.zeros((), device=pred_mean.device)
        return loss_mean + loss_std


class MultiTargetDeterministicLoss(nn.Module):
    """Huber reconstruction loss for equally observed min/max/range targets."""
    def __init__(self, reduction='mean', per_trait_reduction=True):
        super().__init__()
        self.reduction = reduction
        self.per_trait_reduction = per_trait_reduction
        self.cache = {}

    def forward(self, predictions, targets, mask=None) -> torch.Tensor:
        if len(predictions) != len(targets):
            raise ValueError('predictions and targets must have the same number of outputs')
        
        if len(predictions) == 3:
            huber_keys = ('huber_min', 'huber_max', 'huber_range')
        elif len(predictions) == 2:
            huber_keys = ('huber_min', 'huber_max')
        else:
            raise ValueError('min_max_range loss requires min, max, (and range) predictions and targets. Got inconsistent number of elements')
        if mask is None:
            mask = torch.ones_like(predictions[0], dtype=torch.bool)
        if not mask.any():
            raise ValueError('No valid entries to compute loss on.')

        losses = [F.huber_loss(prediction, target, reduction='none') for prediction, target in zip(predictions, targets)]
        self.cache = {
            name: loss[mask].mean().item()
            for name, loss in zip(huber_keys, losses)
        }
        combined = torch.stack(losses).mean(dim=0)
        masked_combined = combined.masked_fill(~mask, 0.0)
        if self.reduction == 'sum':
            return masked_combined.sum()
        if not self.per_trait_reduction:
            return masked_combined.sum() / mask.sum()
        count_per_trait = mask.float().sum(dim=0)
        active_traits = count_per_trait > 0
        return (masked_combined[:, active_traits].sum(dim=0)
                / count_per_trait[active_traits]).mean()
        
class MixedNLLLoss(nn.Module):
    def __init__(self, distribution='lognormal', reduction='mean',
                 kl_weight=1.0, eps=1e-6, per_trait_reduction=True):
        super(MixedNLLLoss, self).__init__()
        self.eps = eps
        self.distribution = distribution
        self.reduction = reduction
        self.kl_weight = kl_weight
        self.per_trait_reduction = per_trait_reduction
        self.cache = {}

    def _lognormal_mean_std_to_normal_params(self, mean, std):
        """
        Convert LogNormal mean/std in original space (m, s) to underlying Normal params (mu, sigma)
        such that log(X) ~ Normal(mu, sigma^2).

        Given:
            m = E[X] > 0
            s = Std[X] >= 0

        Then:
            sigma^2 = log(1 + (s/m)^2)
            mu      = log(m) - 0.5*sigma^2
        """

        log_m = torch.log(mean)
        log_s = torch.log(std)
        log_cv2 = 2 * (log_s - log_m)

        sigma2 = F.softplus(log_cv2)
        mu = log_m - 0.5 * sigma2
        return mu, sigma2.sqrt()
    
    def forward(self, pred_mean, pred_std, target_mean, target_std, mask=None) -> torch.Tensor:
        """
            Mixed loss:
            - Point targets: Huber loss on mean
            - Distribution targets: KL divergence between target and predicted distributions
            Reduction 'mean' averages per-trait means to give each trait equal weight.
        """

        if mask is None:
            mask = torch.ones_like(pred_mean, dtype=torch.bool)

        if mask.sum() == 0:
            raise Warning("No valid entries to compute loss on.")

        if target_std is None:
            is_point_estimate = torch.ones_like(pred_mean, dtype=torch.bool)
        else:
            is_point_estimate = torch.isnan(target_std) | (target_std <= 0)

        point_mask = mask & is_point_estimate
        dist_mask = mask & ~is_point_estimate

        # Accumulate per-entry losses in a 2D tensor for per-trait reduction
        loss_2d = torch.zeros_like(pred_mean)
        huber_scalar = torch.zeros((), device=pred_mean.device)
        kl_scalar = torch.zeros((), device=pred_mean.device)

        # ---- Point targets: Huber on mean ----
        if point_mask.any():
            huber_vals = F.huber_loss(pred_mean, target_mean, reduction='none')
            loss_2d = torch.where(point_mask, huber_vals, loss_2d)
            huber_scalar = huber_vals[point_mask].mean()

        # ---- Distribution targets: KL divergence ----
        if dist_mask.any() and target_std is not None:
            if self.distribution == "normal":
                mu_p = pred_mean[dist_mask]
                sig_p = pred_std[dist_mask].clamp_min(self.eps)
                mu_t = target_mean[dist_mask]
                sig_t = target_std[dist_mask].clamp_min(self.eps)
            else:
                pm = pred_mean[dist_mask].clamp_min(self.eps)
                ps = pred_std[dist_mask].clamp_min(0.0)
                tm = target_mean[dist_mask].clamp_min(self.eps)
                ts = target_std[dist_mask].clamp_min(0.0)
                mu_p, sig_p = self._lognormal_mean_std_to_normal_params(pm, ps)
                mu_t, sig_t = self._lognormal_mean_std_to_normal_params(tm, ts)
                sig_p = sig_p.clamp_min(self.eps)
                sig_t = sig_t.clamp_min(self.eps)

            # KL( N(mu_t, sig_t^2) || N(mu_p, sig_p^2) )
            kl = torch.log(sig_p / sig_t) + (sig_t.pow(2) + (mu_t - mu_p).pow(2)) / (2.0 * sig_p.pow(2)) - 0.5
            kl_scalar = kl.mean()
            kl_2d = torch.zeros_like(pred_mean)
            kl_2d[dist_mask] = self.kl_weight * kl
            loss_2d = loss_2d + kl_2d

        self.cache = {
            'huber': huber_scalar.item(),
            'kl': kl_scalar.item(),
        }

        if self.reduction == "sum":
            return (loss_2d * mask.float()).sum()

        if not self.per_trait_reduction:
            return (loss_2d * mask.float()).sum() / mask.sum()

        # Per-trait mean, then average over active traits
        n_per_trait = mask.float().sum(dim=0)   # (n_traits,)
        active = n_per_trait > 0
        loss_per_trait = ((loss_2d * mask.float())[:, active].sum(dim=0)
                          / n_per_trait[active])
        return loss_per_trait.mean()




def graph_smoothness_loss(pred_mean, edge_index, nanmask=None, reduction='mean'):
    """
    Graph smoothness regularization: encourages predictions to be smooth over the graph.
    Useful as auxiliary loss on truly missing traits (where no ground truth exists).
    
    Penalizes large differences between connected nodes, encouraging the model to
    produce coherent predictions based on graph structure.
    
    Args:
        pred_mean: Predicted means (batch, features)
        edge_index: Graph edges (2, num_edges)
        nanmask: Boolean mask indicating missing values (batch, features)
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        Smoothness loss (scalar or per-edge if reduction='none')
    """
    row, col = edge_index
    
    # Compute squared differences between connected nodes
    diff = pred_mean[row] - pred_mean[col]
    smoothness = diff.pow(2)  # Shape: (num_edges, features)
    
    if nanmask is not None:
        # Only penalize smoothness on truly missing traits
        missing_mask = nanmask  # True where traits are missing
        # For each edge, only consider traits that are missing in at least one of the nodes
        edge_missing_mask = missing_mask[row] | missing_mask[col]
        smoothness = smoothness * edge_missing_mask
    
    if reduction == 'mean':
        return smoothness.mean()
    elif reduction == 'sum':
        return smoothness.sum()
    else:
        return smoothness


# class FernModel(pl.LightningModule):
#     def __init__(self, data, lr=0.01):
#         super(FernModel, self).__init__()
#         self.model = TraitsPredictor(in_traits=data.x_species.size(1), in_phylo=data.x_species_phylo.size(1), 
#                         in_space=data.global_data.size(1), hidden_channels=16, out_channels=data.y.size(1),
#                         num_layers=2)
#         self.data = data
#         self.lr = lr

#     def setup(self, stage):
#         self.data = data_split(self.data)

#         self.train_data = self.data.clone()
#         self.test_data = self.data.clone()
#         for attr in ['x_species', 'y', 'x_species_phylo', 'x_species_traits_nanmask']:
#             self.train_data[attr] = self.train_data[attr][self.data.train_mask]
#             self.test_data[attr] = self.test_data[attr][self.data.test_mask]

#         for ds, mask in zip([self.train_data, self.test_data], [self.data.train_mask, self.data.test_mask]):
#             ds.edge_index_species, ds.edge_attr_species = subgraph(mask, self.data.edge_index_species, self.data.edge_attr_species, relabel_nodes=True)
#             ds.bip_edge_index, ds.bip_edge_attr = bipartite_subgraph((torch.ones(self.data.x_spatial.size(0), dtype=torch.bool, device=self.data.x_spatial.device), mask), 
#                                                                                     self.data.bip_edge_index, self.data.bip_edge_attr, relabel_nodes=True)

#     def forward(self, data):
#         return self.model(data)
    
#     def train_dataloader(self):
#         return [self.train_data]
    
#     def val_dataloader(self):
#         return [self.test_data]

#     def training_step(self, batch, batch_idx):
#         out = self.model(batch)
#         loss = F.mse_loss(out, batch.y)
#         self.log('train_loss', loss)
#         return loss

#     def validation_step(self, batch, batch_idx):
#         out = self.model(batch)
#         loss = F.mse_loss(out, batch.y)
#         self.log('val_loss', loss)

#     def configure_optimizers(self):
#         optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
