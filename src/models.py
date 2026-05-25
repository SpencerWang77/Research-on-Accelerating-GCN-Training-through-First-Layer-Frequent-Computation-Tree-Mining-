"""GCN models: standard 2-layer baseline and cached layer-1 variant."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool


class StandardGCN(nn.Module):
    """Vanilla 2-layer GCN with mean pooling. Reference for the lossless
    invariant."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim,
                             add_self_loops=True, normalize=True)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.lin   = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, batch):
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        h = global_mean_pool(h, batch)
        return self.lin(h)


class CachedGCN(nn.Module):
    """Layer-1 replaced by pattern-cache lookup with residual decomposition.

    For each node v in the batch:
      - If v hits a pattern p:
            source[v] = C_p[root]  +  residual_X[v]
        where C_p[root] = (A_hat_p @ X_freq)[0, :] is precomputed (cached)
        and residual_X[v] = sum over unmasked positions u of
            A_hat_p[0, u] * X[v's canonical neighbor at position u]
        is precomputed in data.py at augmentation time.
      - If v misses, source[v] = agg[v]  (= A_hat @ X[v], also precomputed).

    The sum C_p[root] + residual_X[v] equals (A_hat_p @ X_T_v)[0, :], which
    in turn equals (A_hat @ X)[v, :] by construction of the canonical tree
    and its original-graph degrees. That is what makes the cached layer-1
    output bit-identical (up to FP rounding) to the standard GCN.

    Layer 2 is a standard GCNConv -- ReLU breaks linearity and caching is
    not extended past layer 1.
    """

    def __init__(self, in_dim: int, hidden_dim: int,
                 num_classes: int, cache):
        super().__init__()
        self.cache = cache
        self.W1    = nn.Linear(in_dim, hidden_dim, bias=True)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.lin   = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, batch, agg, pattern_ids, residual_X):
        C_p_root = self.cache.C_p_root_packed().to(agg.device)   # [P, in_dim]

        hit_mask = pattern_ids >= 0
        source = agg.clone()
        if hit_mask.any():
            pids = pattern_ids[hit_mask]
            if self.cache.mode == "exact":
                # Full-mask patterns => X_res is identically zero on hits;
                # skip the residual gather + add entirely.
                source[hit_mask] = C_p_root[pids]
            else:
                source[hit_mask] = C_p_root[pids] + residual_X[hit_mask]

        Z = self.W1(source)
        h = F.relu(Z)
        h = F.relu(self.conv2(h, edge_index))
        h = global_mean_pool(h, batch)
        return self.lin(h)


def sync_layer1_weights(std: StandardGCN, cached: CachedGCN) -> None:
    """Copy std.conv1's parameters into cached.W1 so the two models share
    layer-1 weights. Used at init for the lossless check."""
    with torch.no_grad():
        cached.W1.weight.copy_(std.conv1.lin.weight)
        if std.conv1.bias is not None:
            cached.W1.bias.copy_(std.conv1.bias)
        else:
            cached.W1.bias.zero_()
