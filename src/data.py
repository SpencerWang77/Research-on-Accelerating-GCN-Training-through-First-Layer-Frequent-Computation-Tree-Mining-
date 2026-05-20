"""Dataset loading, splits, and per-graph augmentation with canonical
labels, pattern ids, and the precomputed residual contribution per node.
"""

from collections import Counter
from typing import List, Tuple

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import add_self_loops, degree

from .canonical import canonical_label, canonicalize_tree, Tree
from .computation_trees import extract_all_trees


DATA_ROOT = "./data/TUDataset"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(name: str = "PROTEINS", seed: int = 42):
    """Load a TUDataset and split 80/10/10. Deterministic given seed."""
    set_seed(seed)
    dataset = TUDataset(root=DATA_ROOT, name=name)
    dataset = dataset.shuffle()
    n = len(dataset)
    n_tr = int(0.8 * n)
    n_va = int(0.1 * n)
    return (dataset[:n_tr], dataset[n_tr:n_tr + n_va], dataset[n_tr + n_va:],
            dataset.num_node_features, dataset.num_classes)


def precompute_aggregation(x: torch.Tensor,
                           edge_index: torch.Tensor,
                           num_nodes: int) -> torch.Tensor:
    """A_hat @ X with PyG GCNConv defaults (add_self_loops=True,
    symmetric normalize=True)."""
    edge_index_sl, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index_sl
    deg_vec = degree(col, num_nodes, dtype=torch.float)
    deg_inv_sqrt = deg_vec.pow(-0.5)
    deg_inv_sqrt = torch.where(
        torch.isinf(deg_inv_sqrt), torch.zeros_like(deg_inv_sqrt), deg_inv_sqrt
    )
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    A_X = torch.zeros(num_nodes, x.size(-1), dtype=x.dtype, device=x.device)
    A_X.index_add_(0, col, norm.unsqueeze(-1) * x[row])
    return A_X


def features_to_indices(x: torch.Tensor) -> List[int]:
    return x.argmax(dim=-1).tolist()


def _canonicalize(tree: Tree, graph_nodes: List[int]):
    """Canonicalize a tree and propagate graph_nodes into the new order."""
    canon, old_to_new = canonicalize_tree(tree)
    n = canon.num_nodes
    canon_graph_nodes = [-1] * n
    for old_pos in range(n):
        canon_graph_nodes[old_to_new[old_pos]] = graph_nodes[old_pos]
    return canon, canon_graph_nodes


def augment_with_labels(dataset, depth_L: int = 1):
    """Attach to each Data object:
        - x (float)
        - agg = A_hat @ X
        - canonical_labels : list[str], length num_nodes
        - _canon_graph_nodes : list[list[int]], canonical-position -> graph node
          (private; consumed and removed by attach_pattern_ids_and_residual)
    """
    augmented = []
    for data in dataset:
        x_float = data.x.float()
        agg = precompute_aggregation(x_float, data.edge_index, data.num_nodes)

        x_indices = features_to_indices(x_float)
        raw_pairs = extract_all_trees(data.edge_index, x_indices,
                                      data.num_nodes, depth_L)
        canonical_labels: List[str] = []
        canon_graph_nodes_per_v: List[List[int]] = []
        for tree, graph_nodes in raw_pairs:
            canon, canon_graph_nodes = _canonicalize(tree, graph_nodes)
            canonical_labels.append(canonical_label(canon))
            canon_graph_nodes_per_v.append(canon_graph_nodes)

        new = Data(x=x_float, edge_index=data.edge_index, y=data.y, agg=agg)
        new.canonical_labels = canonical_labels
        new._canon_graph_nodes = canon_graph_nodes_per_v
        augmented.append(new)
    return augmented


def attach_pattern_ids_and_residual(dataset, cache):
    """For each node v, look up the structural pattern, verify feature
    agreement on the mask, and (on hit) precompute the residual:

        residual_X[v, :] = sum over unmasked positions u of
                            A_hat_p[0, u] * X[canonical_graph_node_at_u(v)]

    Misses get pattern_id = -1 and residual_X[v] = 0 (the cached path
    won't be invoked for them).
    """
    for data in dataset:
        N = data.num_nodes
        in_dim = data.x.size(-1)
        ids = torch.full((N,), -1, dtype=torch.long)
        residual = torch.zeros(N, in_dim, dtype=torch.float)

        for v in range(N):
            label = data.canonical_labels[v]
            candidate_pids = cache.entries_by_label.get(label, [])
            if not candidate_pids:
                continue
            canon_nodes = data._canon_graph_nodes[v]

            # Try patterns in order of decreasing specificity. Stop on
            # the first one whose masked-position features all agree
            # with v's features.
            chosen_pid = -1
            chosen_entry = None
            for pid in candidate_pids:
                entry = cache.entries[pid]
                ok = True
                for u in range(entry.tree.num_nodes):
                    if entry.mask[u]:
                        if not torch.equal(data.x[canon_nodes[u]], entry.X_freq[u]):
                            ok = False
                            break
                if ok:
                    chosen_pid = pid
                    chosen_entry = entry
                    break

            if chosen_pid < 0:
                continue
            ids[v] = chosen_pid

            # Residual: contributions from unmasked positions.
            coefs = chosen_entry.A_hat_p_row0
            for u in range(chosen_entry.tree.num_nodes):
                if not chosen_entry.mask[u]:
                    residual[v] += coefs[u] * data.x[canon_nodes[u]]

        data.pattern_ids = ids
        data.residual_X = residual

        if hasattr(data, "canonical_labels"):
            del data.canonical_labels
        if hasattr(data, "_canon_graph_nodes"):
            del data._canon_graph_nodes

    return dataset


def collect_labeled_trees(dataset, depth_L: int = 1):
    """For mining. Returns list of (structural label, canonical tree,
    class label) -- one per node across the dataset."""
    out = []
    for data in dataset:
        x_indices = features_to_indices(data.x.float())
        raw_pairs = extract_all_trees(data.edge_index, x_indices,
                                      data.num_nodes, depth_L)
        y = int(data.y.item()) if data.y.numel() == 1 else 0
        for tree, graph_nodes in raw_pairs:
            canon, _ = _canonicalize(tree, graph_nodes)
            out.append((canonical_label(canon), canon, y))
    return out


def analyze_pattern_distribution(dataset, depth_L: int = 1) -> Counter:
    """Diagnostic: count canonical-label frequencies across the dataset."""
    c: Counter = Counter()
    for data in dataset:
        x_indices = features_to_indices(data.x.float())
        raw_pairs = extract_all_trees(data.edge_index, x_indices,
                                      data.num_nodes, depth_L)
        for tree, _ in raw_pairs:
            canon, _ = _canonicalize(tree, [-1] * tree.num_nodes)
            c[canonical_label(canon)] += 1
    return c
