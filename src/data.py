"""Dataset loading, splits, and per-graph augmentation with canonical
labels, pattern ids, and (in subfeature mode) precomputed residuals.

The ``mode`` parameter selects:

  - 'exact'      : labels include features. No tree canonicalization or
                   residual precompute needed; on a label match, the
                   layer-1 aggregation IS the precomputed C_p[root].

  - 'subfeature' : labels are structure-only. Trees are canonicalized so
                   positions are deterministic across a structural group;
                   per-node residual contributions from unmasked
                   positions are precomputed.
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
    canon, old_to_new = canonicalize_tree(tree)
    n = canon.num_nodes
    canon_graph_nodes = [-1] * n
    for old_pos in range(n):
        canon_graph_nodes[old_to_new[old_pos]] = graph_nodes[old_pos]
    return canon, canon_graph_nodes


def augment_with_labels(dataset, depth_L: int = 1, mode: str = "subfeature"):
    """Attach per-Data: x (float), agg, canonical_labels, _canon_graph_nodes,
    _mode. The graph-node lookup table is only meaningful in subfeature
    mode (needed for the residual); in exact mode it stores the raw
    extraction order but is never read."""
    augmented = []
    for data in dataset:
        x_float = data.x.float()
        agg = precompute_aggregation(x_float, data.edge_index, data.num_nodes)

        x_indices = features_to_indices(x_float)
        raw_pairs = extract_all_trees(data.edge_index, x_indices,
                                      data.num_nodes, depth_L)
        labels: List[str] = []
        gnodes: List[List[int]] = []
        for tree, graph_nodes in raw_pairs:
            if mode == "subfeature":
                canon, canon_gn = _canonicalize(tree, graph_nodes)
                labels.append(canonical_label(canon, mode="subfeature"))
                gnodes.append(canon_gn)
            else:  # exact
                labels.append(canonical_label(tree, mode="exact"))
                # exact mode never reads canon_graph_nodes -- skip storing

        new = Data(x=x_float, edge_index=data.edge_index, y=data.y, agg=agg)
        new.canonical_labels = labels
        if mode == "subfeature":
            new._canon_graph_nodes = gnodes
        new._mode = mode
        augmented.append(new)
    return augmented


def attach_pattern_ids_and_residual(dataset, cache):
    """Resolve each node to a pattern id and (in subfeature mode) the
    per-node residual contribution. The data's stored mode and the
    cache's mode must agree."""
    for data in dataset:
        mode = getattr(data, "_mode", cache.mode)
        if mode != cache.mode:
            raise ValueError(
                f"Data was augmented in {mode!r} mode but cache was built "
                f"in {cache.mode!r} mode -- rebuild one or the other."
            )

        N = data.num_nodes
        in_dim = data.x.size(-1)
        ids = torch.full((N,), -1, dtype=torch.long)
        residual = torch.zeros(N, in_dim, dtype=torch.float)

        if mode == "exact":
            for v in range(N):
                pid = cache.lookup_id(data.canonical_labels[v])
                if pid is not None:
                    ids[v] = pid
                # residual stays zero -- full mask, X_res is identically 0
        else:  # subfeature
            for v in range(N):
                label = data.canonical_labels[v]
                candidate_pids = cache.entries_by_label.get(label, [])
                if not candidate_pids:
                    continue
                canon_nodes = data._canon_graph_nodes[v]
                chosen_pid, chosen_entry = -1, None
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
        if hasattr(data, "_mode"):
            del data._mode

    return dataset


def collect_labeled_trees(dataset, depth_L: int = 1, mode: str = "subfeature"):
    """For mining. Returns list of (canonical label, tree, class label)
    triples, one per node, with labels computed in the requested mode."""
    out = []
    for data in dataset:
        x_indices = features_to_indices(data.x.float())
        raw_pairs = extract_all_trees(data.edge_index, x_indices,
                                      data.num_nodes, depth_L)
        y = int(data.y.item()) if data.y.numel() == 1 else 0
        for tree, _ in raw_pairs:
            if mode == "subfeature":
                canon, _ = _canonicalize(tree, [-1] * tree.num_nodes)
                out.append((canonical_label(canon, mode="subfeature"), canon, y))
            else:
                out.append((canonical_label(tree, mode="exact"), tree, y))
    return out


def analyze_pattern_distribution(dataset, depth_L: int = 1,
                                  mode: str = "subfeature") -> Counter:
    c: Counter = Counter()
    for data in dataset:
        x_indices = features_to_indices(data.x.float())
        raw_pairs = extract_all_trees(data.edge_index, x_indices,
                                      data.num_nodes, depth_L)
        for tree, _ in raw_pairs:
            if mode == "subfeature":
                canon, _ = _canonicalize(tree, [-1] * tree.num_nodes)
                c[canonical_label(canon, mode="subfeature")] += 1
            else:
                c[canonical_label(tree, mode="exact")] += 1
    return c
