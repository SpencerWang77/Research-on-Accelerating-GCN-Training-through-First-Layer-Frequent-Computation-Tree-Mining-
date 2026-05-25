"""Pattern mining.

Two modes:

  - 'exact'      : dedupe the input by canonical label, emit one Pattern
                   per unique label whose count >= theta. Full mask
                   (every position fixed), X_freq = the representative
                   tree's one-hot features. Residual is always zero on
                   hit; lookup is "label matches => hit" with no per-
                   position feature check needed. This is the original
                   exact-tree-matching pipeline.

  - 'subfeature' : group by STRUCTURAL canonical label, then within each
                   group greedy-relax a (mask, X_freq) signature until
                   >= theta trees agree on the masked positions. Iterate
                   peeling so a single structural group can yield
                   multiple sub-patterns. Trees that don't match any
                   pattern's signature become cache misses.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from .canonical import Tree


@dataclass
class Pattern:
    label: str
    tree: Tree
    mask: torch.Tensor          # [num_tree_nodes] bool; True = position fixed
    X_freq: torch.Tensor        # [num_tree_nodes, num_features]
    freq: int
    class_label: int


# ---- entry point ----------------------------------------------------------

def mine_patterns(labeled_trees: List[Tuple[str, Tree, int]],
                  theta: int,
                  num_features: int,
                  per_class: bool = True,
                  mode: str = "subfeature",
                  min_mask: int = 1) -> List[Pattern]:
    """Mine patterns from a list of (label, canonical_tree, class) tuples.

    The labels must have been produced with ``canonical_label(tree, mode)``
    matching the same ``mode`` passed here.
    """
    if mode == "exact":
        return _mine_exact(labeled_trees, theta, num_features, per_class)
    if mode == "subfeature":
        return _mine_subfeature(labeled_trees, theta, num_features,
                                per_class, min_mask)
    raise ValueError(f"Unknown mode: {mode!r}")


# ---- exact tree matching --------------------------------------------------

def _onehot_X_from_features(tree: Tree, num_features: int) -> torch.Tensor:
    X = torch.zeros(tree.num_nodes, num_features, dtype=torch.float)
    for i, f in enumerate(tree.features):
        X[i, f] = 1.0
    return X


def _mine_exact(labeled_trees: List[Tuple[str, Tree, int]],
                theta: int,
                num_features: int,
                per_class: bool) -> List[Pattern]:
    """One pattern per unique label whose count >= theta. Full mask.

    Stores (count, representative_tree) per group instead of accumulating
    every tree -- in exact mode we only need one representative tree per
    label because they are all isomorphic + feature-identical by
    construction.
    """
    groups: dict = {}   # (label, class) -> [count, representative_tree]
    for label, tree, y in labeled_trees:
        key = (label, y if per_class else None)
        if key in groups:
            groups[key][0] += 1
        else:
            groups[key] = [1, tree]

    patterns: List[Pattern] = []
    for (label, y), (count, tree) in groups.items():
        if count < theta:
            continue
        n_pos = tree.num_nodes
        X_freq = _onehot_X_from_features(tree, num_features)
        mask = torch.ones(n_pos, dtype=torch.bool)
        patterns.append(Pattern(
            label=label,
            tree=tree,
            mask=mask,
            X_freq=X_freq,
            freq=count,
            class_label=y if y is not None else 0,
        ))
    return patterns


# ---- sub-feature mining (iterative peeling) ------------------------------

def _hits_set(feats: torch.Tensor,
              mode_indices: torch.Tensor,
              mask: torch.Tensor):
    if not mask.any():
        return set(range(feats.size(0)))
    cols = mask.nonzero(as_tuple=True)[0]
    agree = (feats[:, cols] == mode_indices[cols].unsqueeze(0)).all(dim=-1)
    return set(agree.nonzero(as_tuple=True)[0].tolist())


def _greedy_pattern(trees: List[Tree],
                    theta: int,
                    num_features: int,
                    min_mask: int) -> Optional[Tuple[torch.Tensor, torch.Tensor, List[int]]]:
    if len(trees) < theta:
        return None
    n_pos = trees[0].num_nodes
    feats = torch.tensor([t.features for t in trees], dtype=torch.long)

    modes = torch.zeros(n_pos, dtype=torch.long)
    mode_counts = torch.zeros(n_pos, dtype=torch.long)
    for u in range(n_pos):
        most_common, count = Counter(feats[:, u].tolist()).most_common(1)[0]
        modes[u] = most_common
        mode_counts[u] = count

    mask = torch.ones(n_pos, dtype=torch.bool)
    hits = _hits_set(feats, modes, mask)

    while len(hits) < theta and int(mask.sum().item()) > min_mask:
        cand = mode_counts.clone()
        cand[~mask] = 10 ** 9
        drop_pos = int(cand.argmin().item())
        mask[drop_pos] = False
        hits = _hits_set(feats, modes, mask)

    if len(hits) < theta:
        return None

    X_freq = torch.zeros(n_pos, num_features, dtype=torch.float)
    for u in range(n_pos):
        if mask[u]:
            X_freq[u, int(modes[u].item())] = 1.0

    return mask, X_freq, sorted(hits)


def _mine_subfeature(labeled_trees: List[Tuple[str, Tree, int]],
                     theta: int,
                     num_features: int,
                     per_class: bool,
                     min_mask: int) -> List[Pattern]:
    groups: dict = defaultdict(list)
    for label, tree, y in labeled_trees:
        groups[(label, y if per_class else None)].append(tree)

    patterns: List[Pattern] = []
    for (label, y), all_trees in groups.items():
        if len(all_trees) < theta:
            continue
        canonical_tree = all_trees[0]
        remaining = list(all_trees)
        while len(remaining) >= theta:
            res = _greedy_pattern(remaining, theta, num_features, min_mask)
            if res is None:
                break
            mask, X_freq, hit_idx = res
            patterns.append(Pattern(
                label=label,
                tree=canonical_tree,
                mask=mask,
                X_freq=X_freq,
                freq=len(hit_idx),
                class_label=y if y is not None else 0,
            ))
            hit_set = set(hit_idx)
            remaining = [t for i, t in enumerate(remaining) if i not in hit_set]
    return patterns
