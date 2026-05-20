"""Sub-feature frequent-pattern mining.

For each (structural canonical label, class) group of canonicalized trees:

  1. Greedily find a (mask, X_freq) signature with >= theta agreements:
     - Start mask = all True, X_freq[u] = one-hot of the per-position
       mode feature across the group.
     - If fewer than theta trees agree on every masked position, drop the
       most variable position (lowest mode count) and retry. Repeat until
       theta agreements are reached, or no useful mask remains.

  2. Emit the pattern, REMOVE the matching trees from the group, and
     restart at step 1 with the leftovers. This iterative peeling means
     a structural group can contribute MULTIPLE patterns -- one per
     dominant sub-feature signature inside it.

The output is a list of Pattern objects, possibly several under the
same structural label. Trees whose features never match any emitted
pattern become cache misses and use the standard SpMM fallback (which
remains lossless by construction).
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
    X_freq: torch.Tensor        # [num_tree_nodes, num_features]; zero outside mask
    freq: int
    class_label: int


def _hits_set(feats: torch.Tensor,
              mode_indices: torch.Tensor,
              mask: torch.Tensor):
    """Indices of trees whose features agree with mode_indices on every
    masked position. Returns a Python set for cheap membership checks."""
    if not mask.any():
        return set(range(feats.size(0)))
    cols = mask.nonzero(as_tuple=True)[0]
    agree = (feats[:, cols] == mode_indices[cols].unsqueeze(0)).all(dim=-1)
    return set(agree.nonzero(as_tuple=True)[0].tolist())


def _greedy_pattern(trees: List[Tree],
                    theta: int,
                    num_features: int,
                    min_mask: int) -> Optional[Tuple[torch.Tensor, torch.Tensor, List[int]]]:
    """Find one (mask, X_freq) signature with >= theta agreements among
    the given list of canonicalized trees, using the greedy
    drop-least-frequent-position heuristic.

    Returns (mask, X_freq, hit_indices) or None if no signature with
    >= theta agreements and at least min_mask masked positions exists.
    """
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


def mine_patterns(labeled_trees: List[Tuple[str, Tree, int]],
                  theta: int,
                  num_features: int,
                  per_class: bool = True,
                  min_mask: int = 1) -> List[Pattern]:
    """Iterative peeling: emit one pattern per dominant sub-feature
    signature, per (structural label, class) group.

    Parameters
    ----------
    labeled_trees : list of (structural_label, canonical_tree, class_label).
    theta         : minimum number of trees that must agree on a pattern's
                    masked feature signature for the pattern to be emitted.
    num_features  : feature dimensionality (for X_freq one-hot tensors).
    per_class     : if True, mine separately per class label.
    min_mask      : minimum number of masked positions a pattern must keep.
                    Patterns with fewer masked positions would essentially
                    duplicate the miss-fallback, so they are skipped.
    """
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
