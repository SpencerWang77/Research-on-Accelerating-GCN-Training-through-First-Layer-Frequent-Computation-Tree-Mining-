"""Canonical labeling and canonicalization for rooted computation trees.

Two label modes are supported:

  - 'exact'      : label includes features AND degrees. Two trees with
                   the same label are structurally AND featurally
                   identical -- exact tree matching, MIRAGE-style.

  - 'subfeature' : label uses degrees + shape only, no features. Two
                   trees with the same label have the same structure
                   but may differ in features; sub-feature mining then
                   picks a (mask, X_freq) signature inside each group.

In subfeature mode, ``canonicalize_tree`` is also used to rewrite the
tree's child order into a deterministic layout so position-by-position
feature comparisons are well-defined. Exact mode does not need this
rewriting -- the label encodes everything needed for matching.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Tree:
    """Rooted computation tree.

    features[i] : feature index at tree position i (root = 0).
    degrees[i]  : ORIGINAL graph degree of the node that tree-position i
                  was extracted from. Required for the GCN's symmetric
                  normalization to match.
    children[i] : tree-node indices that are children of position i.
    """
    features: List[int]
    degrees:  List[int]
    children: List[List[int]] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.features)


# ---- label flavors --------------------------------------------------------

def _structural_label(tree: Tree, node: int):
    """Knuth tuple using degrees + shape only. Features ignored."""
    d = tree.degrees[node]
    if not tree.children[node]:
        return (d,)
    sub = tuple(sorted(_structural_label(tree, c) for c in tree.children[node]))
    return (d, sub)


def _full_label(tree: Tree, node: int):
    """Knuth tuple using features AND degrees AND shape. Exact match."""
    f = tree.features[node]
    d = tree.degrees[node]
    if not tree.children[node]:
        return (f, d)
    sub = tuple(sorted(_full_label(tree, c) for c in tree.children[node]))
    return (f, d, sub)


def _featural_label(tree: Tree, node: int):
    """Tiebreaker used by canonicalize_tree to disambiguate siblings
    that have the same structural label."""
    f = tree.features[node]
    if not tree.children[node]:
        return (f,)
    keyed = sorted(tree.children[node],
                   key=lambda c: (_structural_label(tree, c),
                                  _featural_label(tree, c)))
    sub = tuple(_featural_label(tree, c) for c in keyed)
    return (f, sub)


def canonical_label(tree: Tree, mode: str = "subfeature") -> str:
    """Canonical string label.

    mode='exact'      : full Knuth tuple (features + degrees + shape).
    mode='subfeature' : structure + degrees, no features.
    """
    if mode == "exact":
        return repr(_full_label(tree, 0))
    if mode == "subfeature":
        return repr(_structural_label(tree, 0))
    raise ValueError(f"Unknown mode: {mode!r}")


# ---- canonicalize the tree's position ordering (subfeature mode only) ----

def canonicalize_tree(tree: Tree) -> Tuple[Tree, List[int]]:
    """Reorder children at every node so positions are deterministic.

    Used only in subfeature mode: when trees with the same structural
    label have different feature multisets at the same orbit, position
    ordering would otherwise be ambiguous. Sorting by
    (structural_subtree_label, featural_subtree_label) makes positions
    consistent across all trees in a structural group.

    Returns
    -------
    new_tree   : the canonical tree (a fresh Tree).
    old_to_new : list of length n; old_to_new[i] is the new position
                 of input tree's position i. Used to remap auxiliary
                 data (e.g. graph_nodes_per_position).
    """
    n = tree.num_nodes
    struct_keys: List = [None] * n
    feat_keys:   List = [None] * n

    def compute(node: int) -> None:
        if not tree.children[node]:
            struct_keys[node] = (tree.degrees[node],)
            feat_keys[node]   = (tree.features[node],)
            return
        for c in tree.children[node]:
            compute(c)
        kids_sorted = sorted(tree.children[node],
                             key=lambda c: (struct_keys[c], feat_keys[c]))
        struct_keys[node] = (tree.degrees[node],
                             tuple(struct_keys[c] for c in kids_sorted))
        feat_keys[node]   = (tree.features[node],
                             tuple(feat_keys[c]   for c in kids_sorted))

    compute(0)

    new_features: List[int]       = []
    new_degrees:  List[int]       = []
    new_children: List[List[int]] = []
    old_to_new = [-1] * n

    def visit(old_node: int) -> int:
        new_idx = len(new_features)
        old_to_new[old_node] = new_idx
        new_features.append(tree.features[old_node])
        new_degrees.append(tree.degrees[old_node])
        new_children.append([])
        kids_sorted = sorted(tree.children[old_node],
                             key=lambda c: (struct_keys[c], feat_keys[c]))
        for old_child in kids_sorted:
            child_new_idx = visit(old_child)
            new_children[new_idx].append(child_new_idx)
        return new_idx

    visit(0)

    canon = Tree(features=new_features,
                 degrees=new_degrees,
                 children=new_children)
    return canon, old_to_new
