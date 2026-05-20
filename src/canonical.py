"""Canonical labeling and canonicalization for rooted computation trees.

Two labelings live here:

- ``canonical_label(tree)`` -- STRUCTURE ONLY. Uses degrees + shape; ignores
  features. Two trees with the same canonical_label are structurally
  isomorphic, but may differ in node features. This is the key used to
  group trees during sub-feature pattern mining.

- ``canonicalize_tree(tree)`` -- produces a tree whose children at every
  internal node are sorted by (structural_key, featural_key_as_tiebreaker).
  The result has a deterministic position ordering: two trees that are
  structurally isomorphic AND have the same feature multiset at every
  orbit will canonicalize to the same positional layout. Used to give the
  miner a well-defined "position i" across trees in a structural group.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Tree:
    """Rooted computation tree.

    features[i] : feature index at tree position i (root = 0).
    degrees[i]  : ORIGINAL graph degree of the node that tree-position i was
                  extracted from. Required for the GCN's symmetric
                  normalization to match.
    children[i] : tree-node indices that are children of position i.
    """
    features: List[int]
    degrees:  List[int]
    children: List[List[int]] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.features)


# ---- structural and featural labels --------------------------------------

def _structural_label(tree: Tree, node: int):
    """Knuth tuple using degrees + shape only. No features."""
    d = tree.degrees[node]
    if not tree.children[node]:
        return (d,)
    sub = tuple(sorted(_structural_label(tree, c) for c in tree.children[node]))
    return (d, sub)


def _featural_label(tree: Tree, node: int):
    """Auxiliary label using features. Used only as the tiebreaker when
    children share a structural label, so canonicalization stays
    deterministic across siblings."""
    f = tree.features[node]
    if not tree.children[node]:
        return (f,)
    # Sort children by joint (struct, feat) key to keep the featural label
    # consistent with the canonical ordering.
    keyed = sorted(tree.children[node],
                   key=lambda c: (_structural_label(tree, c),
                                  _featural_label(tree, c)))
    sub = tuple(_featural_label(tree, c) for c in keyed)
    return (f, sub)


def canonical_label(tree: Tree) -> str:
    """Structure-only canonical label.

    Trees with the same label are structurally isomorphic. Features may
    still differ; that is what the sub-feature mining captures.
    """
    return repr(_structural_label(tree, 0))


# ---- canonicalize the tree's position ordering ---------------------------

def canonicalize_tree(tree: Tree) -> Tuple[Tree, List[int]]:
    """Reorder children at every node so positions are deterministic.

    Sort key per child = (structural_subtree_label, featural_subtree_label).
    Tie-breaking by features ensures that two trees with the same
    structural label AND the same feature multiset at every orbit
    canonicalize to the same positional layout.

    Returns
    -------
    new_tree : the canonical tree (a fresh Tree, the input is not mutated).
    old_to_new : list of length n; old_to_new[i] is the new position of
                 input tree's position i. Used to remap auxiliary data
                 (e.g. graph_nodes_per_position) into the canonical layout.
    """
    n = tree.num_nodes
    struct_keys: List = [None] * n
    feat_keys:   List = [None] * n

    # Post-order DFS to compute keys without mutating the input tree.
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

    # DFS once more in canonical order to assign new indices.
    new_features: List[int]      = []
    new_degrees:  List[int]      = []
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
