"""Depth-L computation tree extraction.

For each node v in a graph G, we build the rooted depth-L tree of all
walks from v. Revisits are NOT deduplicated -- the depth-L computation
tree is the full L-hop receptive field of message passing, in which a
node can appear multiple times when reachable by multiple walks.

Each extraction returns the tree AND a parallel list mapping each
tree position to the GRAPH NODE it was taken from. We need that map
later (in data.py) to look up X values at unmasked positions when
computing the residual aggregation.
"""

from typing import List, Tuple

import torch

from .canonical import Tree


def build_adjacency(edge_index: torch.Tensor, num_nodes: int) -> List[List[int]]:
    """edge_index [2, E] -> adjacency list. PyG stores undirected edges in
    both directions so this gives the full neighborhood per node."""
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    for src, dst in edge_index.t().tolist():
        adj[src].append(dst)
    return adj


def graph_degrees(adj: List[List[int]]) -> List[int]:
    """Original-graph degree (no self-loop) for each node."""
    return [len(a) for a in adj]


def extract_computation_tree(adj: List[List[int]],
                             x_indices: List[int],
                             degrees: List[int],
                             root: int,
                             L: int) -> Tuple[Tree, List[int]]:
    """Build the depth-L rooted computation tree at `root`.

    Returns
    -------
    tree : Tree (NOT yet canonicalized; children are in adjacency order)
    graph_nodes : list[int] of length tree.num_nodes; graph_nodes[i] is
                  the ORIGINAL graph node that tree-position i was taken
                  from. graph_nodes[0] == root by construction.
    """
    features = [x_indices[root]]
    degs     = [degrees[root]]
    children: List[List[int]] = [[]]
    graph_nodes = [root]
    current_level = [(0, root)]

    for _ in range(L):
        next_level = []
        for tree_id, graph_id in current_level:
            for nbr in adj[graph_id]:
                new_id = len(features)
                features.append(x_indices[nbr])
                degs.append(degrees[nbr])
                children.append([])
                graph_nodes.append(nbr)
                children[tree_id].append(new_id)
                next_level.append((new_id, nbr))
        current_level = next_level

    tree = Tree(features=features, degrees=degs, children=children)
    return tree, graph_nodes


def extract_all_trees(edge_index: torch.Tensor,
                      x_indices: List[int],
                      num_nodes: int,
                      L: int) -> List[Tuple[Tree, List[int]]]:
    """One (tree, graph_nodes) pair per node in the graph."""
    adj = build_adjacency(edge_index, num_nodes)
    degs = graph_degrees(adj)
    return [extract_computation_tree(adj, x_indices, degs, v, L)
            for v in range(num_nodes)]
