"""End-to-end layer-1 lossless invariant.

The whole project rests on:

    layer1_cached(G) == layer1_standard(G)         (to FP rounding)

With partial-mask patterns, the cached layer-1 output for hit nodes is
``C_p_root + residual_X[v]``, which must equal the standard GCN's
``(A_hat @ X)[v, :]``. This file exercises both the hit path (with a
non-trivial mask -- i.e., a real residual contribution) and the miss
fallback path, on synthetic graphs (no dataset downloads).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch_geometric.data import Data

from src.data import (
    attach_pattern_ids_and_residual, augment_with_labels,
    collect_labeled_trees,
)
from src.models import CachedGCN, StandardGCN, sync_layer1_weights
from src.pattern_cache import PatternCache
from src.pattern_mining import mine_patterns


def make_toy_graph(num_nodes, edges, x_indices, num_features, y):
    src, dst = [], []
    for u, v in edges:
        src += [u, v]
        dst += [v, u]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    x = torch.zeros(num_nodes, num_features)
    for i, idx in enumerate(x_indices):
        x[i, idx] = 1.0
    return Data(x=x, edge_index=edge_index, y=torch.tensor([y]))


class TestLossless(unittest.TestCase):

    NUM_FEATURES = 3
    HIDDEN_DIM   = 8
    NUM_CLASSES  = 2

    def _build_cache_from(self, dataset, theta=1):
        labeled = collect_labeled_trees(dataset, depth_L=1)
        patterns = mine_patterns(labeled, theta=theta,
                                 num_features=self.NUM_FEATURES,
                                 per_class=False)
        cache = PatternCache()
        for p in patterns:
            cache.add(p)
        return cache

    def _z_std(self, std, data):
        return std.conv1(data.x, data.edge_index)

    def _z_cached(self, cached, data, device):
        C_p_root = cached.cache.C_p_root_packed().to(device)
        hit_mask = data.pattern_ids >= 0
        source = data.agg.clone()
        if hit_mask.any():
            pids = data.pattern_ids[hit_mask]
            source[hit_mask] = C_p_root[pids] + data.residual_X[hit_mask]
        return cached.W1(source)

    def test_uniform_features_full_mask(self):
        # Triangle of identical nodes: the structural group has one
        # member; the (canonical, mask=all True) pattern matches it.
        torch.manual_seed(0)
        g = make_toy_graph(3, [(0, 1), (1, 2), (2, 0)], [0, 0, 0],
                           self.NUM_FEATURES, 0)
        cache = self._build_cache_from([g], theta=1)
        aug = augment_with_labels([g], depth_L=1)
        aug = attach_pattern_ids_and_residual(aug, cache)

        # Every node should hit; every mask should be fully True.
        self.assertTrue((aug[0].pattern_ids >= 0).all().item())

        std    = StandardGCN(self.NUM_FEATURES, self.HIDDEN_DIM, self.NUM_CLASSES)
        cached = CachedGCN(self.NUM_FEATURES, self.HIDDEN_DIM,
                           self.NUM_CLASSES, cache)
        sync_layer1_weights(std, cached)
        std.eval(); cached.eval()
        device = torch.device("cpu")

        with torch.no_grad():
            z_std    = self._z_std(std, aug[0])
            z_cached = self._z_cached(cached, aug[0], device)
            diff = (z_std - z_cached).abs().max().item()
        self.assertLess(diff, 1e-5)

    def test_partial_mask_with_residual(self):
        # Two graphs with the SAME depth-1 structure at one node but
        # DIFFERENT features at one of the leaves. Mining with theta=2
        # should drop the variable child position from the mask, forcing
        # a non-trivial residual at training time.
        torch.manual_seed(0)
        # Star graph: center has 2 leaves. Vary feature at leaf 2.
        ga = make_toy_graph(3, [(0, 1), (0, 2)], [1, 0, 0],
                            self.NUM_FEATURES, 0)
        gb = make_toy_graph(3, [(0, 1), (0, 2)], [1, 0, 2],
                            self.NUM_FEATURES, 0)
        # gc gives a third tree to mine over.
        gc = make_toy_graph(3, [(0, 1), (0, 2)], [1, 0, 1],
                            self.NUM_FEATURES, 0)

        cache = self._build_cache_from([ga, gb, gc], theta=3)
        # Two structural groups: depth-1 tree of a center node (3 instances,
        # tree size 3) and depth-1 tree of a leaf (6 instances, tree size 2).
        self.assertEqual(len(cache), 2)
        # The center pattern's tree has 3 nodes (root + 2 leaves).
        center_pat = next(e for e in cache.entries if e.tree.num_nodes == 3)
        self.assertGreaterEqual(center_pat.freq, 3)
        self.assertFalse(center_pat.mask.all().item(),
                         "Mining should have dropped a variable position")

        aug = augment_with_labels([ga, gb, gc], depth_L=1)
        aug = attach_pattern_ids_and_residual(aug, cache)

        std    = StandardGCN(self.NUM_FEATURES, self.HIDDEN_DIM, self.NUM_CLASSES)
        cached = CachedGCN(self.NUM_FEATURES, self.HIDDEN_DIM,
                           self.NUM_CLASSES, cache)
        sync_layer1_weights(std, cached)
        std.eval(); cached.eval()
        device = torch.device("cpu")

        # Lossless on each augmented graph -- including the residual term.
        for data in aug:
            with torch.no_grad():
                z_std    = self._z_std(std, data)
                z_cached = self._z_cached(cached, data, device)
                diff = (z_std - z_cached).abs().max().item()
            self.assertLess(diff, 1e-5,
                            f"Lossless failed with diff {diff:.3e}")

        # Verify residual is non-zero somewhere -- proves the residual
        # path actually contributes.
        any_nonzero = any((data.residual_X.abs().sum() > 0).item()
                          for data in aug)
        self.assertTrue(any_nonzero,
                        "Expected non-trivial residual contribution")

    def test_unseen_graph_falls_back(self):
        # Cache built from one tiny graph; an unseen graph with a
        # different structure should miss entirely and use agg fallback.
        torch.manual_seed(0)
        g_train = make_toy_graph(3, [(0, 1), (1, 2), (2, 0)],
                                 [0, 0, 0], self.NUM_FEATURES, 0)
        cache = self._build_cache_from([g_train], theta=1)

        # Unseen graph: 5-cycle with one extra chord. Different degrees
        # at multiple nodes; canonical labels won't match the cache.
        g_test = make_toy_graph(
            5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)],
            [0, 1, 2, 0, 1], self.NUM_FEATURES, 0,
        )
        aug = augment_with_labels([g_test], depth_L=1)
        aug = attach_pattern_ids_and_residual(aug, cache)

        # Most or all nodes should miss; verify forward still matches std.
        std    = StandardGCN(self.NUM_FEATURES, self.HIDDEN_DIM, self.NUM_CLASSES)
        cached = CachedGCN(self.NUM_FEATURES, self.HIDDEN_DIM,
                           self.NUM_CLASSES, cache)
        sync_layer1_weights(std, cached)
        std.eval(); cached.eval()
        device = torch.device("cpu")

        with torch.no_grad():
            z_std    = self._z_std(std, aug[0])
            z_cached = self._z_cached(cached, aug[0], device)
            diff = (z_std - z_cached).abs().max().item()
        self.assertLess(diff, 1e-5,
                        f"Miss-path lossless failed: diff {diff:.3e}")


if __name__ == "__main__":
    unittest.main()
