"""Tests for src/pattern_cache.py."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.canonical import Tree, canonical_label
from src.pattern_cache import PatternCache, build_A_hat_for_tree
from src.pattern_mining import mine_patterns


def make_tree(features, degrees, children):
    return Tree(features=features, degrees=degrees, children=children)


class TestPatternCache(unittest.TestCase):

    def _build_simple_cache(self, num_features=5):
        t_small = make_tree([0, 1], [1, 1], [[1], []])
        t_big   = make_tree([2, 3, 4], [2, 1, 1], [[1, 2], [], []])
        labeled = [(canonical_label(t_small), t_small, 0)] * 3 + \
                  [(canonical_label(t_big),   t_big,   0)] * 3
        patterns = mine_patterns(labeled, theta=2,
                                 num_features=num_features,
                                 per_class=False)
        cache = PatternCache()
        for p in patterns:
            cache.add(p)
        return cache, t_small, t_big

    def test_lookup_returns_pid(self):
        cache, t_small, t_big = self._build_simple_cache()
        self.assertIsNotNone(cache.lookup_id(canonical_label(t_small)))
        self.assertIsNotNone(cache.lookup_id(canonical_label(t_big)))
        self.assertIsNone(cache.lookup_id("nonexistent"))

    def test_C_p_no_grad(self):
        cache, t_small, _ = self._build_simple_cache()
        pid = cache.lookup_id(canonical_label(t_small))
        self.assertFalse(cache.entries[pid].C_p.requires_grad)
        self.assertFalse(cache.entries[pid].A_hat_p_row0.requires_grad)

    def test_C_p_matches_manual_aggregation(self):
        cache, t_small, _ = self._build_simple_cache(num_features=5)
        pid = cache.lookup_id(canonical_label(t_small))
        e = cache.entries[pid]
        A_hat = build_A_hat_for_tree(e.tree)
        expected = A_hat @ e.X_freq
        self.assertTrue(torch.allclose(e.C_p, expected, atol=1e-6))

    def test_A_hat_row0_present(self):
        cache, t_small, _ = self._build_simple_cache()
        e = cache.entries[cache.lookup_id(canonical_label(t_small))]
        self.assertEqual(e.A_hat_p_row0.shape, (e.tree.num_nodes,))
        # Should agree with the full A_hat's row 0.
        full = build_A_hat_for_tree(e.tree)
        self.assertTrue(torch.allclose(e.A_hat_p_row0, full[0], atol=1e-6))

    def test_C_p_root_packed_shape(self):
        cache, _, _ = self._build_simple_cache(num_features=5)
        packed = cache.C_p_root_packed()
        self.assertEqual(packed.shape, (len(cache), 5))

    def test_save_load_roundtrip(self):
        cache, _, _ = self._build_simple_cache()
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            cache.save(path)
            loaded = PatternCache.load(path)
            self.assertEqual(len(loaded), len(cache))
            for a, b in zip(cache.entries, loaded.entries):
                self.assertEqual(a.canonical_label, b.canonical_label)
                self.assertTrue(torch.allclose(a.C_p, b.C_p))
                self.assertTrue(torch.allclose(a.A_hat_p_row0, b.A_hat_p_row0))
                self.assertTrue(torch.equal(a.mask, b.mask))
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
