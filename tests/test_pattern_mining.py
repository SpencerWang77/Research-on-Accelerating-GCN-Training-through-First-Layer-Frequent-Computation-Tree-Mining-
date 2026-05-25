"""Tests for src/pattern_mining.py -- sub-feature pattern recovery."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.canonical import Tree, canonical_label
from src.pattern_mining import mine_patterns


def make_tree(features, degrees, children):
    return Tree(features=features, degrees=degrees, children=children)


class TestPatternMining(unittest.TestCase):

    def test_full_mask_when_features_uniform(self):
        # 5 trees with identical (structure + features). Mining should
        # keep the full mask.
        t = make_tree([0, 1], [1, 1], [[1], []])
        labeled = [(canonical_label(t), t, 0)] * 5
        patterns = mine_patterns(labeled, theta=3, num_features=4,
                                 per_class=False)
        self.assertEqual(len(patterns), 1)
        p = patterns[0]
        self.assertTrue(p.mask.all().item())
        self.assertEqual(p.freq, 5)

    def test_mask_drops_variable_position(self):
        # Structural group of 5 trees. All agree on root feature; child
        # feature varies (3 with feat 1, 2 with feat 2).
        trees = [
            make_tree([0, 1], [1, 1], [[1], []]),
            make_tree([0, 1], [1, 1], [[1], []]),
            make_tree([0, 1], [1, 1], [[1], []]),
            make_tree([0, 2], [1, 1], [[1], []]),
            make_tree([0, 2], [1, 1], [[1], []]),
        ]
        labeled = [(canonical_label(t), t, 0) for t in trees]
        # theta=4 forces the miner to drop the variable child position
        # to gain 5 hits instead of 3.
        patterns = mine_patterns(labeled, theta=4, num_features=4,
                                 per_class=False)
        self.assertEqual(len(patterns), 1)
        p = patterns[0]
        self.assertTrue(p.mask[0].item())       # root still masked
        self.assertFalse(p.mask[1].item())      # child unmasked (was variable)
        self.assertEqual(p.X_freq[0, 0].item(), 1.0)
        self.assertTrue((p.X_freq[1] == 0).all().item())
        self.assertEqual(p.freq, 5)

    def test_threshold_below_skipped(self):
        t = make_tree([0, 1], [1, 1], [[1], []])
        labeled = [(canonical_label(t), t, 0)] * 2
        patterns = mine_patterns(labeled, theta=5, num_features=4,
                                 per_class=False)
        self.assertEqual(len(patterns), 0)

    def test_per_class_split(self):
        t = make_tree([0, 1], [1, 1], [[1], []])
        labeled = [(canonical_label(t), t, 0)] * 3 + \
                  [(canonical_label(t), t, 1)] * 3
        patterns = mine_patterns(labeled, theta=2, num_features=4,
                                 per_class=True)
        classes = sorted({p.class_label for p in patterns})
        self.assertEqual(classes, [0, 1])

    def test_exact_mode_one_pattern_per_unique_tree(self):
        # Two distinct (features+structure) trees, each repeated 3 times.
        # Exact mode should emit two full-mask patterns.
        t_a = make_tree([0, 1], [1, 1], [[1], []])
        t_b = make_tree([2, 1], [1, 1], [[1], []])  # different root feature
        from src.canonical import canonical_label as cl
        labeled = [(cl(t_a, mode="exact"), t_a, 0)] * 3 + \
                  [(cl(t_b, mode="exact"), t_b, 0)] * 3
        patterns = mine_patterns(labeled, theta=2, num_features=4,
                                 per_class=False, mode="exact")
        self.assertEqual(len(patterns), 2)
        for p in patterns:
            self.assertTrue(p.mask.all().item())     # exact mode => full mask
            self.assertEqual(p.freq, 3)

    def test_exact_mode_threshold(self):
        t_a = make_tree([0, 1], [1, 1], [[1], []])
        from src.canonical import canonical_label as cl
        labeled = [(cl(t_a, mode="exact"), t_a, 0)] * 2
        patterns = mine_patterns(labeled, theta=5, num_features=4,
                                 per_class=False, mode="exact")
        self.assertEqual(len(patterns), 0)

    def test_different_structures_are_separate_groups(self):
        # Star of 2 vs star of 3 children -- different structural labels
        # so different groups; only one of them reaches theta.
        t2 = make_tree([0, 1, 2], [2, 1, 1], [[1, 2], [], []])
        t3 = make_tree([0, 1, 2, 3], [3, 1, 1, 1], [[1, 2, 3], [], [], []])
        labeled = [(canonical_label(t2), t2, 0)] * 5 + \
                  [(canonical_label(t3), t3, 0)] * 1
        patterns = mine_patterns(labeled, theta=3, num_features=5,
                                 per_class=False)
        self.assertEqual(len(patterns), 1)
        self.assertEqual(patterns[0].tree.num_nodes, 3)


if __name__ == "__main__":
    unittest.main()
