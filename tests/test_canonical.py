"""Tests for src/canonical.py -- structural labels and canonicalization."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.canonical import Tree, canonical_label, canonicalize_tree


def make_tree(features, degrees, children):
    return Tree(features=features, degrees=degrees, children=children)


class TestCanonicalLabel(unittest.TestCase):

    def test_features_do_not_affect_label(self):
        # Same shape, same degrees, DIFFERENT features -- label should match.
        t1 = make_tree([0, 1], [1, 1], [[1], []])
        t2 = make_tree([2, 3], [1, 1], [[1], []])
        self.assertEqual(canonical_label(t1), canonical_label(t2))

    def test_isomorphic_sibling_swap(self):
        t1 = make_tree([0, 1, 2], [2, 1, 1], [[1, 2], [], []])
        t2 = make_tree([0, 1, 2], [2, 1, 1], [[2, 1], [], []])
        self.assertEqual(canonical_label(t1), canonical_label(t2))

    def test_different_degrees(self):
        t1 = make_tree([0, 1], [1, 1], [[1], []])
        t2 = make_tree([0, 1], [2, 1], [[1], []])
        self.assertNotEqual(canonical_label(t1), canonical_label(t2))

    def test_different_shape(self):
        t1 = make_tree([0, 1, 2], [2, 1, 1], [[1, 2], [], []])
        t2 = make_tree([0, 1, 2], [1, 2, 1], [[1], [2], []])
        self.assertNotEqual(canonical_label(t1), canonical_label(t2))

    def test_singleton(self):
        t = make_tree([5], [3], [[]])
        self.assertEqual(canonical_label(t), canonical_label(t))


class TestCanonicalizeTree(unittest.TestCase):

    def test_canonical_order_idempotent(self):
        t1 = make_tree([0, 1, 2], [2, 1, 1], [[1, 2], [], []])
        c1, _ = canonicalize_tree(t1)
        c2, _ = canonicalize_tree(c1)
        self.assertEqual(c1.features, c2.features)
        self.assertEqual(c1.degrees, c2.degrees)
        self.assertEqual(c1.children, c2.children)

    def test_swapped_siblings_canonicalize_equal(self):
        # Same multiset of children -- canonicalization should yield the
        # same positional layout regardless of original child order.
        t1 = make_tree([0, 1, 2], [2, 1, 1], [[1, 2], [], []])
        t2 = make_tree([0, 2, 1], [2, 1, 1], [[1, 2], [], []])  # swapped feats at children
        c1, _ = canonicalize_tree(t1)
        c2, _ = canonicalize_tree(t2)
        self.assertEqual(c1.features, c2.features)
        self.assertEqual(c1.degrees, c2.degrees)

    def test_old_to_new_permutation(self):
        # Children at the root should be reordered by (struct, feat),
        # which here is just feature index since they have equal degree.
        t = make_tree([5, 7, 3], [2, 1, 1], [[1, 2], [], []])
        c, old_to_new = canonicalize_tree(t)
        # Root maps to root.
        self.assertEqual(old_to_new[0], 0)
        # The feat=3 child should land at position 1, feat=7 at position 2.
        self.assertEqual(c.features[1], 3)
        self.assertEqual(c.features[2], 7)


if __name__ == "__main__":
    unittest.main()
