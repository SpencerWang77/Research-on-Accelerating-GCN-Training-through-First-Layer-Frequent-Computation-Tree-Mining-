"""Tests for the GCN layer-1 caching pipeline.

Each module under src/ has a paired test module here. The most load-bearing
test is test_lossless: any change to canonical labeling, mining, cache, or
the cached forward pass MUST keep test_lossless passing -- it is the only
invariant that proves we have not introduced an approximation error.
"""
