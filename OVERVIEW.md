# Project Overview

This project implements a **lossless layer-1 caching scheme** for Graph
Convolutional Networks (GCNs). The math relies on one algebraic identity:

```
Z^(1) = A_hat @ X @ W^(1)        ← linear in X
H^(1) = ReLU(Z^(1))               ← nonlinearity breaks linearity for later layers
```

Because the layer-1 pre-activation is linear in `X`, we can split
`X = X_freq + X_res` and precompute `C_p = A_hat @ X_freq` *once per
recurring pattern*. At training time, layer 1 becomes:

```
Z^(1) = (C_p @ W^(1))   +   (A_hat @ X_res @ W^(1))
        └ cached, dense ┘   └ residual, sparse SpMM ┘
```

The expensive part of the standard SpMM is amortized across every node
that shares a pattern. The cache survives weight updates because it
does not contain `W`.

The scheme is **lossless** (it is an algebraic identity, not an
approximation), **layer-1 only** (ReLU breaks the identity past layer 1),
and **weight-independent** (the cache is invariant to training updates).

---

## Pipeline at a Glance

```
PHASE A: Offline preprocessing (run once per dataset)
─────────────────────────────────────────────────────
  scripts/build_cache.py
       │
       ├─► src/data.py             load_dataset() + collect_labeled_trees()
       ├─► src/computation_trees   extract depth-L tree at each node
       ├─► src/canonical.py        canonical_label() — Knuth tuples
       ├─► src/pattern_mining.py   mine_patterns(theta, per_class)
       └─► src/pattern_cache.py    precompute C_p, save to cache/*.pt

PHASE B: Training and comparison (run per experiment)
─────────────────────────────────────────────────────
  scripts/train_and_compare.py
       │
       ├─► PatternCache.load()
       ├─► src/data.py             augment_with_labels() + attach_pattern_ids()
       ├─► src/models.py           StandardGCN + CachedGCN
       └─► src/train.py            verify_lossless_full → run_experiment × seeds
                                   → report speedup, accuracy delta, hit rate
```

---

## Repository Layout

```
gcn_research/
├── OVERVIEW.md                ← this file
├── requirements.txt           ← torch, torch_geometric, numpy
│
├── src/                       ← reusable library code
│   ├── canonical.py               Tree dataclass + canonical_label()
│   ├── computation_trees.py       extract_computation_tree(), extract_all_trees()
│   ├── data.py                    load_dataset(), augment, attach_pattern_ids,
│   │                                analyze_pattern_distribution, set_seed
│   ├── pattern_mining.py          Pattern dataclass + mine_patterns(theta)
│   ├── pattern_cache.py           PatternCache + build_A_hat_for_tree
│   ├── models.py                  StandardGCN, CachedGCN, sync_layer1_weights
│   └── train.py                   train_one_epoch, evaluate, run_experiment,
│                                    verify_lossless_full, cache_hit_rate
│
├── scripts/                   ← executable drivers
│   ├── build_cache.py             Phase A driver
│   └── train_and_compare.py       Phase B driver
│
└── tests/                     ← unit + integration tests
    ├── test_canonical.py          isomorphism check for canonical labels
    ├── test_pattern_mining.py     pattern recovery, theta, per-class
    ├── test_cache_lookup.py       add/lookup/save/load + C_p correctness
    └── test_lossless.py           layer1_cached == layer1_standard
```

---

## What Each File Does

### `src/canonical.py` — Tree Isomorphism

The `Tree` dataclass holds the rooted computation tree:
- `features[i]`: feature index of tree node i (root is 0)
- `degrees[i]`:  ORIGINAL-graph degree of the node tree-node i was extracted
                from (needed for symmetric GCN normalization)
- `children[i]`: list of child indices

`canonical_label(tree)` returns a deterministic string via Knuth tuples:
leaf labels are `(feature, degree)`; internal labels are
`(feature, degree, sorted_tuple_of_child_labels)`. Two trees produce
the same label iff they are isomorphic AND their features+degrees match
position-by-position.

### `src/computation_trees.py` — BFS Tree Extraction

`extract_computation_tree(adj, x_indices, degrees, root, L)` builds the
depth-L rooted tree at `root` via BFS, allowing revisits (non-simple
walks) — this matches the L-hop receptive field of message passing.

`extract_all_trees(edge_index, x_indices, num_nodes, L)` returns one
tree per graph node.

### `src/data.py` — Dataset I/O and Augmentation

- `load_dataset(name, seed)`: loads a TUDataset (PROTEINS, MUTAG, NCI1,
  ENZYMES) and splits 80/10/10 deterministically.
- `precompute_aggregation(x, edge_index, num_nodes)`: computes
  `A_hat @ X` matching PyG GCNConv's defaults (add_self_loops=True,
  symmetric normalize=True). Used by `CachedGCN` for the miss-fallback
  path.
- `augment_with_labels(dataset, depth_L)`: per Data object, attaches
  `x` (float), `agg`, and `canonical_labels`.
- `attach_pattern_ids(dataset, cache)`: per Data, replaces canonical
  labels with a `pattern_ids` long tensor (-1 = miss).
- `collect_labeled_trees(dataset)`: gathers `(label, tree, class)`
  triples for the miner.
- `analyze_pattern_distribution(dataset)`: diagnostic frequency
  Counter over canonical labels.

### `src/pattern_mining.py` — Frequent Pattern Extraction

`mine_patterns(labeled_trees, theta, num_features, per_class)` groups
trees by canonical label (per class if requested), keeps groups with
frequency ≥ `theta`, and emits one `Pattern` per group:
- `mask` is fully True (every position fixed)
- `X_freq` is the one-hot feature tensor from the representative tree
- `freq` is the group's size
- `class_label` is the originating class

> **Status: placeholder mining.** The current implementation matches
> trees by exact (structure + features + degrees), so a "pattern" is
> just a whole-tree exact match. The intended scheme — where one pattern
> covers many trees that share STRUCTURE but vary at unmasked feature
> positions — still needs to be implemented. See the docstring of
> `pattern_mining.py` for the precise change required. The rest of the
> pipeline (cache, model, training loop, lossless check) is already set
> up to handle a non-trivial mask and a non-zero `X_res`.

### `src/pattern_cache.py` — Storage + Precomputation + Lookup

- `build_A_hat_for_tree(tree)`: builds the tree's normalized adjacency
  using ORIGINAL-graph degrees. This is the key trick that makes
  `(A_hat_tree @ X)[root] = (A_hat @ X)[v]` for any matching graph node
  v — the degrees must be the original ones, not the tree's local
  degrees.
- `PatternCache.add(pattern)`: assigns a pattern id, precomputes
  `C_p = A_hat_p @ X_freq` once (with `requires_grad=False`).
- `PatternCache.lookup_id(label)`: returns the pattern id for a label
  or None on miss.
- `PatternCache.C_p_root_packed()`: returns the [P, in_dim] tensor of
  root rows for batched gather at training time.
- `save / load`: torch.save with weights_only=False so dataclass
  payloads round-trip.

### `src/models.py` — Standard and Cached GCNs

- `StandardGCN`: vanilla 2-layer GCN (GCNConv + GCNConv + mean pool +
  Linear). Reference for the lossless invariant.
- `CachedGCN`: same architecture, layer 1 replaced by:
  1. Gather `C_p_root[pattern_ids]` for hit nodes
  2. Fall back to `agg[v]` for miss nodes (pattern_id == -1)
  3. Single Linear (`W1`) over the merged source tensor
  4. Standard layer 2 (GCNConv) and pooling
- `sync_layer1_weights(std, cached)`: copies `std.conv1.lin.weight` →
  `cached.W1.weight` and `std.conv1.bias` → `cached.W1.bias`. Used in
  the lossless check.

### `src/train.py` — Loop, Evaluation, Verification

- `train_one_epoch / evaluate`: dispatch standard vs cached forward.
- `verify_lossless_full(std, cached, samples, device)`: syncs layer-1
  weights, then for every sample computes `z_std = std.conv1(...)` and
  `z_cached = cached.W1(source)` and reports the maximum abs diff.
  Must be < 1e-5.
- `run_experiment(...)`: per-seed training loop; returns
  `{best_val, test_at_best_val, avg_epoch_time_ms, total_train_time_s}`.
- `cache_hit_rate(dataset)`: fraction of nodes whose pattern is in the
  cache.

### `scripts/build_cache.py` — Phase A driver

1. Loads dataset.
2. Diagnostics: distribution of canonical labels, top-50 coverage.
3. Collects `(label, tree, class)` triples from the train split.
4. Mines patterns with the given `theta`.
5. Builds the cache, precomputes `C_p` per pattern.
6. Saves to `cache/<dataset>_L<L>_theta<theta>.pt`.

### `scripts/train_and_compare.py` — Phase B driver

1. Loads the cache.
2. Augments train/val/test with `agg` and `pattern_ids`.
3. Reports cache hit rate per split.
4. Runs `verify_lossless_full` on train and test samples.
5. For each seed: trains StandardGCN, then CachedGCN, with identical
   data order; collects best val acc, test@best-val, per-epoch time.
6. Prints mean ± std across seeds and the per-epoch speedup.

### `tests/test_*.py`

Run all with `python -m unittest discover tests`, or one at a time
e.g. `python -m unittest tests.test_lossless`.

- `test_canonical.py`: isomorphism (sibling-permutation), feature-only
  vs degree-only changes, hashability.
- `test_pattern_mining.py`: pattern recovery, threshold monotonicity,
  per-class separation, mask/X_freq shape.
- `test_cache_lookup.py`: add/lookup roundtrip, `requires_grad=False`,
  `C_p` numerical correctness, save/load roundtrip.
- `test_lossless.py`: lossless on a synthetic train set, on an unseen
  graph that exercises the miss-path. Does not require dataset
  downloads.

---

## How to Run

The project already has a working Python 3.12 venv at `.venv/`. On
PowerShell, the three commands you need are:

```powershell
# 1. (optional) run the test suite. Should print "OK" with 18 tests.
.\.venv\Scripts\python.exe -m unittest discover tests

# 2. Phase A: build the pattern cache for PROTEINS.
#    Output: cache\PROTEINS_L1_theta1.pt
.\.venv\Scripts\python.exe -m scripts.build_cache --dataset PROTEINS

# 3. Phase B: train StandardGCN vs CachedGCN, print comparison.
.\.venv\Scripts\python.exe -m scripts.train_and_compare `
    --dataset PROTEINS `
    --cache-path cache\PROTEINS_L1_theta1.pt `
    --seeds 0 1 2 3 4 --epochs 100
```

To test the other datasets:

```powershell
foreach ($D in "MUTAG", "NCI1", "ENZYMES") {
    .\.venv\Scripts\python.exe -m scripts.build_cache --dataset $D
    .\.venv\Scripts\python.exe -m scripts.train_and_compare `
        --dataset $D --cache-path "cache\${D}_L1_theta1.pt" `
        --seeds 0 1 2 3 4 --epochs 100
}
```

> **Note.** You must run with `-m scripts.build_cache` (module mode),
> NOT `python scripts/build_cache.py`. The module form sets up the
> import paths correctly so that `from src.data import ...` works.
> If you "hit run" inside an IDE, make sure the interpreter is set to
> `.venv\Scripts\python.exe` and that the working directory is the
> project root.

---

## Design Choices

- **Lossless, not lossy.** No quantization. The lossless invariant
  (`layer1_cached == layer1_standard` to FP rounding) is the
  load-bearing correctness check and must hold for every change.
- **Layer-1 only.** ReLU breaks linearity past layer 1, so the
  algebraic decomposition does not extend to deeper layers.
- **Depth `L = 1` by default.** Smaller patterns recur more often and
  mining is faster. `L = 2` is supported via the `--depth-L` flag and
  is worth trying once the mining strategy is replaced.
- **Per-class mining (default).** Frequencies are counted separately
  per graph label; flip with `--no-per-class` in `build_cache.py`.

---

## What's Not Yet Implemented

The core idea of this project — pattern mining over *sub-features* of
the computation tree, so that one pattern can cover many trees that
share structure but differ at unmasked feature positions — is still
TODO. The current mining function (`src/pattern_mining.py`) is a
structural placeholder that matches trees exactly; replacing it with a
real sub-feature search is the next implementation step.

Other items to revisit once sub-feature mining lands:

1. **Per-dimension feature masks** (finer than per-position masks).
2. **Cache eviction policy** for very large datasets (`> 100k` nodes).
3. **`torch_scatter` integration** if Python-level pattern grouping
   becomes a forward-pass bottleneck.
4. **Approximate-match fallback** at test time: instead of falling back
   to the standard SpMM on cache misses, match against a less-specific
   pattern. Currently misses go through the exact (and strictly
   lossless) SpMM path.
5. **`L = 2` cache patterns** — larger receptive fields, less
   recurrence, but bigger per-pattern speedup when there are hits.
