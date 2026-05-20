"""Phase A: build and persist the pattern cache for a dataset.

Usage
-----
    python -m scripts.build_cache --dataset PROTEINS --depth-L 1 --theta 1
"""

import argparse
import os
import sys
import time

# Make src/ importable when running as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from src.data import (  # noqa: E402
    load_dataset, collect_labeled_trees, analyze_pattern_distribution
)
from src.pattern_mining import mine_patterns  # noqa: E402
from src.pattern_cache import PatternCache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="PROTEINS",
                    choices=["PROTEINS", "MUTAG", "NCI1", "ENZYMES"])
    ap.add_argument("--depth-L", type=int, default=1)
    ap.add_argument("--theta",   type=int, default=1,
                    help="minimum frequency for a pattern (absolute count)")
    ap.add_argument("--per-class", action="store_true", default=True)
    ap.add_argument("--no-per-class", dest="per_class", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=None,
                    help="path to save the cache (.pt). Defaults to "
                         "./cache/<dataset>_L<L>_theta<theta>.pt")
    args = ap.parse_args()

    print(f"=== Phase A: build pattern cache ===")
    print(f"dataset={args.dataset}  depth_L={args.depth_L}  theta={args.theta}  "
          f"per_class={args.per_class}  seed={args.seed}")

    print("\nLoading dataset...")
    train, val, test, in_dim, num_classes = load_dataset(args.dataset, args.seed)
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}")
    print(f"  in_dim={in_dim}  num_classes={num_classes}")

    print("\nDiagnostic: canonical-label distribution on TRAIN ...")
    t0 = time.time()
    dist = analyze_pattern_distribution(train, depth_L=args.depth_L)
    print(f"  unique labels: {len(dist)}")
    total_nodes = sum(dist.values())
    print(f"  total tree nodes: {total_nodes}")
    top50 = sum(c for _, c in dist.most_common(50))
    print(f"  top 50 labels cover: {top50}/{total_nodes} "
          f"({100*top50/total_nodes:.1f}%)")
    print(f"  diagnostic time: {(time.time()-t0):.2f}s")

    print("\nCollecting labeled trees for mining...")
    t0 = time.time()
    labeled = collect_labeled_trees(train, depth_L=args.depth_L)
    print(f"  collected {len(labeled)} (label, tree, class) triples in "
          f"{(time.time()-t0):.2f}s")

    print(f"\nMining patterns with theta={args.theta} "
          f"(per_class={args.per_class}) ...")
    t0 = time.time()
    patterns = mine_patterns(labeled, theta=args.theta,
                             num_features=in_dim,
                             per_class=args.per_class)
    print(f"  mined {len(patterns)} patterns in {(time.time()-t0):.2f}s")

    print("\nBuilding pattern cache (precomputing C_p) ...")
    t0 = time.time()
    cache = PatternCache()
    for p in patterns:
        cache.add(p)
    print(f"  built in {(time.time()-t0):.2f}s   |entries|={len(cache)}")

    out = args.output or os.path.join(
        "cache", f"{args.dataset}_L{args.depth_L}_theta{args.theta}.pt"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cache.save(out)
    print(f"\nSaved cache to {out}")


if __name__ == "__main__":
    main()
