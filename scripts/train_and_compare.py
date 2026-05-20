"""Phase B: train Standard vs Cached GCN and compare.

Loads the prebuilt cache, augments the dataset with pattern ids, runs
lossless verification, then trains both models for N epochs across S
seeds, and prints a comparison table.

Usage
-----
    # First build the cache:
    python -m scripts.build_cache --dataset PROTEINS

    # Then run the experiment:
    python -m scripts.train_and_compare --dataset PROTEINS \
        --cache-path cache/PROTEINS_L1_theta1.pt --seeds 0 1 2 3 4
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from src.data import (  # noqa: E402
    load_dataset, augment_with_labels, attach_pattern_ids_and_residual,
    set_seed,
)
from src.models import StandardGCN, CachedGCN, sync_layer1_weights  # noqa: E402
from src.pattern_cache import PatternCache  # noqa: E402
from src.train import (  # noqa: E402
    cache_hit_rate, run_experiment, verify_lossless_full
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="PROTEINS")
    ap.add_argument("--cache-path", default=None,
                    help="defaults to cache/<dataset>_L1_theta1.pt")
    ap.add_argument("--depth-L", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--device", default=None,
                    help="cuda or cpu; defaults to auto")
    args = ap.parse_args()

    device = torch.device(
        args.device if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"=== Phase B: train + compare ===")
    print(f"device={device}  dataset={args.dataset}  epochs={args.epochs}  "
          f"seeds={args.seeds}")

    cache_path = args.cache_path or os.path.join(
        "cache", f"{args.dataset}_L{args.depth_L}_theta1.pt"
    )
    print(f"\nLoading cache from {cache_path} ...")
    cache = PatternCache.load(cache_path)
    print(f"  |cache| = {len(cache)} patterns")

    print("\nLoading + augmenting dataset...")
    # Use a fixed seed for the dataset split so all seeds train on the same data.
    train, val, test, in_dim, num_classes = load_dataset(args.dataset, seed=42)
    t0 = time.time()
    train_aug = augment_with_labels(train, depth_L=args.depth_L)
    val_aug   = augment_with_labels(val,   depth_L=args.depth_L)
    test_aug  = augment_with_labels(test,  depth_L=args.depth_L)
    train_aug = attach_pattern_ids_and_residual(train_aug, cache)
    val_aug   = attach_pattern_ids_and_residual(val_aug,   cache)
    test_aug  = attach_pattern_ids_and_residual(test_aug,  cache)
    print(f"  augmentation: {(time.time()-t0):.2f}s")

    print(f"\nCache hit rate:")
    print(f"  train = {cache_hit_rate(train_aug)*100:.1f}%")
    print(f"  val   = {cache_hit_rate(val_aug)*100:.1f}%")
    print(f"  test  = {cache_hit_rate(test_aug)*100:.1f}%")

    print("\nLossless verification (10 train + 10 test samples)...")
    std_init    = StandardGCN(in_dim, args.hidden_dim, num_classes)
    cached_init = CachedGCN(in_dim, args.hidden_dim, num_classes, cache)
    diff_train = verify_lossless_full(std_init, cached_init,
                                      train_aug[:10], device)
    diff_test  = verify_lossless_full(std_init, cached_init,
                                      test_aug[:10], device)
    print(f"  lossless (train) max abs diff = {diff_train:.3e}")
    print(f"  lossless (test)  max abs diff = {diff_test:.3e}")
    assert diff_train < 1e-4, f"lossless (train) FAILED: {diff_train}"
    assert diff_test  < 1e-4, f"lossless (test) FAILED: {diff_test}"
    print("  lossless invariant PASS")

    # Per-seed training loop.
    std_results, cached_results = [], []
    for seed in args.seeds:
        print(f"\n========== seed = {seed} ==========")
        set_seed(seed)

        train_loader_std = DataLoader(list(train_aug),
                                      batch_size=args.batch_size, shuffle=True)
        val_loader_std   = DataLoader(list(val_aug),
                                      batch_size=args.batch_size)
        test_loader_std  = DataLoader(list(test_aug),
                                      batch_size=args.batch_size)

        set_seed(seed)
        std_model = StandardGCN(in_dim, args.hidden_dim, num_classes).to(device)
        print("--- Standard GCN ---")
        std_res = run_experiment(
            std_model, train_loader_std, val_loader_std, test_loader_std,
            use_cache=False, epochs=args.epochs, lr=args.lr,
            tag="std", device=device,
        )
        std_results.append(std_res)

        set_seed(seed)
        cached_model = CachedGCN(in_dim, args.hidden_dim, num_classes,
                                 cache).to(device)
        print("--- Cached GCN ---")
        cached_res = run_experiment(
            cached_model, train_loader_std, val_loader_std, test_loader_std,
            use_cache=True, epochs=args.epochs, lr=args.lr,
            tag="cached", device=device,
        )
        cached_results.append(cached_res)

    # Summary across seeds.
    def agg(results, key):
        return float(np.mean([r[key] for r in results])), \
               float(np.std([r[key] for r in results]))

    std_val_m,  std_val_s  = agg(std_results, "best_val")
    cac_val_m,  cac_val_s  = agg(cached_results, "best_val")
    std_test_m, std_test_s = agg(std_results, "test_at_best_val")
    cac_test_m, cac_test_s = agg(cached_results, "test_at_best_val")
    std_time_m, std_time_s = agg(std_results, "avg_epoch_time_ms")
    cac_time_m, cac_time_s = agg(cached_results, "avg_epoch_time_ms")

    print("\n=========================== Summary ===========================")
    print(f"             best_val           test@best_val      avg_epoch_ms")
    print(f"Standard : {std_val_m:.3f}+/-{std_val_s:.3f}    "
          f"{std_test_m:.3f}+/-{std_test_s:.3f}    "
          f"{std_time_m:6.1f}+/-{std_time_s:5.1f}")
    print(f"Cached   : {cac_val_m:.3f}+/-{cac_val_s:.3f}    "
          f"{cac_test_m:.3f}+/-{cac_test_s:.3f}    "
          f"{cac_time_m:6.1f}+/-{cac_time_s:5.1f}")
    if cac_time_m > 0:
        print(f"\nSpeedup (mean / mean) : {std_time_m/cac_time_m:.2f}x")
    print(f"Test-acc delta        : {cac_test_m - std_test_m:+.4f}")


if __name__ == "__main__":
    main()
