"""Training loop, evaluation, lossless verification, multi-seed compare."""

import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from .models import CachedGCN, StandardGCN, sync_layer1_weights


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def verify_lossless_full(std: StandardGCN,
                         cached: CachedGCN,
                         samples,
                         device) -> float:
    """Sync layer-1 weights between the two models, then for every sample
    compute layer-1 pre-activation both ways and report the max abs diff.
    Should be ~1e-6 (float32 rounding)."""
    std    = std.to(device).eval()
    cached = cached.to(device).eval()
    sync_layer1_weights(std, cached)

    max_diff = 0.0
    for data in samples:
        data = data.to(device)
        z_std = std.conv1(data.x, data.edge_index)

        C_p_root = cached.cache.C_p_root_packed().to(device)
        hit_mask = data.pattern_ids >= 0
        source = data.agg.clone()
        if hit_mask.any():
            pids = data.pattern_ids[hit_mask]
            if cached.cache.mode == "exact":
                source[hit_mask] = C_p_root[pids]
            else:
                source[hit_mask] = C_p_root[pids] + data.residual_X[hit_mask]
        z_cached = cached.W1(source)

        diff = (z_std - z_cached).abs().max().item()
        if diff > max_diff:
            max_diff = diff
    return max_diff


@torch.no_grad()
def evaluate(model, loader, use_cache: bool, device) -> float:
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        batch = batch.to(device)
        if use_cache:
            logits = model(batch.x, batch.edge_index, batch.batch,
                           batch.agg, batch.pattern_ids, batch.residual_X)
        else:
            logits = model(batch.x, batch.edge_index, batch.batch)
        pred = logits.argmax(dim=-1)
        correct += (pred == batch.y).sum().item()
        total   += batch.y.size(0)
    return correct / max(total, 1)


def train_one_epoch(model, loader, optimizer, criterion,
                    use_cache: bool, device) -> float:
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        if use_cache:
            logits = model(batch.x, batch.edge_index, batch.batch,
                           batch.agg, batch.pattern_ids, batch.residual_X)
        else:
            logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.y.size(0)
        total_n    += batch.y.size(0)
    return total_loss / max(total_n, 1)


def run_experiment(model, train_loader, val_loader, test_loader,
                   use_cache: bool, epochs: int, lr: float,
                   tag: str, device) -> Dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    epoch_times: List[float] = []
    best_val, best_test_at_best_val = 0.0, 0.0

    for epoch in range(1, epochs + 1):
        sync_cuda()
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, criterion,
                               use_cache, device)
        sync_cuda()
        epoch_times.append(time.time() - t0)

        val_acc  = evaluate(model, val_loader,  use_cache, device)
        test_acc = evaluate(model, test_loader, use_cache, device)
        if val_acc > best_val:
            best_val = val_acc
            best_test_at_best_val = test_acc

        if epoch == 1 or epoch % 10 == 0:
            print(f"  [{tag}] epoch {epoch:3d}  loss={loss:.4f}  "
                  f"val={val_acc:.3f}  test={test_acc:.3f}  "
                  f"time={epoch_times[-1]*1000:.1f}ms")

    return {
        "best_val": best_val,
        "test_at_best_val": best_test_at_best_val,
        "avg_epoch_time_ms": float(np.mean(epoch_times) * 1000),
        "total_train_time_s": float(sum(epoch_times)),
    }


def cache_hit_rate(dataset) -> float:
    hits, total = 0, 0
    for data in dataset:
        ids = data.pattern_ids
        hits  += (ids >= 0).sum().item()
        total += ids.numel()
    return hits / max(total, 1)
