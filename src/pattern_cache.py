"""Pattern cache: store patterns, precompute C_p = A_hat_p @ X_freq,
and serve lookups + per-pattern A_hat row-0 coefficients for residuals.

The cache also remembers its ``mode`` ('exact' or 'subfeature') so the
labels at attach time get computed the same way they were at build time.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .canonical import Tree
from .pattern_mining import Pattern


def build_A_hat_for_tree(tree: Tree) -> torch.Tensor:
    """Normalized adjacency for a rooted tree using ORIGINAL-graph degrees.

    Self-loops are added to the tree's adjacency; degrees come from
    ``tree.degrees`` (the +1 for the added self-loop happens here). This
    makes A_hat_p row 0 numerically match the GCN's aggregation at any
    graph node v that hits the pattern.
    """
    n = tree.num_nodes
    A = torch.zeros(n, n)
    for parent, kids in enumerate(tree.children):
        for c in kids:
            A[parent, c] = 1.0
            A[c, parent] = 1.0
    A = A + torch.eye(n)

    deg = torch.tensor([d + 1 for d in tree.degrees], dtype=torch.float)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    D = torch.diag(deg_inv_sqrt)
    return D @ A @ D


@dataclass
class PatternEntry:
    canonical_label: str
    tree: Tree
    mask: torch.Tensor
    X_freq: torch.Tensor
    C_p: torch.Tensor
    A_hat_p_row0: torch.Tensor
    freq: int
    class_label: int
    pattern_id: int = -1

    @property
    def num_features(self) -> int:
        return self.X_freq.size(-1)


class PatternCache:

    def __init__(self, mode: str = "subfeature"):
        self.mode = mode
        self.entries_by_label: Dict[str, List[int]] = defaultdict(list)
        self.entries: List[PatternEntry] = []
        self._C_p_root_packed: Optional[torch.Tensor] = None

    def add(self, pattern: Pattern) -> int:
        A_hat = build_A_hat_for_tree(pattern.tree)
        with torch.no_grad():
            C_p = A_hat @ pattern.X_freq
        C_p.requires_grad_(False)
        row0 = A_hat[0].detach().clone()
        row0.requires_grad_(False)

        pid = len(self.entries)
        entry = PatternEntry(
            canonical_label=pattern.label,
            tree=pattern.tree,
            mask=pattern.mask,
            X_freq=pattern.X_freq,
            C_p=C_p,
            A_hat_p_row0=row0,
            freq=pattern.freq,
            class_label=pattern.class_label,
            pattern_id=pid,
        )
        self.entries.append(entry)
        bucket = self.entries_by_label[pattern.label]
        bucket.append(pid)
        bucket.sort(key=lambda i: -int(self.entries[i].mask.sum().item()))
        self._C_p_root_packed = None
        return pid

    def lookup_id(self, label: str) -> Optional[int]:
        ids = self.entries_by_label.get(label, [])
        return ids[0] if ids else None

    def C_p_root_packed(self) -> torch.Tensor:
        if self._C_p_root_packed is None:
            if not self.entries:
                self._C_p_root_packed = torch.zeros(0, 0)
            else:
                self._C_p_root_packed = torch.stack(
                    [e.C_p[0] for e in self.entries], dim=0
                )
        return self._C_p_root_packed

    def __len__(self) -> int:
        return len(self.entries)

    # --- persistence ---------------------------------------------------

    def save(self, path: str) -> None:
        payload = {
            "mode": self.mode,
            "entries": [
                {
                    "label": e.canonical_label,
                    "features": e.tree.features,
                    "degrees": e.tree.degrees,
                    "children": e.tree.children,
                    "mask": e.mask,
                    "X_freq": e.X_freq,
                    "C_p": e.C_p,
                    "A_hat_p_row0": e.A_hat_p_row0,
                    "freq": e.freq,
                    "class_label": e.class_label,
                }
                for e in self.entries
            ],
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str) -> "PatternCache":
        payload = torch.load(path, weights_only=False)
        c = cls(mode=payload.get("mode", "subfeature"))
        for d in payload["entries"]:
            tree = Tree(features=d["features"],
                        degrees=d["degrees"],
                        children=d["children"])
            pid = len(c.entries)
            entry = PatternEntry(
                canonical_label=d["label"],
                tree=tree,
                mask=d["mask"],
                X_freq=d["X_freq"],
                C_p=d["C_p"],
                A_hat_p_row0=d["A_hat_p_row0"],
                freq=d["freq"],
                class_label=d["class_label"],
                pattern_id=pid,
            )
            c.entries.append(entry)
            c.entries_by_label[d["label"]].append(pid)
        return c
