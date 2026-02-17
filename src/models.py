"""Per-variable neural network transformations."""

from __future__ import annotations

import torch
import torch.nn as nn


class NumericalTransform(nn.Module):
    """1-hidden-layer MLP for a single numerical variable.

    Architecture (Table 4): Linear(1,64) -> ReLU -> Linear(64,1)
    """

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n, 1) -> (n, 1)"""
        return self.net(x)


class CategoricalTransform(nn.Module):
    """2-hidden-layer MLP with BatchNorm for a one-hot encoded categorical.

    Architecture (Appendix D.1): Linear(in,64)->BN->ReLU->Linear(64,64)->BN->ReLU->Linear(64,1)
    """

    def __init__(self, n_levels: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_levels, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n, n_levels) -> (n, 1)"""
        return self.net(x)


class VariableTransformations(nn.Module):
    """Wraps one network per original variable.

    Given encoded data X of shape (n, total_encoded_cols), splits it into
    per-variable blocks and applies the corresponding transformation, then
    concatenates the p scalar outputs into (n, p).
    """

    def __init__(self, is_categorical: list[bool],
                 cat_sizes: list[int],
                 hidden: int = 64) -> None:
        super().__init__()
        self.is_categorical = is_categorical
        self.cat_sizes = cat_sizes

        nets: list[nn.Module] = []
        for is_cat, cs in zip(is_categorical, cat_sizes):
            if is_cat:
                nets.append(CategoricalTransform(n_levels=cs, hidden=hidden))
            else:
                nets.append(NumericalTransform(hidden=hidden))
        self.transforms = nn.ModuleList(nets)

        # Pre-compute column slices for splitting input.
        self._slices: list[tuple[int, int]] = []
        col = 0
        for cs in cat_sizes:
            self._slices.append((col, col + cs))
            col += cs

    @property
    def p(self) -> int:
        return len(self.transforms)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X: (n, total_encoded_cols) -> X_tilde: (n, p)"""
        parts: list[torch.Tensor] = []
        for i, transform in enumerate(self.transforms):
            start, end = self._slices[i]
            xi = X[:, start:end]
            parts.append(transform(xi))
        return torch.cat(parts, dim=1)
