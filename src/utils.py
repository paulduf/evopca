"""Utilities: seeding, tensor conversion, explained variance metric."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def to_tensor(x: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    if device is None:
        device = get_device()
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def explained_variance_ratio(X: np.ndarray, k: int) -> float:
    """Fraction of total variance explained by the top-k principal components.

    Parameters
    ----------
    X : (n, p) array, assumed already centred/standardised.
    k : number of components.

    Returns
    -------
    sum of top-k eigenvalues / sum of all eigenvalues.
    """
    n = X.shape[0]
    cov = X.T @ X / (n - 1)
    evals = np.linalg.eigvalsh(cov)  # ascending
    total = evals.sum()
    if total < 1e-12:
        return 0.0
    return float(evals[-k:].sum() / total)


@dataclass
class RunResult:
    """Stores results from a single training run."""
    dataset: str
    k: int
    seed: int
    method: str
    train_ev: float
    val_ev: float
    history: list[float] | None = None  # per-epoch val EV for convergence plots
    n_evals: int = 0  # function evaluation count


# 15 seeds used across all experiments (fixed for reproducibility).
SEEDS = list(range(42, 57))
