"""Differentiable PCA objective using torch.linalg.eigvalsh."""

from __future__ import annotations

import torch


def differentiable_pca_loss(X_tilde: torch.Tensor, k: int,
                            jitter: float = 1e-6) -> torch.Tensor:
    """Negative sum of top-k eigenvalues of the covariance of X_tilde.

    Parameters
    ----------
    X_tilde : (n, p) transformed data.
    k : number of principal components.
    jitter : small diagonal addition for numerical stability.

    Returns
    -------
    Scalar loss (negative, to be *minimised*).
    """
    n, p = X_tilde.shape

    # Re-standardise transformed data (zero mean, unit variance).
    mean = X_tilde.mean(dim=0, keepdim=True)
    std = X_tilde.std(dim=0, keepdim=True).clamp(min=1e-8)
    X_std = (X_tilde - mean) / std

    # Sample covariance matrix.
    S = X_std.T @ X_std / (n - 1)

    # Diagonal jitter for stable gradients.
    S = S + jitter * torch.eye(p, device=S.device, dtype=S.dtype)

    # Eigenvalues in ascending order — top-k are the last k.
    evals = torch.linalg.eigvalsh(S)

    return -evals[-k:].sum()


def explained_variance_from_evals(evals: torch.Tensor, k: int) -> float:
    """Proportion of variance explained by top-k eigenvalues."""
    total = evals.sum().item()
    if total < 1e-12:
        return 0.0
    return evals[-k:].sum().item() / total


@torch.no_grad()
def evaluate_explained_variance(model: torch.nn.Module,
                                X: torch.Tensor,
                                k: int,
                                jitter: float = 1e-6) -> float:
    """Compute explained variance ratio on data X after model transform."""
    model.eval()
    X_tilde = model(X)
    n, p = X_tilde.shape
    mean = X_tilde.mean(dim=0, keepdim=True)
    std = X_tilde.std(dim=0, keepdim=True).clamp(min=1e-8)
    X_std = (X_tilde - mean) / std
    S = X_std.T @ X_std / (n - 1)
    S = S + jitter * torch.eye(p, device=S.device, dtype=S.dtype)
    evals = torch.linalg.eigvalsh(S)
    return explained_variance_from_evals(evals, k)
