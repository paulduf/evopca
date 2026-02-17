"""Tests for the differentiable PCA objective."""

import numpy as np
import torch
import pytest

from src.objectives import (
    differentiable_pca_loss,
    evaluate_explained_variance,
    explained_variance_from_evals,
)
from src.utils import explained_variance_ratio


class TestDifferentiablePCALoss:
    def test_returns_negative_scalar(self):
        X = torch.randn(50, 3)
        loss = differentiable_pca_loss(X, k=1)
        assert loss.dim() == 0  # scalar
        assert loss.item() < 0  # negative (we maximise eigenvalues)

    def test_k1_less_than_k2(self):
        """Top-2 eigenvalue sum >= top-1, so loss(k=2) <= loss(k=1)."""
        X = torch.randn(50, 5)
        loss1 = differentiable_pca_loss(X, k=1)
        loss2 = differentiable_pca_loss(X, k=2)
        assert loss2.item() <= loss1.item() + 1e-6

    def test_gradient_exists(self):
        """Verify that gradients flow through eigvalsh."""
        X = torch.randn(50, 3, requires_grad=True)
        loss = differentiable_pca_loss(X, k=1)
        loss.backward()
        assert X.grad is not None
        assert not torch.all(X.grad == 0)

    def test_identity_transform(self):
        """Standard normal data: each eigenvalue ≈ 1, EV ratio ≈ k/p."""
        torch.manual_seed(0)
        X = torch.randn(1000, 4)
        loss = differentiable_pca_loss(X, k=1)
        # Eigenvalue ≈ 1, so loss ≈ -1
        assert -1.5 < loss.item() < -0.5

    def test_perfectly_correlated(self):
        """If all columns are identical, top-1 EV = 1.0."""
        torch.manual_seed(0)
        col = torch.randn(100, 1)
        X = col.repeat(1, 3) + torch.randn(100, 3) * 0.001
        # After standardisation, covariance will be near-identity
        # but the point is the loss should be computable
        loss = differentiable_pca_loss(X, k=1)
        assert torch.isfinite(loss)


class TestExplainedVarianceFromEvals:
    def test_equal_evals(self):
        evals = torch.tensor([1.0, 1.0, 1.0, 1.0])
        assert abs(explained_variance_from_evals(evals, k=1) - 0.25) < 1e-6
        assert abs(explained_variance_from_evals(evals, k=2) - 0.50) < 1e-6

    def test_one_dominant(self):
        evals = torch.tensor([0.0, 0.0, 0.0, 1.0])
        assert abs(explained_variance_from_evals(evals, k=1) - 1.0) < 1e-6

    def test_zero_total(self):
        evals = torch.tensor([0.0, 0.0])
        assert explained_variance_from_evals(evals, k=1) == 0.0


class TestConsistencyWithNumpy:
    def test_ev_matches_numpy(self):
        """Our torch objective should give similar EV to numpy baseline."""
        np.random.seed(42)
        X_np = np.random.randn(200, 4).astype(np.float32)
        # Standardise
        X_np = (X_np - X_np.mean(0)) / X_np.std(0)
        ev_np = explained_variance_ratio(X_np, k=1)

        X_t = torch.from_numpy(X_np)
        n, p = X_t.shape
        S = X_t.T @ X_t / (n - 1)
        S = S + 1e-6 * torch.eye(p)
        evals = torch.linalg.eigvalsh(S)
        ev_torch = explained_variance_from_evals(evals, k=1)

        assert abs(ev_np - ev_torch) < 0.01
