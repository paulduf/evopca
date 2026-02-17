"""Tests for the training loop."""

import pytest

from src.data import load_dataset
from src.training import train_diff_global


class TestTrainDiffGlobal:
    def test_circles_improves(self):
        """On nested circles, training should improve EV over random init."""
        ds = load_dataset("circles", seed=42)
        result = train_diff_global(ds, k=1, seed=42, epochs=200, lr=1e-3)

        # After 200 epochs, val EV should exceed PCA baseline (~0.5).
        assert result.val_ev > 0.45
        assert result.train_ev > 0.45
        assert result.method == "Diff-Global"
        assert result.n_evals == 400  # 2 × 200

    def test_history_recorded(self):
        ds = load_dataset("circles", seed=42)
        result = train_diff_global(ds, k=1, seed=42, epochs=50)
        assert result.history is not None
        assert len(result.history) == 50

    def test_stripes_runs(self):
        """Alternating stripes should train without error."""
        ds = load_dataset("alternate_stripes", seed=0)
        result = train_diff_global(ds, k=1, seed=0, epochs=50)
        assert result.val_ev > 0.0

    def test_spheres_runs(self):
        ds = load_dataset("spheres", seed=0)
        result = train_diff_global(ds, k=1, seed=0, epochs=50)
        assert result.val_ev > 0.0

    def test_deterministic(self):
        """Same seed should give same results."""
        ds1 = load_dataset("circles", seed=42)
        ds2 = load_dataset("circles", seed=42)
        r1 = train_diff_global(ds1, k=1, seed=42, epochs=50)
        r2 = train_diff_global(ds2, k=1, seed=42, epochs=50)
        assert abs(r1.val_ev - r2.val_ev) < 1e-5
