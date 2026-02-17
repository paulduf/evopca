"""Tests for data loading."""

import numpy as np
import pytest

from src.data import (
    load_dataset,
    make_alternating_stripes,
    make_nested_circles,
    make_nested_spheres,
)


class TestSyntheticDatasets:
    def test_circles_shape(self):
        X, _ = make_nested_circles(n_samples=100, seed=0)
        assert X.shape == (100, 2)

    def test_spheres_shape(self):
        X, _ = make_nested_spheres(n_samples=100, seed=0)
        assert X.shape == (100, 3)

    def test_stripes_shape(self):
        X, _ = make_alternating_stripes(seed=0)
        # 9 stripes × (1000 // 9) = 999 samples
        assert X.shape[1] == 2
        assert X.shape[0] > 900

    def test_circles_deterministic(self):
        X1, _ = make_nested_circles(n_samples=50, seed=42)
        X2, _ = make_nested_circles(n_samples=50, seed=42)
        np.testing.assert_array_equal(X1, X2)

    def test_spheres_two_radii(self):
        """Inner and outer spheres should have different radial distributions."""
        X, _ = make_nested_spheres(n_samples=1000, noise=0.0, seed=0)
        radii = np.linalg.norm(X, axis=1)
        # Without noise, inner ~ 1.0, outer ~ 2.0
        inner = radii[radii < 1.5]
        outer = radii[radii >= 1.5]
        assert len(inner) > 0
        assert len(outer) > 0
        assert np.mean(inner) < np.mean(outer)


class TestLoadDataset:
    def test_circles_split(self):
        ds = load_dataset("circles", seed=42)
        total = ds.X_train.shape[0] + ds.X_val.shape[0]
        assert total == 1000
        assert ds.X_train.shape[1] == 2
        assert ds.X_val.shape[1] == 2

    def test_standardised(self):
        ds = load_dataset("circles", seed=42)
        # Training set should be approximately zero mean, unit std.
        means = ds.X_train.mean(axis=0)
        stds = ds.X_train.std(axis=0)
        np.testing.assert_allclose(means, 0, atol=0.1)
        np.testing.assert_allclose(stds, 1, atol=0.1)

    def test_synthetic_all_numerical(self):
        ds = load_dataset("spheres", seed=0)
        assert all(not c for c in ds.is_categorical)
        assert all(c == 1 for c in ds.cat_sizes)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown"):
            load_dataset("nonexistent")

    def test_75_25_split(self):
        ds = load_dataset("circles", seed=0)
        n_train = ds.X_train.shape[0]
        n_val = ds.X_val.shape[0]
        ratio = n_train / (n_train + n_val)
        assert 0.74 < ratio < 0.76
