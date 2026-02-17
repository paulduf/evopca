"""Tests for neural network models."""

import torch
import pytest

from src.models import (
    CategoricalTransform,
    NumericalTransform,
    VariableTransformations,
)


class TestNumericalTransform:
    def test_output_shape(self):
        net = NumericalTransform(hidden=64)
        x = torch.randn(32, 1)
        out = net(x)
        assert out.shape == (32, 1)

    def test_gradient_flows(self):
        net = NumericalTransform(hidden=64)
        x = torch.randn(16, 1, requires_grad=True)
        out = net(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape


class TestCategoricalTransform:
    def test_output_shape(self):
        net = CategoricalTransform(n_levels=5, hidden=64)
        x = torch.zeros(32, 5)
        x[torch.arange(32), torch.randint(0, 5, (32,))] = 1.0
        out = net(x)
        assert out.shape == (32, 1)

    def test_binary_categorical(self):
        net = CategoricalTransform(n_levels=2, hidden=64)
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        out = net(x)
        assert out.shape == (3, 1)


class TestVariableTransformations:
    def test_all_numerical(self):
        model = VariableTransformations(
            is_categorical=[False, False, False],
            cat_sizes=[1, 1, 1],
        )
        X = torch.randn(20, 3)
        out = model(X)
        assert out.shape == (20, 3)
        assert model.p == 3

    def test_mixed(self):
        # 1 numerical + 1 categorical (4 levels) + 1 numerical = 6 input cols -> 3 output cols
        model = VariableTransformations(
            is_categorical=[False, True, False],
            cat_sizes=[1, 4, 1],
        )
        X = torch.randn(20, 6)
        out = model(X)
        assert out.shape == (20, 3)
        assert model.p == 3

    def test_gradient_flows_through_all(self):
        model = VariableTransformations(
            is_categorical=[False, True],
            cat_sizes=[1, 3],
        )
        X = torch.randn(16, 4, requires_grad=True)
        out = model(X)
        loss = out.sum()
        loss.backward()
        assert X.grad is not None

    def test_all_categorical(self):
        model = VariableTransformations(
            is_categorical=[True, True],
            cat_sizes=[3, 5],
        )
        X = torch.randn(10, 8)
        out = model(X)
        assert out.shape == (10, 2)
