"""Training loop and evaluation for differentiable non-linear PCA."""

from __future__ import annotations

import torch

from .data import Dataset
from .models import VariableTransformations
from .objectives import differentiable_pca_loss, evaluate_explained_variance
from .utils import RunResult, get_device, set_seed, to_tensor


def train_diff_global(
    dataset: Dataset,
    k: int,
    seed: int = 42,
    lr: float = 1e-3,
    epochs: int = 2000,
    jitter: float = 1e-6,
    verbose: bool = False,
) -> RunResult:
    """Train Diff-Global: maximise top-k eigenvalue sum via Adam + eigvalsh.

    Returns a RunResult with train/val explained variance and history.
    """
    set_seed(seed)
    device = get_device()

    model = VariableTransformations(
        is_categorical=dataset.is_categorical,
        cat_sizes=dataset.cat_sizes,
    ).to(device)

    X_train = to_tensor(dataset.X_train, device)
    X_val = to_tensor(dataset.X_val, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[float] = []
    best_val_ev = -1.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        X_tilde = model(X_train)
        loss = differentiable_pca_loss(X_tilde, k=k, jitter=jitter)
        loss.backward()
        optimizer.step()

        # Evaluate on validation set.
        val_ev = evaluate_explained_variance(model, X_val, k=k, jitter=jitter)
        history.append(val_ev)

        if val_ev > best_val_ev:
            best_val_ev = val_ev
            best_state = {n: p.clone() for n, p in model.state_dict().items()}

        if verbose and (epoch % 200 == 0 or epoch == epochs - 1):
            train_ev = evaluate_explained_variance(model, X_train, k=k, jitter=jitter)
            print(f"  epoch {epoch:4d}  train_ev={train_ev:.4f}  val_ev={val_ev:.4f}")

    # Restore best model.
    if best_state is not None:
        model.load_state_dict(best_state)

    train_ev = evaluate_explained_variance(model, X_train, k=k, jitter=jitter)
    val_ev = evaluate_explained_variance(model, X_val, k=k, jitter=jitter)

    # Function evaluations: 1 forward + 1 backward per epoch ≈ 2 per epoch.
    n_evals = 2 * epochs

    return RunResult(
        dataset=dataset.name,
        k=k,
        seed=seed,
        method="Diff-Global",
        train_ev=train_ev,
        val_ev=val_ev,
        history=history,
        n_evals=n_evals,
    )
