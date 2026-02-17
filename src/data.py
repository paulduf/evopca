"""Dataset loading for synthetic and OpenML benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Dataset:
    """Unified dataset container."""

    name: str
    X_train: np.ndarray  # (n_train, p) — standardised numerical features
    X_val: np.ndarray  # (n_val, p)
    # Per-variable metadata: True = categorical, False = numerical.
    is_categorical: list[bool] = field(default_factory=list)
    # For categorical variables: number of one-hot columns in the *original*
    # (pre-encoding) representation that map to this single transformed output.
    cat_sizes: list[int] = field(default_factory=list)
    # Raw (unstandardised) splits – useful for categorical one-hot blocks.
    X_train_raw: np.ndarray | None = None
    X_val_raw: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Synthetic datasets
# ---------------------------------------------------------------------------

def make_nested_circles(n_samples: int = 1000, noise: float = 0.1,
                        factor: float = 0.1, seed: int = 0) -> tuple[np.ndarray, None]:
    X, _ = make_circles(n_samples=n_samples, factor=factor, noise=noise,
                        random_state=seed)
    return X, None


def make_nested_spheres(n_samples: int = 1000, noise: float = 0.1,
                        seed: int = 0) -> tuple[np.ndarray, None]:
    """Two concentric spheres in 3-D using Fibonacci sampling."""
    rng = np.random.RandomState(seed)
    n_inner = n_samples // 2
    n_outer = n_samples - n_inner

    def _fibonacci_sphere(n: int, radius: float) -> np.ndarray:
        golden_ratio = (1 + np.sqrt(5)) / 2
        i = np.arange(n, dtype=np.float64)
        theta = 2 * np.pi * i / golden_ratio
        phi = np.arccos(1 - 2 * (i + 0.5) / n)
        x = radius * np.sin(phi) * np.cos(theta)
        y = radius * np.sin(phi) * np.sin(theta)
        z = radius * np.cos(phi)
        return np.column_stack([x, y, z])

    inner = _fibonacci_sphere(n_inner, radius=1.0)
    outer = _fibonacci_sphere(n_outer, radius=2.0)
    X = np.vstack([inner, outer])
    X += rng.normal(0, noise, size=X.shape)
    return X, None


def make_alternating_stripes(noise: float = 0.1,
                             seed: int = 0) -> tuple[np.ndarray, None]:
    """X1 = n*pi + eps, X2 = eps, n in {-4,...,4}."""
    rng = np.random.RandomState(seed)
    ns = np.arange(-4, 5)  # {-4, -3, ..., 3, 4}
    # ~111 samples per stripe ≈ 1000 total
    samples_per = 1000 // len(ns)
    rows = []
    for n in ns:
        eps = rng.normal(0, noise, size=(samples_per, 2))
        x1 = n * np.pi + eps[:, 0]
        x2 = eps[:, 1]
        rows.append(np.column_stack([x1, x2]))
    X = np.vstack(rows)
    return X, None


# ---------------------------------------------------------------------------
# OpenML datasets
# ---------------------------------------------------------------------------

_OPENML_DATASETS = {
    "credit-g": 31,
    "ionosphere": 59,
    "breast-cancer": 13,
    "heart-statlog": 53,
    "wine": 187,
}


def _load_openml(dataset_id: int) -> tuple[np.ndarray, list[bool], list[int]]:
    """Load an OpenML dataset and return (X_encoded, is_categorical, cat_sizes).

    Categorical columns are one-hot encoded.  Numerical columns are kept as-is.
    The returned *is_categorical* and *cat_sizes* lists have length equal to the
    number of *original* variables (before one-hot expansion).
    """
    import openml

    ds = openml.datasets.get_dataset(dataset_id, download_data=True,
                                     download_qualities=False,
                                     download_features_meta_data=False)
    X_df, _, cat_indicator, _ = ds.get_data(target=ds.default_target_attribute)

    is_categorical: list[bool] = []
    cat_sizes: list[int] = []
    blocks: list[np.ndarray] = []

    for col, is_cat in zip(X_df.columns, cat_indicator):
        series = X_df[col]
        if is_cat:
            # One-hot encode
            codes = series.astype("category").cat.codes.values.astype(np.float32)
            n_levels = int(codes.max()) + 1
            ohe = np.zeros((len(codes), n_levels), dtype=np.float32)
            ohe[np.arange(len(codes)), codes.astype(int)] = 1.0
            blocks.append(ohe)
            is_categorical.append(True)
            cat_sizes.append(n_levels)
        else:
            vals = series.values.astype(np.float32).reshape(-1, 1)
            # Fill NaN with column mean
            col_mean = np.nanmean(vals)
            vals = np.where(np.isnan(vals), col_mean, vals)
            blocks.append(vals)
            is_categorical.append(False)
            cat_sizes.append(1)

    X = np.hstack(blocks)
    return X, is_categorical, cat_sizes


def load_dataset(name: str, seed: int = 42,
                 train_frac: float = 0.75) -> Dataset:
    """Load and split a dataset by name.

    For synthetic datasets all variables are numerical and the data is
    standardised column-wise using training statistics.

    For OpenML datasets, numerical columns are standardised and categorical
    one-hot blocks are kept as 0/1.
    """
    is_categorical: list[bool] = []
    cat_sizes: list[int] = []

    if name == "circles":
        X, _ = make_nested_circles(seed=seed)
    elif name == "spheres":
        X, _ = make_nested_spheres(seed=seed)
    elif name == "alternate_stripes":
        X, _ = make_alternating_stripes(seed=seed)
    elif name in _OPENML_DATASETS:
        X, is_categorical, cat_sizes = _load_openml(_OPENML_DATASETS[name])
    else:
        raise ValueError(f"Unknown dataset: {name}")

    # Train / validation split
    X_train_raw, X_val_raw = train_test_split(
        X, train_size=train_frac, random_state=seed, shuffle=True,
    )

    # Synthetic: all numerical
    if not is_categorical:
        is_categorical = [False] * X.shape[1]
        cat_sizes = [1] * X.shape[1]

    # Standardise numerical columns using training statistics.
    # For categorical one-hot blocks, leave as-is.
    scaler = StandardScaler()
    X_train = X_train_raw.copy()
    X_val = X_val_raw.copy()

    # Build mask of which *encoded* columns are numerical
    num_mask = []
    col = 0
    for is_cat, cs in zip(is_categorical, cat_sizes):
        if is_cat:
            num_mask.extend([False] * cs)
        else:
            num_mask.append(True)
        col += cs
    num_mask = np.array(num_mask)

    if num_mask.any():
        X_train[:, num_mask] = scaler.fit_transform(X_train_raw[:, num_mask])
        X_val[:, num_mask] = scaler.transform(X_val_raw[:, num_mask])

    return Dataset(
        name=name,
        X_train=X_train.astype(np.float32),
        X_val=X_val.astype(np.float32),
        is_categorical=is_categorical,
        cat_sizes=cat_sizes,
        X_train_raw=X_train_raw.astype(np.float32),
        X_val_raw=X_val_raw.astype(np.float32),
    )


ALL_DATASETS = [
    "alternate_stripes",
    "circles",
    "spheres",
    "wine",
    "heart-statlog",
    "ionosphere",
    "breast-cancer",
    "credit-g",
]
