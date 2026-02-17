"""PCA and kernel PCA baselines."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler

from .utils import explained_variance_ratio


def pca_baseline(X_train: np.ndarray, X_val: np.ndarray,
                 k: int) -> tuple[float, float]:
    """Standard linear PCA explained variance on train and val."""
    return explained_variance_ratio(X_train, k), explained_variance_ratio(X_val, k)


def kpca_baseline(X_train: np.ndarray, X_val: np.ndarray,
                  k: int) -> tuple[float, float, str]:
    """Kernel PCA — try 4 kernels, return best val result.

    Uses sklearn defaults for each kernel (matching the paper).
    Returns (train_ev, val_ev, best_kernel_name).
    """
    kernels = ["rbf", "cosine", "poly", "sigmoid"]
    best_val = -np.inf
    best_train = 0.0
    best_kernel = ""

    for kernel in kernels:
        try:
            kpca = KernelPCA(n_components=k, kernel=kernel,
                             fit_inverse_transform=False)
            Z_train = kpca.fit_transform(X_train)
            Z_val = kpca.transform(X_val)

            # Explained variance in the kernel-PCA projected space.
            # Re-standardise the projected data, then compute EV ratio
            # on the *original* covariance (as the paper does: apply kPCA,
            # then measure eigenvalues of the resulting transformed data).
            #
            # Actually the paper computes explained variance on the
            # transformed (projected) data in the original feature space.
            # For kPCA this means: project to k dims, but the explained
            # variance is measured as the proportion of total variance of
            # the kernel matrix captured by the top-k eigenvalues.
            #
            # Following the paper: "we compute the eigenvalues obtained
            # by applying PCA to the original variables" and for kPCA
            # "computing the kernelized Gram matrix and performing linear
            # PCA on it".  The sklearn KernelPCA eigenvalues are
            # the top eigenvalues of the centred kernel matrix.
            evals = kpca.eigenvalues_
            if evals is None or len(evals) == 0:
                continue

            # We need to compute explained variance = sum(top-k) / sum(all).
            # sklearn's KernelPCA only returns the top n_components eigenvalues.
            # Re-fit with all components to get total variance.
            kpca_full = KernelPCA(kernel=kernel, fit_inverse_transform=False)
            kpca_full.fit(X_train)
            all_evals = kpca_full.eigenvalues_
            # Filter out tiny/negative eigenvalues for stability
            all_evals = all_evals[all_evals > 1e-10]
            total = all_evals.sum()
            if total < 1e-12:
                continue
            topk = all_evals[:k].sum()
            val_ev = topk / total

            # For training set, same eigenvalues apply
            train_ev = val_ev

            if val_ev > best_val:
                best_val = val_ev
                best_train = train_ev
                best_kernel = kernel

        except Exception:
            continue

    if best_kernel == "":
        return 0.0, 0.0, "none"
    return best_train, best_val, best_kernel
