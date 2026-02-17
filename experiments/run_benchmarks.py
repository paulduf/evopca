"""Full benchmark: all datasets × 15 runs × {k=1, k=2}."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# Allow running as script from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import kpca_baseline, pca_baseline
from src.data import ALL_DATASETS, load_dataset
from src.training import train_diff_global
from src.utils import SEEDS, RunResult


def run_all(
    datasets: list[str] | None = None,
    ks: list[int] | None = None,
    seeds: list[int] | None = None,
    epochs: int = 2000,
    lr: float = 1e-3,
    verbose: bool = False,
    output_dir: str = "results",
) -> list[dict]:
    datasets = datasets or ALL_DATASETS
    ks = ks or [1, 2]
    seeds = seeds or SEEDS

    os.makedirs(output_dir, exist_ok=True)
    all_results: list[dict] = []

    for ds_name in datasets:
        # Determine which k values apply. Synthetic 2-D/3-D datasets:
        # alternate_stripes and circles have p=2 so k=2 is N/A,
        # spheres has p=3 so only k=1.
        max_k = {"alternate_stripes": 1, "circles": 1, "spheres": 1}.get(ds_name, 2)
        applicable_ks = [k for k in ks if k <= max_k]

        for k in applicable_ks:
            print(f"\n{'='*60}")
            print(f"Dataset: {ds_name}  k={k}")
            print(f"{'='*60}")

            pca_vals: list[float] = []
            kpca_vals: list[float] = []
            kpca_kernel_name = ""
            diff_results: list[RunResult] = []

            for i, seed in enumerate(seeds):
                print(f"  Run {i+1}/{len(seeds)} (seed={seed})")
                ds = load_dataset(ds_name, seed=seed)

                # --- PCA baseline ---
                _, pca_val = pca_baseline(ds.X_train, ds.X_val, k=k)
                pca_vals.append(pca_val)

                # --- kPCA baseline ---
                _, kpca_val, kname = kpca_baseline(ds.X_train, ds.X_val, k=k)
                kpca_vals.append(kpca_val)
                kpca_kernel_name = kname

                # --- Diff-Global ---
                result = train_diff_global(
                    ds, k=k, seed=seed, epochs=epochs, lr=lr, verbose=verbose,
                )
                diff_results.append(result)

            # Aggregate: median, 20th, 80th percentiles.
            def stats(vals: list[float]) -> dict:
                a = np.array(vals)
                return {
                    "median": float(np.median(a)),
                    "p20": float(np.percentile(a, 20)),
                    "p80": float(np.percentile(a, 80)),
                }

            pca_stats = stats(pca_vals)
            kpca_stats = stats(kpca_vals)
            diff_vals = [r.val_ev for r in diff_results]
            diff_stats = stats(diff_vals)

            row = {
                "dataset": ds_name,
                "k": k,
                "pca": pca_stats,
                "kpca": {**kpca_stats, "kernel": kpca_kernel_name},
                "diff_global": diff_stats,
                "diff_global_n_evals": diff_results[0].n_evals,
                "diff_global_runs": [
                    {"seed": r.seed, "train_ev": r.train_ev, "val_ev": r.val_ev,
                     "history": r.history}
                    for r in diff_results
                ],
            }
            all_results.append(row)

            print(f"  PCA        val median: {pca_stats['median']:.3f}")
            print(f"  kPCA ({kpca_kernel_name:>6s}) val median: {kpca_stats['median']:.3f}")
            print(f"  Diff-Global val median: {diff_stats['median']:.3f}")

    # Save results.
    out_path = os.path.join(output_dir, "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Subset of datasets to run")
    parser.add_argument("--ks", nargs="*", type=int, default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    run_all(
        datasets=args.datasets,
        ks=args.ks,
        seeds=args.seeds,
        epochs=args.epochs,
        lr=args.lr,
        verbose=args.verbose,
        output_dir=args.output_dir,
    )
