"""Analyse benchmark results: reproduce Table 2 format + convergence plots."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Paper's Table 2 numbers for comparison.
PAPER_TABLE2 = {
    # (dataset, k): (PCA, kPCA, kPCA_kernel, ES-Global, ES-Partial)
    ("alternate_stripes", 1): (0.513, 0.573, "rbf", 0.715, 0.693),
    ("circles", 1): (0.498, 0.785, "rbf", 0.714, 0.736),
    ("spheres", 1): (0.341, 0.576, "rbf", 0.517, 0.596),
    ("wine", 1): (0.370, 0.370, "linear", 0.364, 0.448),
    ("heart-statlog", 1): (0.230, 0.295, "poly", 0.241, 0.268),
    ("ionosphere", 1): (0.256, 0.377, "cos", 0.238, 0.325),
    ("breast-cancer", 1): (0.104, 0.127, "poly", 0.231, 0.245),
    ("credit-g", 1): (0.067, 0.070, "cos", 0.119, 0.153),
    ("wine", 2): (0.607, 0.620, "cos", 0.544, 0.620),
    ("heart-statlog", 2): (0.329, 0.361, "poly", 0.345, 0.381),
    ("ionosphere", 2): (0.381, 0.505, "cos", 0.399, 0.543),
    ("breast-cancer", 2): (0.176, 0.246, "poly", 0.375, 0.418),
    ("credit-g", 2): (0.123, 0.132, "cos", 0.210, 0.253),
}


def load_results(path: str = "results/benchmark_results.json") -> list[dict]:
    with open(path) as f:
        return json.load(f)


def make_table(results: list[dict], output_dir: str = "results") -> pd.DataFrame:
    """Build a comparison table in the style of Table 2."""
    rows = []
    for r in results:
        ds = r["dataset"]
        k = r["k"]
        paper = PAPER_TABLE2.get((ds, k))

        row = {
            "Dataset": ds,
            "k": k,
            "PCA (ours)": f"{r['pca']['median']:.3f}",
            "kPCA (ours)": f"{r['kpca']['median']:.3f} ({r['kpca']['kernel']})",
            "Diff-Global": f"{r['diff_global']['median']:.3f}",
        }
        if paper:
            row["PCA (paper)"] = f"{paper[0]:.3f}"
            row["kPCA (paper)"] = f"{paper[1]:.3f} ({paper[2]})"
            row["ES-Global"] = f"{paper[3]:.3f}"
            row["ES-Partial"] = f"{paper[4]:.3f}"

        rows.append(row)

    df = pd.DataFrame(rows)

    # Print and save.
    print("\n" + "=" * 100)
    print("COMPARISON TABLE (median explained variance on validation set)")
    print("=" * 100)
    print(df.to_string(index=False))

    csv_path = os.path.join(output_dir, "comparison_table.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nTable saved to {csv_path}")
    return df


def plot_convergence(results: list[dict], output_dir: str = "results") -> None:
    """Plot explained variance vs epoch for each dataset/k."""
    os.makedirs(output_dir, exist_ok=True)

    for r in results:
        ds = r["dataset"]
        k = r["k"]
        runs = r.get("diff_global_runs", [])
        if not runs or runs[0].get("history") is None:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        histories = np.array([run["history"] for run in runs])
        epochs = np.arange(1, histories.shape[1] + 1)

        median = np.median(histories, axis=0)
        p20 = np.percentile(histories, 20, axis=0)
        p80 = np.percentile(histories, 80, axis=0)

        ax.plot(epochs, median, color="tab:blue", label="Diff-Global (median)")
        ax.fill_between(epochs, p20, p80, alpha=0.25, color="tab:blue",
                        label="20th–80th percentile")

        # Reference lines from paper.
        paper = PAPER_TABLE2.get((ds, k))
        if paper:
            ax.axhline(paper[0], ls="--", color="gray", label=f"PCA (paper): {paper[0]:.3f}")
            ax.axhline(paper[1], ls=":", color="orange", label=f"kPCA (paper): {paper[1]:.3f}")
            ax.axhline(paper[4], ls="-.", color="red", label=f"ES-Partial (paper): {paper[4]:.3f}")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Explained Variance (val)")
        ax.set_title(f"{ds}  k={k}")
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()

        fname = os.path.join(output_dir, f"convergence_{ds}_k{k}.png")
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"Saved {fname}")


def plot_eval_comparison(results: list[dict], output_dir: str = "results") -> None:
    """Bar chart comparing function evaluations: ES vs Diff-Global."""
    # ES uses P=200 perturbations × T generations.
    # From Figure 1 convergence plots, T varies but is typically 200-1000.
    # Paper says T=100 generations with P=200 → 20,000 evals for global,
    # and p × that for partial.  Use a conservative T=200 estimate.
    es_evals_global = 200 * 200  # P × T

    datasets = [r["dataset"] for r in results if r["k"] == 1]
    diff_evals = [r["diff_global_n_evals"] for r in results if r["k"] == 1]

    if not datasets:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(datasets))
    width = 0.35

    ax.bar(x - width / 2, [es_evals_global] * len(datasets), width,
           label="ES-Global (~P×T)", color="tab:orange")
    ax.bar(x + width / 2, diff_evals, width,
           label="Diff-Global (2×epochs)", color="tab:blue")

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.set_ylabel("Function Evaluations")
    ax.set_title("Function Evaluations: ES vs Diff-Global")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()

    fname = os.path.join(output_dir, "eval_comparison.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"Saved {fname}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/benchmark_results.json")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    results = load_results(args.results)
    make_table(results, args.output_dir)
    plot_convergence(results, args.output_dir)
    plot_eval_comparison(results, args.output_dir)
