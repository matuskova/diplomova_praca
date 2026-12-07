"""
ARI between CN methods (all at the same K): how similarly do they label the same cells?
Reads one cells_*.csv per method and draws a symmetric ARI matrix.
"""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from settings import *

METHODS = {
    "cc": "k-means\n(standard)",
    "kmeans_weighted": "k-means\n(dist.-weighted)",
    "cne": "CNE",
    "spatial_lda": "Spatial-LDA",
}


def load_labels():
    """One column of CN labels per method, rows = cells present in every result (matched by cell ID)."""
    columns = {}
    for method, name in METHODS.items():
        labels = pd.read_csv(cells_csv(method, N_CNS), index_col=0)["CN"]
        labels.index = labels.index.astype(str)
        print(f"{name.replace(chr(10), ' ')}: {len(labels):,} cells")
        columns[name] = labels
    table = pd.concat(columns, axis=1, join="inner")
    print(f"cells in all results: {len(table):,}")
    return table


def ari_matrix(table):
    names = list(table.columns)
    mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a, b in combinations(names, 2):
        mat.loc[a, b] = mat.loc[b, a] = adjusted_rand_score(table[a], table[b])
    return mat


def plot_matrix(mat, path):
    n = len(mat)
    fig, ax = plt.subplots(figsize=(1.4 * n + 1.5, 1.2 * n + 1))
    im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            v = mat.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.6 else "#0b0b0b")
    ax.set_xticks(range(n))
    ax.set_xticklabels(mat.columns, fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(mat.index, fontsize=9)
    ax.set_title("Adjusted Rand index between CN methods")
    fig.colorbar(im, ax=ax, label="ARI", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)
    plt.show()


def main():
    out_dir = COMPARISON_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    table = load_labels()
    mat = ari_matrix(table)

    flat_names = [c.replace("\n", " ") for c in mat.columns]
    mat.set_axis(flat_names, axis=0).set_axis(flat_names, axis=1).round(4).to_csv(out_dir / f"ari_matrix_n_cns={N_CNS}.csv")
    print("\n", mat.set_axis(flat_names, axis=0).set_axis(flat_names, axis=1).round(3).to_string())
    plot_matrix(mat, out_dir / f"plot_ari_matrix_n_cns={N_CNS}.png")


if __name__ == "__main__":
    main()
