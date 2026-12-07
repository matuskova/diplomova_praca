"""
Partition stability across K: ARI between CNE results with adjacent numbers of CNs.
Reads the cells_*.csv files written by cne.py (one per K in K_SWEEP) and plots ARI(K, K+1) for every adjacent pair.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from settings import *

METHOD = "cne"                    # which method's K sweep to evaluate


def load_runs():
    """{K: CN labels (Series indexed by cell ID)} for every K in K_SWEEP whose result file exists."""
    runs = {}
    for k in K_SWEEP:
        path = cells_csv(METHOD, k)
        if path.exists():
            runs[k] = pd.read_csv(path, index_col=0)["CN"]
        else:
            print("missing:", path.name)
    return runs


def adjacent_aris(runs):
    """One row per adjacent pair (K, K+1) with its ARI."""
    ks = list(runs)
    rows = []
    for k1, k2 in zip(ks[:-1], ks[1:]):
        a, b = runs[k1], runs[k2]
        assert a.index.equals(b.index), f"K={k1} and K={k2} don't contain the same cells in the same order"
        rows.append({"K1": k1, "K2": k2, "pair": f"{k1}–{k2}", "ARI": adjusted_rand_score(a, b)})
    return pd.DataFrame(rows)


def print_per_k(ari):
    """For each K: ARI with K-1, ARI with K+1, and the smaller of the two (high only if both are high)."""
    left = ari.set_index("K2")["ARI"]       # ARI(K-1, K), indexed by K
    right = ari.set_index("K1")["ARI"]      # ARI(K, K+1), indexed by K
    both = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    both["min"] = both.min(axis=1)
    print("\nPer K (left = ARI with K-1, right = ARI with K+1):\n", both.round(3).to_string())
    return both


def plot_per_k(ari, path):
    """Two lines over K: ARI with K-1 and ARI with K+1 (ends stay empty where a neighbour is missing)."""
    left = ari.set_index("K2")["ARI"]       # ARI(K-1, K), indexed by K
    right = ari.set_index("K1")["ARI"]      # ARI(K, K+1), indexed by K
    ks = sorted(set(left.index) | set(right.index))
    left, right = left.reindex(ks), right.reindex(ks)

    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(ks) + 2), 3.2))
    ax.plot(ks, left, color="#2a78d6", marker="o", markersize=5, linewidth=1.5, label="ARI(K, K−1)")
    ax.plot(ks, right, color="#eb6834", marker="o", markersize=5, linewidth=1.5, label="ARI(K, K+1)")
    ax.plot(ks, pd.concat([left, right], axis=1).min(axis=1, skipna=False), color="#898781",
            linestyle="--", linewidth=1, label="min of the two")

    ax.set_xticks(ks)
    ax.set_xlim(min(ks) - 0.5, max(ks) + 0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Number of CNs (K)")
    ax.set_ylabel("Adjusted Rand index")
    ax.set_title("Partition stability per K")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)
    plt.show()


def plot(ari, path):
    x = range(len(ari))
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(ari) + 2), 3.2))
    ax.fill_between(x, ari["ARI"], 0, color="#2a78d6", alpha=0.2, linewidth=0)
    ax.plot(x, ari["ARI"], color="#2a78d6", marker="o", markersize=5, linewidth=1.5)

    ax.set_xticks(list(x))
    ax.set_xticklabels(ari["pair"], rotation=45, ha="right")
    ax.set_xlim(-0.5, len(ari) - 0.5)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Adjacent K pairs")
    ax.set_ylabel("Adjusted Rand index")
    ax.set_title("Partition stability (adjacent K)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)
    plt.show()


def main():
    out_dir = OUT_DIRS[METHOD]
    name = make_tag(METHOD, "K")
    runs = load_runs()
    print("Found K =", list(runs))
    if len(runs) < 2:
        raise SystemExit("Need results for at least two values of K.")

    ari = adjacent_aris(runs)
    ari.round(4).to_csv(out_dir / f"ari_adjacent_k_{name}.csv", index=False)
    print("\n", ari[["pair", "ARI"]].round(3).to_string(index=False))

    print_per_k(ari)
    plot(ari, out_dir / f"plot_ari_adjacent_k_{name}.png")
    plot_per_k(ari, out_dir / f"plot_ari_per_k_{name}.png")


if __name__ == "__main__":
    main()