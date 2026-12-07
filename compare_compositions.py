"""
Cell-type composition of the CNs of every method, side by side, with matched CNs on the same row.

Each method's CNs are paired with the reference method's CNs (CNE by default) so that the total number of
shared cells is as large as possible (assignment problem, scipy.optimize.linear_sum_assignment).
Saves one figure with fractions, one with enrichment, and the tables behind them.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from settings import *

METHODS = {
    "cc": "k-means (standard)",
    "kmeans_weighted": "k-means (dist.-weighted)",
    "cne": "CNE",
    "spatial_lda": "Spatial-LDA",
}
REFERENCE = "cne"                # the other methods' CNs are matched to this method's CNs
SORT_REFERENCE_BY = None         # e.g. "Tumor" -> reference rows sorted by that cell type's fraction; None -> CN 0, 1, ...
ENRICHMENT_LIMIT = 3             # colour scale of the enrichment plot: -3 .. +3 (log2); stronger values get the end colour
SHOW_PLOTS = True


# --- data ----------------------------------------------------------------------------
def load_labels():
    """Table with one CN column per method plus the cell type, rows = cells present in every result."""
    columns, ct = {}, None
    for method, name in METHODS.items():
        cells = pd.read_csv(cells_csv(method, N_CNS), index_col=0, dtype={"CT": str})
        cells.index = cells.index.astype(str)
        print(f"{name}: {len(cells):,} cells")
        columns[method] = cells["CN"]
        if ct is None:
            ct = cells["CT"]
    table = pd.concat(columns, axis=1, join="inner")
    table["CT"] = ct.reindex(table.index)
    print(f"cells in all results: {len(table):,}")
    return table


def composition(table, method):
    """CN x cell type, fraction of each cell type within each CN (rows sum to 1)."""
    return pd.crosstab(table[method], table["CT"], normalize="index")


def enrichment(table, method):
    """CN x cell type, log2 of (fraction in the CN) / (fraction overall), with a small pseudocount."""
    counts = pd.crosstab(table[method], table["CT"])
    overall = table["CT"].value_counts(normalize=True).reindex(counts.columns)
    cn_sizes = counts.sum(axis=1)
    return np.log2((counts + overall) .div(cn_sizes + 1, axis=0)) - np.log2(overall)


# --- matching --------------------------------------------------------------------------
def reference_order(table):
    comp = composition(table, REFERENCE)
    if SORT_REFERENCE_BY is None:
        return list(comp.index)
    return list(comp[SORT_REFERENCE_BY].sort_values(ascending=False).index)


def match_to_reference(table, method, ref_order):
    """Row order for `method`: its CN matched to each reference CN (None if unmatched), then any leftovers."""
    if method == REFERENCE:
        return ref_order, pd.DataFrame()
    overlap = pd.crosstab(table[REFERENCE], table[method])              # shared cells, reference x method
    rows, cols = linear_sum_assignment(-overlap.to_numpy())             # minus -> most shared cells in total
    partner = {overlap.index[r]: overlap.columns[c] for r, c in zip(rows, cols)}
    order = [partner.get(cn) for cn in ref_order]
    leftovers = [cn for cn in overlap.columns if cn not in partner.values()]

    ref_sizes, own_sizes = overlap.sum(axis=1), overlap.sum(axis=0)
    report = pd.DataFrame([{
        "method": method, f"{REFERENCE}_CN": ref_cn, "CN": cn,
        "shared_cells": overlap.loc[ref_cn, cn],
        f"share_of_{REFERENCE}_CN": overlap.loc[ref_cn, cn] / ref_sizes[ref_cn],
        "share_of_CN": overlap.loc[ref_cn, cn] / own_sizes[cn],
    } for ref_cn, cn in partner.items()])
    return order + leftovers, report


def arrange(values, order):
    """Rows of `values` in the given order; None -> an empty row."""
    rows = [values.loc[cn] if cn is not None else pd.Series(np.nan, index=values.columns) for cn in order]
    return pd.DataFrame(rows, index=[cn if cn is not None else "-" for cn in order])


# --- plotting ---------------------------------------------------------------------------
def plot_panels(panels, sizes, path, title, cmap, vmin, vmax, colour_label, fmt_threshold):
    """One heatmap per method, side by side, same columns and colour scale everywhere."""
    n_rows, n_cols = panels[0][1].shape
    fig, axes = plt.subplots(1, len(panels), figsize=(len(panels) * (0.45 * n_cols + 1.6) + 1.5, 0.45 * n_rows + 2.2),
                             sharey=False)
    for ax, (name, values), method_sizes in zip(axes, panels, sizes):
        im = ax.imshow(values.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(n_rows):
            for j in range(n_cols):
                v = values.iat[i, j]
                if pd.notna(v) and abs(v) >= fmt_threshold:
                    # dark colour behind the text -> white text
                    strong = abs(v) > 0.6 * vmax if vmin < 0 else v > vmin + 0.55 * (vmax - vmin)
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if strong else "#0b0b0b")
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(values.columns, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([f"CN {cn}  (n={method_sizes.get(cn, 0):,})" if cn != "-" else "-"
                            for cn in values.index], fontsize=7)
        ax.set_title(name, fontsize=10)
    fig.suptitle(title)
    fig.colorbar(im, ax=list(axes), label=colour_label, fraction=0.015, pad=0.01)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def main():
    out_dir = COMPARISON_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    table = load_labels()

    ref_order = reference_order(table)
    orders, reports = {}, []
    for method in METHODS:
        orders[method], report = match_to_reference(table, method, ref_order)
        reports.append(report)
    matching = pd.concat(reports, ignore_index=True)
    matching.round(4).to_csv(out_dir / f"cn_matching_n_cns={N_CNS}.csv", index=False)
    print(f"\nMatching to {METHODS[REFERENCE]}:\n", matching.round(3).to_string(index=False))

    sizes = [table[m].value_counts().to_dict() for m in METHODS]
    cts = sorted(table["CT"].unique())

    # fractions -------------------------------------------------------------------------
    frac = [(METHODS[m], arrange(composition(table, m).reindex(columns=cts, fill_value=0), orders[m]))
            for m in METHODS]
    for (name, values), m in zip(frac, METHODS):
        values.round(4).to_csv(out_dir / f"cn_composition_{m}_n_cns={N_CNS}_matched.csv")
    plot_panels(frac, sizes, out_dir / f"plot_cn_composition_matched_n_cns={N_CNS}.png",
                f"Cell-type composition of CNs (K = {N_CNS}), rows matched to {METHODS[REFERENCE]}",
                cmap="Blues", vmin=0, vmax=1, colour_label="fraction of cells in the CN", fmt_threshold=0.05)

    # enrichment ------------------------------------------------------------------------
    enr = [(METHODS[m], arrange(enrichment(table, m).reindex(columns=cts), orders[m])) for m in METHODS]
    limit = ENRICHMENT_LIMIT
    for (name, values), m in zip(enr, METHODS):
        values.round(4).to_csv(out_dir / f"cn_enrichment_{m}_n_cns={N_CNS}_matched.csv")
    plot_panels(enr, sizes, out_dir / f"plot_cn_enrichment_matched_n_cns={N_CNS}.png",
                f"Cell-type enrichment in CNs (K = {N_CNS}), rows matched to {METHODS[REFERENCE]}",
                cmap="RdBu_r", vmin=-limit, vmax=limit, colour_label="log2 enrichment", fmt_threshold=1.0)


if __name__ == "__main__":
    main()
