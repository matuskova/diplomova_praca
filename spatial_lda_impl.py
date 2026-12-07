"""
Spatial-LDA cellular neighbourhoods with CNTools, starting from an .h5ad file.

Environment (CNTools needs Python 3.8 and old pinned packages):
    conda create -n cntools python=3.8 pydot=1.4.2
    conda activate cntools
    python -m pip install cntools "anndata<0.10"
"""

import pickle
import re

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from settings import *

METHOD = "spatial_lda"
MIN_CELLS_PER_IMAGE = 50

REUSE_RESULTS = True
N_PLOT_IMAGES = 6                # images per PNG; all images are drawn, over several files
SHOW_PLOTS = False


def safe_name(value, prefix):
    name = re.sub(r"[^0-9A-Za-z_]", "_", str(value))
    return prefix + name if name.isnumeric() else name


def read_input():
    adata = ad.read_h5ad(H5AD_PATH)
    obs = adata.obs
    xy = obs[[X_COL, Y_COL]].to_numpy()
    return adata, obs, xy


def load_table(obs, xy):
    """Build the CNTools table: Group, Sample, Image, X, Y, CT (one row per cell)."""

    df = pd.DataFrame(index=obs.index)
    df["Group"] = obs[GROUP_COL].astype(str).to_numpy() if GROUP_COL else "all"
    df["Image"] = obs[IMAGE_COL].astype(str).to_numpy()
    df["Image_orig"] = df["Image"]
    df["Sample"] = obs[SAMPLE_COL].astype(str).to_numpy() if SAMPLE_COL else df["Image"]
    df["X"], df["Y"] = xy[:, 0].astype(float), xy[:, 1].astype(float)
    df["CT"] = obs[CT_COL].astype(str).to_numpy()

    if IMAGES_TO_USE is not None:
        df = df[df["Image"].isin([str(i) for i in IMAGES_TO_USE])]

    # names that CNTools can handle; originals stay in adata.obs
    for col, prefix in [("Sample", "s"), ("Image", "i")]:
        safe = df[col].map(lambda v: safe_name(v, prefix))
        assert safe.nunique() == df[col].nunique(), f"{col} names collide after cleaning"
        df[col] = safe

    # keep each image as one contiguous block, so labels can be written back in order
    return df.sort_values(["Sample", "Image"], kind="stable")


def report_neighbourhood_size(df):
    """Sanity check for EPS: how many cells (incl. the cell itself) fall within EPS?"""
    _, first = next(iter(df.groupby(["Sample", "Image"], sort=False)))
    xy = first[["X", "Y"]].to_numpy()
    counts = cKDTree(xy).query_ball_point(xy, EPS, return_length=True)
    print(f"EPS={EPS}: median {int(np.median(counts))} cells per neighbourhood "
          f"(min {counts.min()}, max {counts.max()}) in the first image")


CN_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#898781"]


def cn_colours(n_cns):
    if n_cns <= len(CN_COLOURS):
        return CN_COLOURS[:n_cns]
    return [plt.get_cmap("tab20")(i % 20) for i in range(n_cns)]


def finish(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def plot_composition(df, out_dir, tag):
    """Heatmap: which cell types make up each CN (each row sums to 1)."""
    comp = pd.crosstab(df["CN"], df["CT"], normalize="index")
    sizes = df["CN"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(1.5 + 0.6 * comp.shape[1], 1.5 + 0.45 * comp.shape[0]))
    im = ax.imshow(comp.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(comp.shape[0]):
        for j in range(comp.shape[1]):
            v = comp.iat[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "#0b0b0b")
    ax.set_xticks(range(comp.shape[1]))
    ax.set_xticklabels(comp.columns, rotation=45, ha="right")
    ax.set_yticks(range(comp.shape[0]))
    ax.set_yticklabels([f"CN {cn}  (n={sizes[cn]:,})" for cn in comp.index])
    ax.set_title("Cell-type composition of each cellular neighbourhood")
    fig.colorbar(im, ax=ax, label="fraction of cells in the CN", fraction=0.03, pad=0.02)
    finish(fig, out_dir / f"plot_cn_composition_{tag}.png")


def plot_maps(df, out_dir, tag):
    """Spatial maps of all images, N_PLOT_IMAGES per PNG, each cell coloured by its CN."""
    all_groups = list(df.groupby("Image_orig", sort=False))
    n_files = int(np.ceil(len(all_groups) / N_PLOT_IMAGES))
    for part in range(n_files):
        groups = all_groups[part * N_PLOT_IMAGES:(part + 1) * N_PLOT_IMAGES]
        suffix = f"_part{part + 1}of{n_files}" if n_files > 1 else ""
        plot_map_page(groups, out_dir / f"plot_cn_maps_{tag}{suffix}.png")


def plot_map_page(groups, path):
    """One PNG with a grid of spatial maps (3 per row)."""
    colours = cn_colours(N_CNS)
    n_cols = min(3, len(groups))
    n_rows = int(np.ceil(len(groups) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (image, d) in zip(axes.ravel(), groups):
        size = float(np.clip(20000 / len(d), 0.5, 12))      # smaller dots for bigger images
        ax.scatter(d["X"], d["Y"], c=[colours[cn] for cn in d["CN"]], s=size, linewidths=0)
        ax.set_aspect("equal")
        ax.invert_yaxis()                                   # image coordinates: y grows downwards
        ax.set_title(f"{image}  ({len(d):,} cells)", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=colours[cn], label=f"CN {cn}")
               for cn in range(N_CNS)]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle(f"Spatial-LDA cellular neighbourhoods  (K={N_CNS}, eps={EPS}, b={B})")
    fig.tight_layout()
    finish(fig, path)


def main():
    from cntools.datasets import Dataset, dic_to_flat
    from cntools.identification.Spatial_LDA import Spatial_LDA

    out_dir = OUT_DIRS[METHOD]
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = make_tag(METHOD, N_CNS)
    result_csv = cells_csv(METHOD, N_CNS)

    if REUSE_RESULTS and result_csv.exists():
        print(f"Found {result_csv} - skipping the fit, only plotting.")
        df = pd.read_csv(result_csv, index_col=0, dtype={"Image_orig": str, "CT": str})
        plot_composition(df, out_dir, tag)
        plot_maps(df, out_dir, tag)
        return

    # 2. load ---------------------------------------------------------------
    adata, obs, xy = read_input()
    df = load_table(obs, xy)
    print(f"{len(df)} cells, {df['CT'].nunique()} cell types, "
          f"{df.groupby(['Sample', 'Image']).ngroups} images, {df['Sample'].nunique()} samples")
    #report_neighbourhood_size(df)

    # 3. CNTools dataset (also builds the Delaunay graph per image) -----------
    ds = Dataset(df, ct_order=None)          # None -> cell types in alphabetical order

    # 4. Spatial-LDA ----------------------------------------------------------
    np.random.seed(SEED)                     # CNTools' train/test split uses the global numpy RNG
    identifier = Spatial_LDA(n_cns=N_CNS, eps=EPS, b=B, n_processes=N_PROCESSES, seed=SEED)
    cns = identifier.fit(ds)                 # {sample: {image: [CN label per cell]}}

    # 5. save ------------------------------------------------------------------
    pickle.dump(cns, open(out_dir / f"cns_{tag}.pkl", "wb"))
    pickle.dump(ds, open(out_dir / "ds.pkl", "wb"))

    df["CN"] = dic_to_flat(cns)              # same order as df (sorted by Sample, Image above)
    df.to_csv(result_csv)

    # cell-type composition of each CN (rows sum to 1) - the first thing to look at
    composition = pd.crosstab(df["CN"], df["CT"], normalize="index").round(3)
    composition.to_csv(out_dir / f"cn_composition_{tag}.csv")
    print("\nCells per CN:\n", df["CN"].value_counts().sort_index().to_string())
    print("\nCell-type composition per CN:\n", composition.to_string())

    # CN labels back into the AnnData (cells that were filtered out get NaN)
    if adata is not None:
        adata.obs["CN_spatial_lda"] = df["CN"].reindex(adata.obs.index).astype("Int64").astype(str)
        adata.write_h5ad(out_dir / f"adata_{tag}.h5ad")

    # 6. plots -----------------------------------------------------------------
    plot_composition(df, out_dir, tag)
    plot_maps(df, out_dir, tag)
    print(f"\nDone. Results are in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
